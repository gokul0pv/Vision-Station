"""The scanner on its COM port: found by itself, Auto triggers only while
armed, one code per board, Manual listens (hardware/auto_scanner.py)."""
import os
import threading
import time

from vision_station.core import barcode as rules
from vision_station.hardware.auto_scanner import AutoReader, Lines, SameBoard


class FakeReader:
    """A Keyence SR on a port: LON reads (a code when a board is there),
    LOFF with nothing read answers ERROR. continuous: set to read
    continuously, it sends the code again and again after LON until LOFF
    (the reader on the line was set so)."""

    def __init__(self, port, baud, parity, board=None, answers=True, continuous=False):
        self.port, self.baud, self.parity = port, baud, parity
        self.board = board              # a list holding the code under the reader
        self.answers = answers
        self.continuous = continuous
        self.out = b""
        self.reading = False
        self.read_any = False
        self.next_at = 0.0
        self.lons = 0
        self.lock = threading.Lock()

    def write(self, data):
        with self.lock:
            if not self.answers:
                return
            if data == b"LON\r":
                self.lons += 1
                self.read_any = False
                if self.board and self.board[0]:
                    self.out += self.board[0].encode() + b"\r"
                    self.read_any = True
                    self.reading = self.continuous
                    self.next_at = time.monotonic() + 0.1
                else:
                    self.reading = True
            elif data == b"LOFF\r":
                if self.reading and not self.read_any:
                    self.out += b"ERROR\r"
                self.reading = False

    def read(self, n):
        time.sleep(0.005)
        with self.lock:
            if self.continuous and self.reading and self.read_any                     and time.monotonic() >= self.next_at and self.board and self.board[0]:
                self.out += self.board[0].encode() + b"\r"
                self.next_at = time.monotonic() + 0.1
            got, self.out = self.out[:n], self.out[n:]
        return got

    def reset_input_buffer(self):
        with self.lock:
            self.out = b""

    def close(self):
        pass


def make(cfg, board, at=("COM1", 9600, "E"), continuous=False):
    made = []

    def opener(port, baud, parity, timeout=0.05):
        ok = (port, baud, parity) == at
        r = FakeReader(port, baud, parity, board, answers=ok, continuous=continuous)
        made.append(r)
        return r
    codes, states = [], []
    rd = AutoReader(dict(rules.DEFAULTS, enabled=True, **cfg), codes.append,
                    lambda s, t: states.append((s, t)), skip_ports=["COM7"],
                    opener=opener, ports=lambda: ["COM1", "COM2", "COM7"])
    return rd, codes, states, made


def wait(pred, s=3.0):
    end = time.monotonic() + s
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.02)
    return False


def test_lines_and_same_board():
    ln = Lines()
    assert ln.feed(b"FIC1") == []
    assert ln.feed(b"23\rERR") == ["FIC123"]
    assert ln.feed(b"OR\r\n") == ["ERROR"]
    sb = SameBoard()
    assert sb.code("A") and sb.code("A"), "a code the station never took was held"
    sb.hold("A")
    assert not sb.code("A")
    assert sb.first_repeat() and not sb.first_repeat(), "told more than once"
    sb.no_read()                                # the board taken away
    assert sb.code("A")
    sb.hold("A")
    sb.hold("P/N", board=False)                # the label's other code
    assert not sb.code("P/N") and not sb.code("A"),         "the label's two codes read in turn ended each other's hold"
    assert sb.code("B")                         # the next board
    sb.hold("B")
    assert sb.code("A") and not sb.code("B")
    sb.hold("A")
    sb.release()                                # Read again
    assert sb.code("A")


def test_found_by_itself_skipping_the_light():
    rd, _c, states, made = make({"mode": "auto"}, [None])
    assert rd.find()
    assert rd.found == ("COM1", 9600, "E")
    assert all(m.port != "COM7" for m in made)
    assert states[-1][0] == "ok"


def test_remembered_port_tried_first():
    rd, _c, _s, made = make({"mode": "auto", "auto_found": ["COM2", 115200, "N"]},
                            [None], at=("COM2", 115200, "N"))
    assert rd.find()
    assert len(made) == 1


def test_auto_reads_only_when_armed_and_once_per_board():
    board = [None]
    rd, codes, _s, made = make({"mode": "auto", "auto_read_ms": 200, "auto_gap_ms": 50},
                               board)
    rd.start()
    try:
        assert wait(lambda: rd._s is not None)
        board[0] = "FIC12345678"
        time.sleep(0.4)
        assert codes == []                       # not armed: never triggered
        rd.arm(True)
        assert wait(lambda: codes[:1] == ["FIC12345678"])
        rd.hold("FIC12345678")                    # the station took it
        time.sleep(0.15)                          # a read under way when it did
        n = len(codes)
        time.sleep(0.5)                           # the board still there
        assert codes[n:] == []
        board[0] = None                           # taken away: a no-read
        time.sleep(0.6)
        board[0] = "FIC12345678"                  # the same code put back
        assert wait(lambda: len(codes) > n)
        rd.hold("FIC12345678")
        board[0] = "FIC00000001"
        assert wait(lambda: codes[-1] == "FIC00000001")
    finally:
        rd.stop()


def test_a_code_the_station_did_not_take_is_read_again():
    # the bug: the reader held every code it sent, so a code dropped (sent
    # just as a run started) was never given again while the board stayed
    board = ["FIC12345678"]
    rd, codes, _s, _m = make({"mode": "auto", "auto_read_ms": 200, "auto_gap_ms": 50},
                             board)
    rd.start()
    try:
        rd.arm(True)
        assert wait(lambda: len(codes) >= 2), "a code not taken was not read again"
    finally:
        rd.stop()


def test_a_continuous_reader_is_stopped_after_each_read():
    # the line's reader keeps sending its code after LON until LOFF: never
    # left reading, and never a code cut in half
    board = ["ABC123456XY"]
    rd, codes, _s, made = make({"mode": "auto", "auto_read_ms": 300, "auto_gap_ms": 50},
                               board, continuous=True)
    rd.start()
    try:
        rd.arm(True)
        assert wait(lambda: len(codes) >= 4)
        rd.arm(False)
        time.sleep(0.4)
        r = made[-1]
        assert not r.reading, "the reader was left reading (LOFF not sent after a read)"
        assert set(codes) == {"ABC123456XY"}, "a code cut in half: %s" % codes
    finally:
        rd.stop()


def test_a_held_board_is_told_once_and_read_again_takes_it():
    board = ["FIC12345678"]
    held = []
    rd, codes, _s, _m = make({"mode": "auto", "auto_read_ms": 200, "auto_gap_ms": 50},
                             board)
    rd.on_held = held.append
    rd.hold("FIC12345678")                        # a board finished, still there
    rd.start()
    try:
        rd.arm(True)
        assert wait(lambda: held == ["FIC12345678"])
        time.sleep(1.2)
        assert codes == [] and held == ["FIC12345678"], "held code given, or told twice"
        rd.release()                              # Read again
        assert wait(lambda: codes == ["FIC12345678"])
    finally:
        rd.stop()


def test_the_state_comes_back_to_ok_after_a_bad_moment():
    board = [None]
    rd, _c, states, made = make({"mode": "auto", "auto_read_ms": 200, "auto_gap_ms": 50},
                                board)
    rd.start()
    try:
        rd.arm(True)
        assert wait(lambda: rd.state[0] == "ok")
        rd._say("error", "the reader stopped answering: test")   # a write failed once
        assert wait(lambda: rd.state[0] == "ok"), "stayed in error once reading again"
    finally:
        rd.stop()


def test_a_stopped_reader_says_nothing_more():
    rd, codes, states, _m = make({"mode": "auto"}, [None])
    rd._stop.set()
    rd._give("FIC12345678")
    rd._say("ok", "COM1")
    assert codes == [] and states == []


def test_manual_listens_on_a_chosen_port():
    rd, codes, states, made = make({"mode": "manual", "auto_port": "COM2",
                                    "auto_baud": 9600, "auto_parity": "N"}, [None],
                                   at=("COM2", 9600, "N"))
    rd.start()
    try:
        assert wait(lambda: rd._s is not None)
        rd._s.out += b"FIC12345678\r"            # the operator pressed the scanner
        assert wait(lambda: codes == ["FIC12345678"])
        assert made[0].lons == 0                  # never triggered
        rd.hold("FIC12345678")                    # the station took it
        rd._s.out += b"FIC12345678\rFIC12345678\r"   # a scanner repeating itself
        time.sleep(0.3)
        assert codes == ["FIC12345678"]
        rd._s.out += b"FIC00000001\r"
        assert wait(lambda: codes[-1] == "FIC00000001")
    finally:
        rd.stop()


def test_old_settings_migrate():
    cfg = rules.migrate(dict(rules.DEFAULTS, source="serial", port="COM3", baud=9600))
    assert cfg["auto_port"] == "COM3" and cfg["auto_baud"] == 9600
    assert "port" not in cfg and cfg["source"] == "serial"
    assert rules.is_auto(dict(cfg, enabled=True, mode="auto"))
    assert not rules.is_auto(dict(cfg, enabled=True)) and not rules.is_auto(dict(cfg, mode="auto"))


def test_two_codes_on_a_label():
    cfg = dict(rules.DEFAULTS, enabled=True, prefix="FIC", length=11)
    assert rules.pick_code("FIC12345678", cfg) == ("FIC12345678", "")
    assert rules.pick_code("4901234567894:FIC12345678", cfg)[0] == "FIC12345678"
    assert rules.pick_code("4901234567894", cfg)[0] is None
    assert rules.pick_code("AAA:BBB", dict(rules.DEFAULTS, enabled=True))[0] == "AAA"


def test_a_reader_moved_to_a_usb_adapter_is_tried_early():
    # remembered on COM1, now on COM8 behind an RS-232-to-USB adapter: every
    # port at the remembered speed comes before COM1's other speeds
    from vision_station.hardware.auto_scanner import AutoReader
    r = AutoReader({"mode": "auto", "auto_found": ["COM1", 9600, "E"]}, lambda c: None,
                   lambda s, t: None, skip_ports=["COM7"],
                   ports=lambda: ["COM1", "COM2", "COM7", "COM8"])
    c = r.candidates()
    assert c[0] == ("COM1", 9600, "E")
    assert c.index(("COM8", 9600, "E")) == 2
    assert ("COM7", 9600, "E") not in c


def test_finding_is_told_and_a_missing_port_named():
    rd, _c, states, _m = make({"mode": "auto", "auto_found": ["COM8", 9600, "E"]}, [None])
    assert rd.find()
    assert states[0][0] == "finding", "the search was not told"
    assert "COM8 is not on this PC" in states[0][1]


# ---------------------------------------------------------------- result pictures
def test_good_parts_saved_clean_rejects_marked_and_clean(tmp_path):
    import numpy as np
    from vision_station.core import result_images as ri
    img = np.full((60, 80, 3), 120, np.uint8)
    cfg = {"folder": str(tmp_path), "which": "all"}          # clean_good: on by default
    assert ri.kinds(cfg, "PASS") == (False, True)
    assert ri.kinds(cfg, "FAIL") == (True, True)
    good = ri.write(cfg, img, {"verdict": "PASS", "tools": []}, "Top")
    bad = ri.write(cfg, img, {"verdict": "FAIL", "tools": []}, "Top")
    assert len(good) == 1 and good[0].endswith("_original.jpg"), good
    assert len(bad) == 2 and any(not p.endswith("_original.jpg") for p in bad), bad
    off = dict(cfg, clean_good=False, annotated=True, original=False)
    assert ri.kinds(off, "PASS") == (True, False)


def test_a_barcode_part_is_named_code_job_date_time(tmp_path):
    from vision_station.core import result_images as ri
    cfg = rules.result_cfg({}, str(tmp_path), "FIC12345678")
    ann, orig = ri.paths_for(cfg, "Top side", "PASS", when=1765353302.123)
    name = os.path.basename(ann)
    assert name.startswith("FIC12345678_Top_side_2025-12-10_") or \
        name.startswith("FIC12345678_Top_side_"), name
    assert name.endswith("_ACCEPT.jpg") and os.path.basename(orig).endswith("_ACCEPT_original.jpg")
    assert os.path.basename(os.path.dirname(ann)) == "FIC12345678"
    plain = ri.paths_for({"folder": str(tmp_path)}, "Top", "FAIL", when=1765353302.123)[0]
    assert os.path.basename(plain)[0].isdigit()           # no barcode: as before
