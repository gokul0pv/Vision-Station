"""The barcode scanner on its RS-232 (COM) port, Settings > Barcode >
Scanning:

    Manual   the operator presses the scanner; every code it sends is given
    Auto     a fixed reader the station triggers itself (below)

Made for the Keyence SR-1000 (found here on COM1, 9600 baud, 8 data bits,
even parity, 1 stop bit), whose serial commands are

    LON\\r     start reading (level trigger: it reads until a code or LOFF)
    LOFF\\r    stop reading; with no code read it answers ERROR\\r
    a read    the code and \\r

The loop, while the station is waiting for a board (armed):

    LON -> a code within the read time      -> scanned(code)
        -> nothing -> LOFF -> ERROR         -> no board: try again
                           -> nothing at all -> the reader is gone: find it

The station disarms it while a board is open or a run is going -- the
next code is read only when the whole board is finished.

One code, one board (hold): the station holds every code it has taken.
A held code read again is not given -- a finished board left under the
reader is not inspected twice, a scanner sending its code over and over
does not start the same board again -- until

    the reader sees no code      (auto: the board taken away)
    another code is read         (the next board)
    release()                    (Read again: the same board once more)

Only the station holds a code: a code it did not take (read just as a run
started) is read again, never lost. A held code seen again is told once
(on_held) so the screen can say why nothing happens, and an Auto reader
triggers more slowly while it sits there.

Found by itself: the remembered port first, then every serial port but the
light's, at the usual speeds -- a reader answers LON/LOFF; nothing else on
the line answers ERROR or a code to it.
"""
import threading
import time

BAUDS = (9600, 115200, 38400, 57600, 19200)
PARITIES = ("E", "N", "O")
PARITY_NAMES = {"E": "even", "N": "none", "O": "odd"}


def _open(port, baud, parity, timeout=0.05):
    import serial
    return serial.Serial(port, int(baud), bytesize=8, parity=parity, stopbits=1,
                         timeout=timeout, write_timeout=1.0)


def list_ports():
    try:
        from vision_station.hardware.light import list_ports as lp
        return [p for p, _d in lp()]
    except Exception:
        return []


def printable(line):
    """A line a reader would send: printable ASCII, nothing else."""
    return bool(line) and all(32 <= ord(ch) < 127 for ch in line)


class Lines:
    """Bytes in, whole lines out (CR or LF ends a line)."""

    def __init__(self):
        self.buf = b""

    def feed(self, data):
        self.buf += data or b""
        out = []
        while True:
            cut = min([i for i in (self.buf.find(b"\r"), self.buf.find(b"\n")) if i >= 0],
                      default=-1)
            if cut < 0:
                return out
            raw, self.buf = self.buf[:cut], self.buf[cut + 1:]
            s = raw.decode("latin-1", "replace").strip()
            if s:
                out.append(s)


class SameBoard:
    """The codes the station holds (above): the board's own code and any
    other code read on it (the second code of a two-code label, a code
    read wrongly). Read in turn, they would otherwise end each other's
    hold and start the same board again. Used from the reader's thread and
    the window's, hence the lock."""

    def __init__(self):
        self._lock = threading.Lock()
        self.last = None            # the board's code
        self.others = set()         # other codes read on the same board
        self.told = False           # on_held said for it already

    def hold(self, code, board=True):
        """board: the station took this code for a board (the codes held
        before are of the board before); else held beside it."""
        with self._lock:
            if not code:
                return
            if board:
                self.last, self.others, self.told = code, set(), False
            elif code != self.last:
                self.others.add(code)

    def code(self, code):
        """True: give this code to the station (not held)."""
        with self._lock:
            return code != self.last and code not in self.others

    def first_repeat(self):
        """True the first time a held code is seen again."""
        with self._lock:
            if self.told:
                return False
            self.told = True
            return True

    def no_read(self):
        with self._lock:
            self.last, self.others, self.told = None, set(), False

    release = no_read
    forget = no_read


class AutoReader:
    """The trigger loop on a thread of its own. on_code(code) and
    on_state(state, text) are called from that thread -- state is
    "finding", "ok" or "error"."""

    REPLY_S = 0.6            # LOFF -> ERROR comes in about 20 ms
    MISSES = 3               # LOFF unanswered this often: the reader is gone
    RETRY_FIND_S = 5.0
    HELD_GAP_S = 1.0         # a held code under the reader: triggered this slowly

    def __init__(self, cfg, on_code, on_state, skip_ports=(), opener=None, ports=None,
                 on_held=None):
        self.cfg = dict(cfg)
        self.on_code = on_code
        self.on_state = on_state
        self.on_held = on_held
        # the light's port (and any other never to be probed): a list, or a
        # function giving it -- asked at every search, so a light set up
        # after the scanner started is skipped too. LON/LOFF sent into the
        # light controller at every speed left it not answering, and the
        # light on.
        self._skip_src = skip_ports
        self._opener = opener or _open
        self._ports = ports or list_ports
        self._armed = threading.Event()
        self._stop = threading.Event()
        self._thread = None
        self._s = None
        self.lines = Lines()
        self.same = SameBoard()
        self.found = None                   # (port, baud, parity) in use
        # nothing said yet: the first "finding" is told too (the screen
        # said nothing for the minute a search over every port can take)
        self.state = (None, None)
        self._ok_text = ""

    # ---- settings ------------------------------------------------------
    @property
    def skip(self):
        src = self._skip_src
        try:
            got = src() if callable(src) else src
        except Exception:
            got = ()
        return {str(p).upper() for p in (got or ()) if p}

    @property
    def on_cmd(self):
        return (self.cfg.get("auto_on") or "LON").encode("ascii", "replace") + b"\r"

    @property
    def off_cmd(self):
        return (self.cfg.get("auto_off") or "LOFF").encode("ascii", "replace") + b"\r"

    @property
    def no_read_text(self):
        return (self.cfg.get("auto_noread") or "ERROR").strip().upper()

    @property
    def read_s(self):
        return max(0.2, int(self.cfg.get("auto_read_ms") or 1000) / 1000.0)

    @property
    def gap_s(self):
        return max(0.05, int(self.cfg.get("auto_gap_ms") or 300) / 1000.0)

    # ---- control from the window ----------------------------------------
    def start(self):
        if self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="auto-scanner", daemon=True)
            self._thread.start()

    def stop(self):
        self._stop.set()
        self._armed.set()                   # wake the loop
        t, self._thread = self._thread, None
        if t is not None:
            t.join(3.0)

    def arm(self, on):
        """The station waits for a board (True) or is busy with one (False)."""
        if on:
            self._armed.set()
        else:
            self._armed.clear()

    @property
    def armed(self):
        return self._armed.is_set()

    def hold(self, code, board=True):
        """The station took this code (board) or answered it (board=False:
        a code that is not the board's): not given again until a no-read,
        the next board or release()."""
        self.same.hold(code, board)

    def release(self):
        """Read again: the held code is given once more."""
        self.same.release()

    @property
    def held(self):
        return self.same.last

    def _give(self, code):
        """A code read: given unless held (then told once). Never after
        stop() -- a reader being replaced says nothing more."""
        if self._stop.is_set():
            return False
        if not self.same.code(code):
            if self.on_held is not None and self.same.first_repeat():
                try:
                    self.on_held(code)
                except Exception:
                    pass
            return False
        try:
            self.on_code(code)
        except Exception:
            pass
        return True

    # ---- the port ------------------------------------------------------
    def _say(self, state, text):
        if self._stop.is_set():
            return
        if state == "ok":
            self._ok_text = text
        if (state, text) != self.state:
            self.state = (state, text)
            try:
                self.on_state(state, text)
            except Exception:
                pass

    def _close(self):
        s, self._s = self._s, None
        if s is not None:
            if self.auto:
                try:
                    s.write(self.off_cmd)       # never left reading
                except Exception:
                    pass
            try:
                s.close()
            except Exception:
                pass

    def _ask(self, s, wait_s):
        """Lines read within wait_s (returns at the first one)."""
        end = time.monotonic() + wait_s
        while time.monotonic() < end and not self._stop.is_set():
            got = self.lines.feed(s.read(256))
            if got:
                return got
        return []

    def probe(self, port, baud, parity):
        """Does a reader answer here? LON, a moment, LOFF: it answers a code
        or ERROR. The open port is kept when it does."""
        try:
            s = self._opener(port, baud, parity)
        except Exception:
            return False
        try:
            s.reset_input_buffer()
            self.lines = Lines()
            s.write(self.on_cmd)
            time.sleep(0.15)
            s.write(self.off_cmd)
            got = [x for x in self._ask(s, self.REPLY_S) if printable(x)]
            if got:
                self._s = s
                self.found = (port, int(baud), parity)
                return True
        except Exception:
            pass
        try:
            s.close()
        except Exception:
            pass
        return False

    def candidates(self):
        """(port, baud, parity) to try, the remembered and set ones first."""
        want = str(self.cfg.get("auto_port") or "").strip()
        known = self.cfg.get("auto_found") or []
        skip = self.skip
        first = []
        if len(known) == 3 and str(known[0]).upper() not in skip:
            first.append((known[0], int(known[1]), known[2]))
        ports = [want] if want else [p for p in self._ports()
                                    if str(p).upper() not in skip]
        baud = int(self.cfg.get("auto_baud") or 0)
        par = self.cfg.get("auto_parity") or ""
        bauds = (baud,) if baud else BAUDS
        pars = (par,) if par else PARITIES
        if len(known) == 3 and not baud and not par:
            # the remembered speed tried first: a reader moved to another
            # port (an RS-232-to-USB adapter) is found on every port at it
            # before each port is tried at every speed
            bauds = (int(known[1]),) + tuple(b for b in bauds if b != int(known[1]))
            pars = (known[2],) + tuple(q for q in pars if q != known[2])
        # every port at a speed before the next speed: the usual speed on
        # every port first, not every speed on COM1 first
        rest = [(p, b, q) for b in bauds for q in pars for p in ports]
        if want:
            first = [c for c in first if c[0].upper() == want.upper()]
        return first + [c for c in rest if c not in first]

    @property
    def auto(self):
        return self.cfg.get("mode") == "auto"

    def connect(self):
        """Manual with port, speed and parity all chosen: opened as it is (a
        hand scanner need not answer). Otherwise found (find)."""
        port = str(self.cfg.get("auto_port") or "").strip()
        baud = int(self.cfg.get("auto_baud") or 0)
        par = self.cfg.get("auto_parity") or ""
        if not self.auto and port and baud and par:
            try:
                self._s = self._opener(port, baud, par)
            except Exception as e:
                self._say("error", "%s would not open: %s" % (
                    port, str(e).splitlines()[0] if str(e) else type(e).__name__))
                return False
            self.lines = Lines()
            self.found = (port, baud, par)
            self._say("ok", "%s %d %s" % (port, baud, PARITY_NAMES.get(par, par)))
            return True
        return self.find()

    def missing_port(self):
        """The port the reader was last found on, when it is not on this PC
        now (its USB adapter unplugged) -- else None."""
        known = self.cfg.get("auto_found") or []
        want = str(self.cfg.get("auto_port") or "").strip() or (known[0] if len(known) == 3 else "")
        if not want:
            return None
        try:
            here = {str(p).upper() for p in self._ports()}
        except Exception:
            return None
        return want if here and want.upper() not in here else None

    # A Keyence SR that triggers itself: IN1 "input at power-on" (006=1),
    # input polarity normally closed (010=1, an unwired input reads ON) or
    # continuous reading (200=1). It then reads -- red light blinking --
    # all day, LOFF cannot stop it, and it sends the code every second
    # (12-11 on the line). Put back to: triggered by LON only, one code
    # per trigger, saved in the reader.
    COMMAND_ONLY = (("006", "0"), ("010", "0"), ("200", "0"))

    def _cmd(self, s, text, wait_s=0.4):
        """A command's own answer ("OK,<cmd>,..." / "ER,<cmd>,..."), other
        lines (codes) dropped; "" when there is none."""
        s.reset_input_buffer()
        self.lines = Lines()
        s.write(text.encode("ascii") + b"\r")
        end = time.monotonic() + wait_s
        name = text.split(",")[0].upper()
        while time.monotonic() < end and not self._stop.is_set():
            for x in self.lines.feed(s.read(256)):
                up = x.upper()
                if up.startswith(("OK,", "ER,")) and name in up:
                    return x
                if up == "OK" and name == "RESET":
                    return x
        return ""

    def command_only(self):
        """The reader triggered only by the station (LON/LOFF), one code per
        trigger. Fixed in the reader (SAVE) when it was set otherwise.
        Returns the parameters changed ([] when it was right, or is not a
        Keyence that answers RP)."""
        s = self._s
        if s is None or not self.auto:
            return []
        changed = []
        try:
            for num, want in self.COMMAND_ONLY:
                got = self._cmd(s, "RP,%s" % num)
                if not got.upper().startswith("OK,RP,"):
                    return []                    # not a reader that answers RP
                if got.split(",")[-1].strip().lstrip("0") != want.lstrip("0"):
                    if self._cmd(s, "WP,%s,%s" % (num, want)).upper().startswith("OK"):
                        changed.append(num)
            if changed:
                self._cmd(s, "SAVE", 3.0)
                self._cmd(s, "RESET", 0.5)       # applies them (a busy reader waits)
                self._stop.wait(6.0)
                s.reset_input_buffer()
                self.lines = Lines()
                print("[scanner] reader set to trigger on command only (changed %s)"
                      % ", ".join(changed))
        except Exception as e:
            print("[scanner] reader settings not checked: %s" % e)
        return changed

    def find(self):
        gone = self.missing_port()
        self._say("finding", "looking for the reader%s" % (
            " - %s is not on this PC (USB adapter unplugged?)" % gone if gone else ""))
        for port, baud, par in self.candidates():
            if self._stop.is_set():
                return False
            if self.probe(port, baud, par):
                self.command_only()
                self._say("ok", "%s %d %s" % (port, baud, PARITY_NAMES.get(par, par)))
                return True
        self._say("error", "no reader answers%s" % (
            " on %s" % self.cfg["auto_port"] if self.cfg.get("auto_port") else ""))
        return False

    # ---- the loop -------------------------------------------------------
    def _run(self):
        misses = 0
        while not self._stop.is_set():
            if self._s is None:
                if not self.connect():
                    self._stop.wait(self.RETRY_FIND_S)
                    continue
                misses = 0
            if not self.auto:
                self.listen_once()
                continue
            if not self._armed.wait(0.2):
                continue
            if self._stop.is_set():
                break
            try:
                result = self.read_once()
            except Exception as e:
                result = None
                self._say("error", "the reader stopped answering: %s" % e)
            gap = self.gap_s
            if result is None:
                misses += 1
                if misses >= self.MISSES:
                    self._close()
                    self._say("error", "the reader stopped answering - finding it again")
                    continue
            else:
                misses = 0
                if self.state[0] != "ok" and self._ok_text:
                    self._say("ok", self._ok_text)      # answering again
                if result == "":
                    self.same.no_read()                 # the board taken away
                elif self._armed.is_set() and not self._give(result):
                    gap = max(gap, self.HELD_GAP_S)     # a held code still there
            self._stop.wait(gap)
        self._close()

    def listen_once(self):
        """Manual: whatever the scanner sends, a code at a time. A port that
        fails (cable out) is found again."""
        try:
            got = self.lines.feed(self._s.read(256))
        except Exception as e:
            self._close()
            self._say("error", "the scanner's port failed (%s) - finding it again" % e)
            return
        for x in got:
            if printable(x) and x.strip().upper() != self.no_read_text \
                    and not x.upper().startswith(("OK,", "ER,")):
                self._give(x)

    def read_once(self):
        """One trigger. The code read, "" for a no-read, None when the reader
        did not answer at all. The reader is always stopped (LOFF) before
        this returns: a reader set to read continuously keeps sending its
        code after LON until LOFF -- on and on, and cut in half when the
        next trigger clears the line."""
        s = self._s
        if s is None:
            return None
        s.reset_input_buffer()
        self.lines = Lines()
        s.write(self.on_cmd)
        try:
            got = self._code(self._ask(s, self.read_s))
        finally:
            try:
                s.write(self.off_cmd)           # never left reading, even on an error
            except Exception:
                pass
        if got:
            self._drain(s)
            return got
        got2 = self._code(self._ask(s, self.REPLY_S))
        if got2:
            self._drain(s)                      # read just as LOFF went
            return got2
        if got2 is None:
            return "" if got == "" else None
        return got2

    def _drain(self, s, quiet_s=0.08):
        """Whatever the stopped reader still sends (its LOFF answer, a code
        repeated) read and dropped, until the line is quiet."""
        end = time.monotonic() + 0.5
        last = time.monotonic()
        while time.monotonic() < end:
            if s.read(256):
                last = time.monotonic()
            elif time.monotonic() - last >= quiet_s:
                break
        self.lines = Lines()

    def _code(self, lines):
        """The code among the lines, "" when the reader read nothing, None
        when there is no answer."""
        if not lines:
            return None
        for x in lines:
            if not printable(x):
                continue
            up = x.upper()
            if up == self.no_read_text or up.startswith("OK,") or up.startswith("ER,"):
                continue
            return x
        return ""
