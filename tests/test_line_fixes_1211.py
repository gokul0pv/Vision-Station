"""12-11 line fixes: copied training pictures linked again (40 GB, first run
51 s), result pictures as AVIF under 1 MB, Save with markings for good / NG,
a scanner set to trigger itself put back to command-only, a missed light
level sent again before the picture (R15 NG on the first run).

    python -m pytest tests/test_line_fixes_1211.py -q
"""
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))

from vision_station.core import dedupe, imio, result_images  # noqa: E402


def _board(h=600, w=800, seed=1):
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 60, np.uint8)
    for _ in range(40):
        x, y = int(rng.integers(0, w - 40)), int(rng.integers(0, h - 30))
        cv2.rectangle(img, (x, y), (x + 30, y + 20), tuple(int(v) for v in rng.integers(0, 255, 3)), -1)
    cv2.putText(img, "R15", (300, 300), cv2.FONT_HERSHEY_SIMPLEX, 2, (240, 240, 240), 3)
    noise = rng.normal(0, 6, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- dedupe
def test_copied_training_pictures_become_one_file_again(tmp_path):
    side = tmp_path / "job" / "sides" / "a"
    good = side / "advanced" / "good"
    good.mkdir(parents=True)
    src = good / "good_1.png"
    imio.imwrite(str(src), _board())
    t = os.stat(src).st_mtime_ns
    copies = []
    for k in range(5):
        d = side / "training" / ("part_%d" % k) / "ok"
        d.mkdir(parents=True)
        c = d / "advanced_good_1.png"
        c.write_bytes(src.read_bytes())                   # a copy, not a link
        os.utime(c, ns=(t, t))
        copies.append(c)
    other = side / "training" / "part_0" / "ok" / "advanced_good_2.png"
    imio.imwrite(str(other), _board(seed=2))              # different picture: left alone
    n, freed = dedupe.link_duplicates(str(tmp_path))
    assert n == 5 and freed > 0
    ino = os.stat(src).st_ino
    assert all(os.stat(c).st_ino == ino for c in copies)
    assert os.stat(other).st_ino != ino
    assert not list(tmp_path.rglob("*.dedupe-old"))
    assert dedupe.link_duplicates(str(tmp_path)) == (0, 0), "a second pass reads nothing"


def test_same_size_and_time_but_other_bytes_is_never_linked(tmp_path):
    a, b = tmp_path / "x" / "p.png", tmp_path / "y" / "p.png"
    a.parent.mkdir()
    b.parent.mkdir()
    a.write_bytes(b"\x01" * 9000)
    b.write_bytes(b"\x02" * 9000)
    t = os.stat(a).st_mtime_ns
    os.utime(b, ns=(t, t))
    assert dedupe.link_duplicates(str(tmp_path)) == (0, 0)
    assert a.read_bytes() != b.read_bytes()


def test_a_copied_picture_is_decoded_once(tmp_path):
    from vision_station.tools import count
    count.release_pictures()
    a = tmp_path / "a" / "advanced_good_9.png"
    b = tmp_path / "b" / "good_9.png"
    a.parent.mkdir()
    b.parent.mkdir()
    imio.imwrite(str(a), _board())
    b.write_bytes(a.read_bytes())
    t = os.stat(a).st_mtime_ns
    os.utime(b, ns=(t, t))
    first = count._picture(str(a))
    assert count._picture(str(b)) is first
    count.release_pictures()


# ---------------------------------------------------------------- AVIF results
def test_avif_round_trip_small_and_close(tmp_path):
    img = _board(1200, 1600)
    p = str(tmp_path / "Gökul" / "r.avif")
    os.makedirs(os.path.dirname(p))
    assert imio.imwrite(p, img, [imio.AVIF_QUALITY, 55], info={"light_level": 39})
    back = imio.imread(p)
    assert back.shape == img.shape
    assert cv2.PSNR(img, back) > 30
    assert imio.read_info(p) == {"light_level": 39}
    png = str(tmp_path / "r.png")
    imio.imwrite(png, img)
    assert os.path.getsize(p) < os.path.getsize(png) / 4


def test_saved_settings_move_to_avif_once():
    from vision_station.ui.settings_dialog import load_result_settings

    class QS:
        def __init__(self, raw):
            self.raw = raw

        def value(self, _k):
            return self.raw
    import json
    old = load_result_settings(QS(json.dumps({"folder": "D:\\Results", "format": "png",
                                              "quality": 97})))
    assert (old["format"], old["quality"], old["folder"]) == ("avif", 55, "D:\\Results")
    chosen = load_result_settings(QS(json.dumps({"format": "jpg", "quality": 90,
                                                 "format_v": 2})))
    assert (chosen["format"], chosen["quality"]) == ("jpg", 90), "a later choice is kept"


def test_save_with_markings_good_and_ng(tmp_path):
    base = {"folder": str(tmp_path), "clean_good": True, "format": "avif", "quality": 55}
    assert result_images.kinds(base, "PASS") == (False, True)
    assert result_images.kinds(base, "FAIL") == (True, True)
    on = dict(base, marked_good=True, marked_ng=True)
    assert result_images.kinds(on, "PASS") == (True, True)
    off = dict(base, marked_good=False, marked_ng=False)
    assert result_images.kinds(off, "FAIL") == (False, True)
    ann, orig = result_images.paths_for(on, "Top", "PASS")
    assert ann.endswith("_ACCEPT.avif") and orig.endswith("_original.avif")
    res = {"verdict": "PASS", "tools": []}
    out = result_images.write(on, _board(), res, "Top")
    assert len(out) == 2 and all(os.path.isfile(p) for p in out)


# ---------------------------------------------------------------- the scanner
class KeyenceSettings:
    """An SR-1000 answering RP/WP/SAVE/RESET; set to trigger itself."""

    def __init__(self):
        self.params = {"006": "1", "010": "1", "200": "1"}
        self.saved = False
        self.out = b""

    def write(self, data):
        t = data.decode().strip()
        if t.startswith("RP,"):
            n = t[3:]
            self.out += ("OK,RP,%s\r" % self.params.get(n, "0")).encode()
        elif t.startswith("WP,"):
            _, n, v = t.split(",")
            self.params[n] = v
            self.out += b"OK,WP\r"
        elif t == "SAVE":
            self.saved = True
            self.out += b"OK,SAVE\r"
        elif t == "RESET":
            self.out += b"OK\r"
        elif t == "LOFF":
            self.out += b"ERROR\r"

    def read(self, n):
        time.sleep(0.002)
        got, self.out = self.out[:n], self.out[n:]
        return got

    def reset_input_buffer(self):
        self.out = b""

    def close(self):
        pass


def test_a_self_triggering_reader_is_put_back_to_command_only(monkeypatch):
    from vision_station.hardware.auto_scanner import AutoReader
    dev = KeyenceSettings()
    rd = AutoReader({"mode": "auto"}, lambda c: None, lambda s, t: None)
    monkeypatch.setattr(rd._stop, "wait", lambda s=None: False)     # no 6 s reboot wait
    rd._s = dev
    assert sorted(rd.command_only()) == ["006", "010", "200"]
    assert dev.params == {"006": "0", "010": "0", "200": "0"} and dev.saved
    dev.saved = False
    assert rd.command_only() == [] and not dev.saved, "set right: nothing written"


# ---------------------------------------------------------------- the light
def test_a_missed_job_level_is_sent_again_before_the_picture():
    from test_light import FakeController, _light
    dev = FakeController(level=20)
    lt = _light(dev, set_brightness=True, brightness=[20] * 4, on_before_ms=0)
    lt.hold("run 1")
    assert dev.lit()
    real = dev.write
    fails = {"n": 1}

    def flaky(data):
        if data.decode()[1] == "3" and fails["n"]:
            fails["n"] -= 1
            raise OSError("Write timeout")        # as on the line, 12-10
        return real(data)
    dev.write = flaky
    assert lt.use_job_level("job_1", 39) == 39
    assert dev.level[1] == 39, "the picture is taken at the job's level, not the last one's"
    assert dev.lit(), "and with the light on"
    lt.shutdown()


def test_only_the_last_two_unpacked_packages_are_kept(tmp_path, monkeypatch):
    from vision_station.results_app import home
    monkeypatch.setenv("VS_RESULT_HOME", str(tmp_path))
    base = home.base_folder()
    for i, age in enumerate((300, 200, 100, 50)):
        d = os.path.join(base, "p%d" % i)
        os.makedirs(d)
        j = os.path.join(d, "unpacked.json")
        open(j, "w").write("{}")
        t = time.time() - age
        os.utime(j, (t, t))
    gone = home.prune(keep=os.path.join(base, "p0"))
    left = sorted(os.listdir(base))
    assert left == ["p0", "p2", "p3"], left
    assert len(gone) == 1


def test_unsure_text_reason_never_reads_as_equal_to_the_minimum():
    """R15 read right but NG: "confidence 0.99, below the minimum 0.99" --
    0.987 was rounded up. The reason now shows the real shortfall."""
    from vision_station.tools.text import _unsure_note
    msg = _unsure_note([{"confidence": 0.9876, "text": "R15"}], 0.99)
    assert "0.987" in msg and "0.990" in msg and "'R15'" in msg


def test_an_old_yolo_teachings_weights_are_removed_but_its_model_kept(tmp_path):
    """2026-12-15 project size: advanced/model.pt (YOLO, ~40 MB) is read by
    nothing since Vision on Rust trains; the model it made (.onnx) still runs."""
    from vision_station.core import dedupe
    adv = tmp_path / "job" / "sides" / "a" / "advanced"
    adv.mkdir(parents=True)
    (adv / "model.pt").write_bytes(b"pt" * 100)
    (adv / "model.onnx").write_bytes(b"onnx")
    lone = tmp_path / "other" / "advanced"
    lone.mkdir(parents=True)
    (lone / "model.pt").write_bytes(b"pt")          # no model beside it: left alone
    dedupe.link_duplicates(str(tmp_path))
    assert not (adv / "model.pt").exists() and (adv / "model.onnx").exists()
    assert (lone / "model.pt").exists()
