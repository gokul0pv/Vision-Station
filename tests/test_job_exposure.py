"""12-16: the AI reference image tries the camera's exposure as well as the
light, and a job keeps the exposure it was taught at: every run of that job
takes its picture at it, the other jobs at the camera's own setting."""
import numpy as np
import pytest

from test_board_cycle import qapp, qb  # noqa: F401

from vision_station.hardware.camera import CameraSettings, CameraThread


class Thread(CameraThread):
    """A camera thread whose camera applies settings at once and delivers a
    frame per call of tick(); exposure_ms is written into the picture."""

    def __init__(self, settings):
        super().__init__(index=0, settings=settings, prefer_pylon=False)
        self.applied = []

    def is_alive(self):
        return True

    def tick(self):
        with self._lock:
            if self._settings_dirty:
                self._settings_dirty = False
                self.applied.append(self.settings.exposure_ms)
                self._applied_gen, self._applied_seq = self._gen, self._seq
            self._seq += 1
            self._frame = np.full((4, 4, 3), int(self.settings.exposure_ms), np.uint8)


def ticking(t, fn):
    import threading
    stop = threading.Event()

    def run():
        while not stop.is_set():
            t.tick()
            stop.wait(0.005)
    th = threading.Thread(target=run, daemon=True)
    th.start()
    try:
        return fn()
    finally:
        stop.set()
        th.join()


def base(ms=10.0):
    s = CameraSettings()
    s.exposure_ms = ms
    s.auto_exposure = False
    return s


def test_a_job_exposure_is_used_and_the_base_comes_back():
    t = Thread(base(10))
    img = ticking(t, lambda: t.frame_at_exposure(25))
    assert img[0, 0, 0] == 25, "the job's picture was not taken at its exposure"
    assert t.base_settings.exposure_ms == 10, "the job's exposure became the camera's setting"
    img = ticking(t, lambda: t.frame_at_exposure(None))
    assert img[0, 0, 0] == 10, "the next job got the last job's exposure"


def test_the_same_exposure_twice_changes_nothing():
    t = Thread(base(10))
    ticking(t, lambda: t.frame_at_exposure(25))
    n = len(t.applied)
    ticking(t, lambda: t.frame_at_exposure(25))
    ticking(t, lambda: t.frame_at_exposure(None))
    ticking(t, lambda: t.frame_at_exposure(None))
    assert t.applied[n:] == [10], t.applied


def test_settings_changed_meanwhile_are_the_new_base():
    t = Thread(base(10))
    ticking(t, lambda: t.frame_at_exposure(25))
    t.update_settings(base(14))                    # Settings > Camera
    img = ticking(t, lambda: t.frame_at_exposure(None))
    assert img[0, 0, 0] == 14


def test_grab_sequence_puts_the_base_back_not_a_job_exposure():
    t = Thread(base(10))
    ticking(t, lambda: t.frame_at_exposure(25))
    ticking(t, lambda: t.grab_sequence([{"id": "a", "exposure_ms": 30}]))
    assert t.base_settings.exposure_ms == 10


def test_find_best_exposure_takes_a_longer_one_when_full_light_is_too_dark():
    from vision_station.core import light_tuning as T
    state = {"level": 0, "ms": 10.0}
    scene = np.tile(np.linspace(0.1, 1.0, 64, dtype=np.float32), (48, 1))

    def grab():
        g = min(1.0, state["level"] / 255.0 * state["ms"] / 10.0 * 0.25)
        return (np.dstack([scene * g * 255] * 3)).astype(np.uint8)
    first = T.find_best_level(lambda v: state.update(level=v), grab, use_ai=False)
    assert first["level"] >= 224                          # dark even at full light
    got = T.find_best_exposure(first, lambda ms: state.update(ms=ms), grab, 10.0,
                               use_ai=False)
    assert got["exposure_ms"] > 10.0 and state["ms"] == got["exposure_ms"]


def test_find_best_exposure_keeps_the_camera_setting_when_nothing_is_gained():
    from vision_station.core import light_tuning as T
    state = {"level": 0, "ms": 10.0}
    scene = np.tile(np.linspace(0.1, 1.0, 64, dtype=np.float32), (48, 1))

    def grab():
        g = min(1.0, state["level"] / 255.0 * state["ms"] / 10.0 * 2.0)
        return (np.dstack([scene * g * 255] * 3)).astype(np.uint8)
    first = T.find_best_level(lambda v: state.update(level=v), grab, use_ai=False)
    got = T.find_best_exposure(first, lambda ms: state.update(ms=ms), grab, 10.0,
                               use_ai=False)
    assert got["exposure_ms"] == 10.0 and state["ms"] == 10.0


def test_the_ai_reference_image_keeps_an_exposure_for_its_job(qb, monkeypatch):
    from test_end_to_end import FakeCam, Line
    from test_light import opener_for
    from vision_station.ui import main_window
    from vision_station.ui import settings_dialog as settings
    from vision_station.core import light_tuning

    line = Line()
    line.lamp = 0.25                                   # too dark even at full light

    class Cam(FakeCam):
        base_settings = None
        ms = 10.0

        def frame_at_exposure(self, ms, settle=3, timeout_s=3.0):
            Cam.ms = float(ms or 10.0)
            keep = line.lamp
            line.lamp = keep * Cam.ms / 10.0
            try:
                return self.frame_after()
            finally:
                line.lamp = keep

        def update_settings(self, s, temporary=False):
            Cam.ms = 10.0
    monkeypatch.setattr(main_window, "open_camera", lambda i: Cam(line))
    monkeypatch.setattr(light_tuning, "ai_stats", lambda img: dict(parts=None, text=None))
    s = CameraSettings()
    s.exposure_ms, s.auto_exposure, s.auto_gain = 10.0, False, False
    s.balance_red = s.balance_blue = 1.0
    settings.save_camera_settings(qb._settings(), 4, s)
    qb.station.light._opener = opener_for(line.dev)
    qb.apply_light({"enabled": True, "port": "COM7", "always_on": False,
                    "on_before_ms": 0}, save=False)
    got = qb.ai_reference("Teach", camera=4)
    assert got and got["exposure_ms"] and got["exposure_ms"] > 10.0, got and got["message"]
    assert "exposure" in got["message"]
    assert Cam.ms == 10.0, "the camera was left at the job's exposure"


def test_a_job_with_its_own_exposure_takes_its_picture_at_it():
    from vision_station.ui.main_window import ImageSource

    class P:
        spec = {"camera_exposure_ms": 25.0}
        reference = None
    asked = []

    class Cam:
        backend = "pylon"
        fresh_frames = 3

        def is_alive(self):
            return True

        def frame_after(self, *a, **k):
            asked.append("plain")
            return np.zeros((2, 2, 3), np.uint8)

        def frame_at_exposure(self, ms, settle=3, timeout_s=3.0):
            asked.append(ms)
            return np.zeros((2, 2, 3), np.uint8)
    src = ImageSource(P())
    src.mode, src.camera = "camera", Cam()
    assert src.grab() is not None and asked == [25.0]
    P.spec = {}
    src.grab()
    assert asked[-1] is None, "a job without its own exposure kept the last job's"


def test_top_settings_are_distinct_and_best_first():
    from vision_station.core import light_tuning as T
    rows = [dict(level=lv, exposure_ms=ms, score=s, mean=0.4, clip=0.0)
            for lv, ms, s in ((32, 10.0, 0.5), (45, 10.0, 0.9), (50, 10.0, 0.95), (50, 10.0, 0.94),
                              (55, 10.0, 0.7), (50, 20.0, 0.8), (64, 10.0, 0.6))]
    result = {"rows": rows, "best": rows[1], "level": 45, "exposure_ms": 10.0}
    top = T.top_settings(result, 5)
    assert (top[0]["level"], top[0]["exposure_ms"]) == (45, 10.0), "the chosen one is first"
    keys = [(r["level"], r["exposure_ms"]) for r in top]
    assert len(top) == 5 and len(set(keys)) == 5
    assert keys[1:] == [(50, 10.0), (50, 20.0), (55, 10.0), (64, 10.0)]


def _line_ai_reference(qb, monkeypatch, pick=None):
    from test_end_to_end import FakeCam, Line
    from test_light import opener_for
    from vision_station.ui import main_window
    from vision_station.core import light_tuning
    line = Line()
    monkeypatch.setattr(main_window, "open_camera", lambda i: FakeCam(line))
    monkeypatch.setattr(light_tuning, "ai_stats", lambda img: dict(parts=None, text=None))
    if pick is not None:
        monkeypatch.setattr(main_window.ReferencePickerDialog, "exec", pick)
    qb.station.light._opener = opener_for(line.dev)
    qb.apply_light({"enabled": True, "port": "COM7", "always_on": False,
                    "on_before_ms": 0}, save=False)
    return line, qb.ai_reference("Teach", camera=5)


def test_the_ai_reference_offers_five_pictures_and_takes_the_one_chosen(qb, monkeypatch):
    from PySide6.QtWidgets import QDialog
    shown = {}

    def pick(dlg):
        shown["n"] = dlg.strip.count()
        shown["first"] = dlg.strip.item(0).text()
        dlg.strip.setCurrentRow(3)
        shown["level"] = dlg.chosen()["level"]
        return QDialog.Accepted
    line, got = _line_ai_reference(qb, monkeypatch, pick)
    assert shown["n"] == 5 and shown["first"].startswith("Clearest")
    assert got and got["level"] == shown["level"], "not the picture chosen"
    assert line.dev.level[1] == shown["level"]
    assert "you chose" in got["message"]


def test_cancelling_the_picker_takes_no_picture(qb, monkeypatch):
    from PySide6.QtWidgets import QDialog
    _line, got = _line_ai_reference(qb, monkeypatch, lambda dlg: QDialog.Rejected)
    assert got is None


def test_the_picker_dialog_by_keyboard(qapp):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from vision_station.ui.main_window import ReferencePickerDialog
    cands = [dict(image=np.full((300, 400, 3), 40 * i, np.uint8), level=30 + 5 * i,
                  exposure_ms=10.0, mean=0.1 * i, score=1 - 0.1 * i) for i in range(5)]
    dlg = ReferencePickerDialog(None, "Teach", cands)
    dlg.show()
    assert dlg.index == 0 and "Clearest" in dlg.caption.text()
    QTest.keyClick(dlg.strip, Qt.Key_Right)
    QTest.keyClick(dlg.strip, Qt.Key_Right)
    assert dlg.index == 2 and dlg.chosen()["level"] == 40
    assert dlg.preview.canvas._img is cands[2]["image"], "not the picture chosen, full size"
    dlg.close()
