"""Bugs found in the 2026-12-15 sweep: crash.log, light.log and a read of the
camera, light and Live Camera code."""
import importlib
import sys
import time

import numpy as np
import pytest


@pytest.fixture
def pylon_cam():
    import fake_pylon as F
    dev = F.Device("usb3")
    F.install([dev])
    from vision_station.hardware import camera as cam
    importlib.reload(cam)
    yield cam, dev
    F.uninstall()
    importlib.reload(cam)


def _wait(cond, s=5.0):
    t0 = time.time()
    while not cond() and time.time() - t0 < s:
        time.sleep(0.02)
    return cond()


def test_a_pulled_camera_ends_its_thread_with_a_reason(pylon_cam):
    """Unplugged, the grab loop retried every 0.2 s for ever and still said
    alive: every part failed "no image" until Vision Station was restarted.
    Ended, the job's source opens the camera again on the next part."""
    cam, dev = pylon_cam
    t = cam.CameraThread(0)
    t.start()
    try:
        assert _wait(lambda: t.backend == "pylon" and t.get_frame() is not None)
        dev.removed = True
        assert _wait(lambda: not t.is_alive()), "camera thread kept running unplugged"
        assert "disconnected" in (t.last_error or "").lower()
    finally:
        t.stop()


def test_a_camera_that_stops_grabbing_does_not_spin_a_core(pylon_cam):
    """grab() returns None at once when the camera is not grabbing: the loop
    round it called it thousands of times a second."""
    cam, dev = pylon_cam
    t = cam.CameraThread(0)
    t.start()
    try:
        assert _wait(lambda: t.backend == "pylon" and t.get_frame() is not None)
        pc = t._pylon_cam
        calls = [0]
        real = pc.cam.IsGrabbing

        def counting():
            calls[0] += 1
            return False
        pc.cam.IsGrabbing = counting
        time.sleep(0.5)
        pc.cam.IsGrabbing = real
        assert calls[0] < 100, "%d grab attempts in 0.5 s" % calls[0]
    finally:
        t.stop()


def test_a_dead_camera_is_opened_again_for_the_next_part():
    """The job's source kept the dead handle for ever."""
    from vision_station.ui.main_window import ImageSource

    class Dead:
        backend, last_error = "pylon", "The camera was disconnected"

        def is_alive(self):
            return False

        def get_frame(self):
            return None

        def stop(self):
            pass

    class Live:
        def get_frame(self):
            return np.zeros((8, 8, 3), np.uint8)

    opened = []
    src = ImageSource(project=None)
    src.mode = "camera"
    src.camera = Dead()
    src.camera_factory = lambda i: opened.append(i) or Live()
    img = src._grab_camera()
    assert opened == [0]
    assert img is not None


def test_auto_light_with_no_picture_is_no_change_not_a_crash():
    """light.py returned `none` (NameError) when the picture was missing."""
    from vision_station.hardware import light
    c = light.Light.__new__(light.Light)        # no atexit hook, no global
    c.cfg = {"enabled": True, "port": "COM99", "auto": True}
    assert c.auto_step(None) is None


def test_an_exception_on_a_worker_thread_reaches_the_status_bar_on_the_window_thread():
    """threading.excepthook wrote the status bar from the thread that raised:
    widgets touched off the window's thread crash Qt at random."""
    import threading
    from PySide6.QtCore import Slot
    from PySide6.QtWidgets import QApplication
    from vision_station.ui import main_window as mw
    app = QApplication.instance() or QApplication([])
    seen = []

    class Note(mw._CrashNote):
        @Slot(str)
        def show(self, text):
            seen.append(threading.current_thread() is threading.main_thread())

    n = Note()
    t = threading.Thread(target=lambda: n.say.emit("x"))
    t.start()
    t.join()
    t0 = time.time()
    while not seen and time.time() - t0 < 3:
        app.processEvents()
        time.sleep(0.01)
    assert seen == [True]


def test_continuous_started_twice_runs_one_loop():
    """Glass: every 'continuous on' started another loop thread; Start pressed
    twice (or Stop, Start while a run was going) left loops racing."""
    import threading
    from vision_station.glass.server import GlassStation
    st = GlassStation.__new__(GlassStation)
    st.continuous = False
    callers = set()

    def run_once():
        callers.add(threading.get_ident())
        time.sleep(0.02)
        return {"results": {}}
    st.run_once = run_once
    st.set_continuous(True)
    st.set_continuous(False)
    st.set_continuous(True)
    st.set_continuous(True)
    time.sleep(0.4)
    st.set_continuous(False)
    time.sleep(0.1)
    assert 1 <= len(callers) <= 2     # the stopped loop may finish its one run
    callers.clear()
    time.sleep(0.6)
    assert not callers, "a loop kept running after Stop"


def test_two_threads_opening_one_camera_share_one_connection(monkeypatch):
    """The grab thread opens a dead camera again while the window may be
    opening it too: unlocked, both made a camera thread and the second was
    refused by the GigE camera."""
    import threading
    from vision_station.ui import main_window as mw
    made = []

    class Cam:
        def __init__(self):
            made.append(self)
            self._alive = True

        def is_alive(self):
            return self._alive

        def stop(self):
            self._alive = False

    def slow_new(index, settings=None):
        time.sleep(0.05)               # opening takes a moment
        return Cam()
    monkeypatch.setattr(mw, "_new_camera_thread", slow_new)
    monkeypatch.setattr(mw, "_shared_cameras", {})
    handles = []
    ts = [threading.Thread(target=lambda: handles.append(mw.SharedCamera(7))) for _ in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert len(made) == 1
    for h in handles:
        h.stop()
    assert not made[0].is_alive()
