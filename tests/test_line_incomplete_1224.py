"""24 December: with "Send every run's results to all connected clients" on, a
run started by the operator or by Continuous was told as DONE PASS although one
of its jobs had no picture, and nothing was told when none had one. A
controller that only listens let the part go. Such a run is INCOMPLETE.

    python -m pytest tests/test_line_incomplete_1224.py -q
"""
import os
import shutil
import socket
import sys
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
pytest.importorskip("PySide6")
from PySide6.QtCore import QEvent, QObject, QSettings, Signal  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from vision_station.core.comms import LineServer  # noqa: E402


class FakeStation(QObject):
    jobResult, runError = Signal(str, object), Signal(str, str)
    runFinished, noPicture = Signal(), Signal()

    def __init__(self):
        super().__init__()
        self.jobs = [{"pid": "app/a", "name": "A"}, {"pid": "app/b", "name": "B"}]
        self.running, self.last, self.barcode = False, {}, None

    def run_once(self, pids):
        for p in pids:                       # no camera and no picture: said at once
            self.runError.emit(p, "no image: empty folder")
        self.noPicture.emit()
        return False


@pytest.fixture(scope="module")
def qapp():
    yield QApplication.instance() or QApplication([])


def _res(verdict="PASS"):
    return {"verdict": verdict, "total_ms": 10.0, "tools": []}


class Line:
    def __init__(self, broadcast=True):
        self.app = QApplication.instance()
        self.st = FakeStation()
        self.srv = LineServer(self.st, port=0, host="127.0.0.1", broadcast=broadcast)
        assert self.srv.start()
        self.c = socket.create_connection(("127.0.0.1", self.srv.port))
        self.c.setblocking(False)
        t = time.time()
        while not self.srv.clients and time.time() - t < 3:
            self.app.processEvents()

    def heard(self, ms=60):
        end, got = time.time() + ms / 1000, b""
        while time.time() < end:
            self.app.processEvents()
            try:
                got += self.c.recv(4096)
            except BlockingIOError:
                time.sleep(0.002)
        return got.decode().split("\r\n")[:-1]

    def close(self):
        self.c.close()
        self.srv.stop()                      # as the window does it: dropped without
        self.srv.deleteLater()               # deleteLater, Qt crashes in a later test
        self.srv = None
        self.app.processEvents()
        QApplication.sendPostedEvents(None, QEvent.DeferredDelete)


@pytest.fixture
def line(qapp):
    ln = Line()
    yield ln
    ln.close()


@pytest.mark.parametrize("error_first", [True, False])
def test_a_job_without_a_picture_makes_the_run_incomplete(line, error_first):
    steps = [lambda: line.st.runError.emit("app/b", "no image: camera not found"),
             lambda: line.st.jobResult.emit("app/a", _res())]
    for s in steps if error_first else steps[::-1]:
        s()
    line.st.runFinished.emit()
    assert line.heard() == ["RESULT a PASS 10 -", "DONE INCOMPLETE 2"]


def test_a_run_without_any_picture_is_told(line):
    line.st.runError.emit("app/a", "no image")
    line.st.runError.emit("app/b", "no image")
    line.st.runFinished.emit()               # the camera's pictures: the run had begun
    assert line.heard() == ["DONE INCOMPLETE 2"]
    line.st.runError.emit("app/a", "no image")
    line.st.noPicture.emit()                 # picture files: the run never began
    assert line.heard() == ["DONE INCOMPLETE 1"]


def test_the_next_good_run_is_not_blamed_for_it(line):
    line.st.runError.emit("app/b", "no image")
    line.st.runFinished.emit()
    line.heard()
    line.st.jobResult.emit("app/a", _res())
    line.st.runFinished.emit()
    assert line.heard() == ["RESULT a PASS 10 -", "DONE PASS 1"]


def test_good_and_bad_runs_are_told_as_before(line):
    for verdict, done in (("PASS", "PASS"), ("FAIL", "FAIL")):
        line.st.jobResult.emit("app/a", _res())
        line.st.jobResult.emit("app/b", _res(verdict))
        line.st.runFinished.emit()
        assert line.heard() == ["RESULT a PASS 10 -", "RESULT b %s 10 -" % verdict, "DONE %s 2" % done]
    line.st.runFinished.emit()
    assert line.heard() == [], "a run of nothing says nothing"


def test_a_trigger_is_answered_once(line):
    line.c.setblocking(True)
    line.c.sendall(b"TRIGGER ID=7\n")
    line.c.setblocking(False)
    assert line.heard(120) == ["RESULT a ERROR 0 no-image:-empty-folder ID=7",
                               "RESULT b ERROR 0 no-image:-empty-folder ID=7", "DONE INCOMPLETE 2 ID=7"]


def test_without_broadcast_nothing_is_told(qapp):
    ln = Line(broadcast=False)
    try:
        ln.st.runError.emit("app/a", "no image")
        ln.st.noPicture.emit()
        ln.st.runError.emit("app/a", "no image")
        ln.st.runFinished.emit()
        assert ln.heard() == []
    finally:
        ln.close()


@pytest.fixture
def qb(qapp, tmp_path, monkeypatch):
    """The window on a private copy of the demo, as in test_quickbuild.py."""
    from vision_station.ui import main_window as V
    shutil.copytree(os.path.join(HERE, "projects", "demo_led_panel"), str(tmp_path / "projects" / "demo_led_panel"),
                    ignore=shutil.ignore_patterns("results", "dataset"))
    ini = str(tmp_path / "layout.ini")
    monkeypatch.setattr(V.QuickBuild, "_settings", lambda self: QSettings(ini, QSettings.IniFormat))
    w = V.QuickBuild(str(tmp_path / "projects"))
    w.show()
    QApplication.processEvents()
    yield w
    w.dirty.clear()
    w.close()
    QApplication.processEvents()


def test_the_real_station_says_that_no_picture_came(qb):
    """A job that reads picture files, and there are none."""
    st = qb.station
    src = st.sources[st.jobs[0]["pid"]]
    src.grab, src.uses_camera = lambda: None, lambda: False
    told = []
    st.runError.connect(lambda p, m: told.append("error"))
    st.noPicture.connect(lambda: told.append("no picture"))
    st.runFinished.connect(lambda: told.append("finished"))
    assert st.run_once(gate=False) is False
    assert told == ["error", "no picture"]
