"""The window's side of the engine process (vision_station/engine/client.py):
the same signals the inspection thread gave, a dead engine noticed and
replaced, and nothing left running when the window closes."""
import multiprocessing
import os
import shutil
import sys
import time

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication                  # noqa: E402

from vision_station.core import imio                        # noqa: E402

DEMO = os.path.join(HERE, "projects", "demo_led_panel")
GOOD = os.path.join(DEMO, "good.png")
PID = "demo_led_panel"


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def client(qapp, tmp_path):
    from vision_station.engine.client import EngineClient
    root = tmp_path / "projects"
    shutil.copytree(DEMO, str(root / PID), ignore=shutil.ignore_patterns("results", "dataset"))
    c = EngineClient(workers=1)
    events = []
    c.done.connect(lambda seq, pid, res: events.append(("done", seq, pid, res)))
    c.failed.connect(lambda seq, pid, msg: events.append(("failed", seq, pid, msg)))
    c.finished.connect(lambda seq: events.append(("finished", seq)))
    c.restarted.connect(lambda why: events.append(("restarted", why)))
    c.load(str(root), [PID])
    c.events = events
    c.root = str(root)
    yield c
    c.close()


def _pump(qapp, until, timeout=60.0):
    t0 = time.time()
    while not until() and time.time() - t0 < timeout:
        qapp.processEvents()
        time.sleep(0.005)
    return until()


def _job(c):
    from vision_station.core.engine import Project
    p = Project(os.path.join(c.root, PID))
    return (PID, p, imio.imread(GOOD), p.spec, None, None)


def test_results_arrive_as_signals_in_order(qapp, client):
    client.run(1, [_job(client)])
    assert _pump(qapp, lambda: ("finished", 1) in client.events)
    kinds = [e[0] for e in client.events if e[0] in ("done", "failed", "finished")]
    assert kinds == ["done", "finished"], kinds
    res = client.events[0][3]
    assert res["verdict"] == "PASS" and res["input_image"].shape[2] == 3


def test_a_killed_engine_fails_the_run_and_comes_back(qapp, client):
    client.run(1, [_job(client)])
    assert _pump(qapp, lambda: ("finished", 1) in client.events)
    client.events.clear()
    client.run(2, [_job(client)])
    client.process.kill()
    assert _pump(qapp, lambda: ("finished", 2) in client.events)
    assert any(e[0] == "failed" and e[1] == 2 and "engine stopped" in e[3]
               for e in client.events) or any(e[0] == "done" and e[1] == 2
                                               for e in client.events)
    assert _pump(qapp, lambda: any(e[0] == "restarted" for e in client.events))
    client.events.clear()
    client.run(3, [_job(client)])
    assert _pump(qapp, lambda: ("finished", 3) in client.events)
    assert [e[0] for e in client.events if e[0] in ("done", "failed")] == ["done"]
    assert client.alive


def test_close_leaves_no_child(qapp, client):
    client.run(1, [_job(client)])
    assert _pump(qapp, lambda: ("finished", 1) in client.events)
    proc = client.process
    client.close()
    assert proc.exitcode == 0
    assert multiprocessing.active_children() == []
    from vision_station.engine import shm
    assert shm.held() == []


def test_no_engine_means_not_alive(qapp, tmp_path):
    from vision_station.engine.client import EngineClient

    def broken(workers=1):
        raise OSError("cannot start")
    c = EngineClient(workers=1, spawn=broken)
    c.load(str(tmp_path), [])
    assert not c.alive
    c.close()
