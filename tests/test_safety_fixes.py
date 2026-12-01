"""The safety fixes of 2026-12-01: an empty recipe never passes, a missing
capture is an error, recipes are saved whole, tools do not share settings
with the recipe, the results log says when it falls behind, and the line
server limits what one client can do."""
import json
import os

import numpy as np
import pytest

from vision_station.core import atomic
from vision_station.core.engine import Project


def _project(tmp_path, tools):
    d = tmp_path / "p"
    d.mkdir()
    (d / "project.json").write_text(json.dumps({"name": "p", "tools": tools}), encoding="utf-8")
    return Project(str(d))


def _hist(tid="h", **p):
    params = {"roi": [0, 0, 10, 10]}
    params.update(p)
    return {"id": tid, "type": "histogram", "params": params}


IMG = np.full((20, 20, 3), 128, np.uint8)


# -- P0-01 -----------------------------------------------------------------
def test_recipe_without_checks_fails(tmp_path):
    res = _project(tmp_path, []).inspect(IMG)
    assert res["verdict"] == "FAIL"
    assert "no active checks" in res["aborted"]


def test_recipe_with_every_check_off_fails(tmp_path):
    res = _project(tmp_path, [_hist(enabled=False)]).inspect(IMG)
    assert res["verdict"] == "FAIL"


def test_recipe_with_a_check_still_passes(tmp_path):
    res = _project(tmp_path, [_hist()]).inspect(IMG)
    assert res["verdict"] == "PASS"
    assert res["aborted"] is None


# -- P0-02 -----------------------------------------------------------------
def test_missing_capture_from_station_is_error(tmp_path):
    p = _project(tmp_path, [_hist(capture="short")])
    res = p.inspect({"default": IMG})
    assert res["verdict"] == "FAIL"
    assert res["tools"][0]["status"] == "error"
    assert res["captures_missing"] == ["short"]


def test_single_picture_still_falls_back(tmp_path):
    # trying a recipe on one image from disk keeps working
    res = _project(tmp_path, [_hist(capture="short")]).inspect(IMG)
    assert res["tools"][0]["status"] == "pass"
    assert res["captures_missing"] == ["short"]


def test_processed_image_not_made_is_error(tmp_path):
    # reads the output of a tool that comes later, so it was never produced
    tools = [_hist("h", capture="proc"),
             {"id": "proc", "type": "image_process", "params": {}}]
    res = _project(tmp_path, tools).inspect(IMG)
    assert res["tools"][0]["status"] == "error"
    assert res["verdict"] == "FAIL"


# -- P0-04 -----------------------------------------------------------------
def test_tools_do_not_share_nested_settings(tmp_path):
    p = _project(tmp_path, [_hist()])
    p.tools[0].p["roi"][0] = 5
    assert p.spec["tools"][0]["params"]["roi"][0] == 0
    assert p.build_tools()[0].p["roi"][0] == 0


# -- P0-05 -----------------------------------------------------------------
def test_atomic_write_replaces_whole(tmp_path):
    f = tmp_path / "r.json"
    atomic.write_json(str(f), {"a": 1})
    atomic.write_json(str(f), {"a": 2})
    assert json.loads(f.read_text(encoding="utf-8")) == {"a": 2}
    assert os.listdir(tmp_path) == ["r.json"]          # no temporary left behind


def test_failed_save_keeps_old_recipe(tmp_path):
    p = _project(tmp_path, [_hist()])
    before = open(p.path, encoding="utf-8").read()
    with pytest.raises(TypeError):
        p.save({"name": "p", "tools": [], "bad": object()})     # cannot be written
    assert open(p.path, encoding="utf-8").read() == before
    assert sorted(os.listdir(p.folder)) == ["project.json"]


# -- P0-03 -----------------------------------------------------------------
def test_results_log_records_inspection_time_and_reports_drops(tmp_path):
    from vision_station.core.results import ResultStore
    st = ResultStore(str(tmp_path), "p", queue_size=1)
    try:
        st._stop.set()                 # hold the writer so the queue fills
        st._thread.join(2)
        res = {"id": "x", "verdict": "PASS", "timestamp": 1000.0, "tools": []}
        st.log(res)
        assert st.problem() == ""
        st.log(dict(res, id="y"))
        assert st.stats()["dropped"] == 1
        assert "not recorded" in st.problem()
        conn = st._connect()
        st._write_one(conn, res, None, "")
        assert conn.execute("SELECT ts FROM runs").fetchone()[0] == 1000.0
        conn.close()
    finally:
        st.close()


# -- P0-06 -----------------------------------------------------------------
def test_line_server_limits(qapp_or_skip):
    from PySide6.QtCore import QObject, Signal
    from PySide6.QtNetwork import QTcpSocket
    from PySide6.QtTest import QTest
    from vision_station.core import comms

    class FakeStation(QObject):
        jobResult = Signal(str, object)
        runError = Signal(str, str)
        runFinished = Signal()
        running = False
        jobs = []

    srv = comms.LineServer(FakeStation(), port=0, host="127.0.0.1", max_clients=1)
    assert srv.start(), srv.error
    try:
        a = QTcpSocket()
        a.connectToHost("127.0.0.1", srv.port)
        assert a.waitForConnected(2000)
        QTest.qWait(100)
        assert len(srv.clients) == 1
        b = QTcpSocket()
        b.connectToHost("127.0.0.1", srv.port)
        b.waitForConnected(2000)
        QTest.qWait(200)
        assert len(srv.clients) == 1                       # second refused
        a.write(b"PING\n")
        a.waitForBytesWritten(1000)
        QTest.qWait(100)
        assert b"PONG" in bytes(a.readAll())
        a.write(b"x" * (comms.MAX_LINE + 10))              # no newline: dropped
        a.waitForBytesWritten(1000)
        QTest.qWait(300)
        assert len(srv.clients) == 0
    finally:
        srv.stop()


def test_bad_bind_address_is_reported(qapp_or_skip):
    from PySide6.QtCore import QObject, Signal
    from vision_station.core import comms

    class FakeStation(QObject):
        jobResult = Signal(str, object)
        runError = Signal(str, str)
        runFinished = Signal()

    srv = comms.LineServer(FakeStation(), port=0, host="not-an-ip")
    assert not srv.start()
    assert "not an address" in srv.error


@pytest.fixture
def qapp_or_skip():
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:
        pytest.skip("PySide6 not installed")
    return QApplication.instance() or QApplication([])
