"""The station inspecting in the engine process (Station.engine_mode
"process"): the same board, the same results, the window never inspecting."""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from test_board_cycle import CODE, GOOD, _settle, _three_jobs, qapp  # noqa: E402,F401
from test_board_cycle import qb as _qb_thread                        # noqa: E402,F401


@pytest.fixture
def qb(qapp, tmp_path, monkeypatch, request):
    monkeypatch.setenv("VS_ENGINE", "process")
    gen = _qb_thread.__wrapped__(qapp, tmp_path, monkeypatch) if hasattr(
        _qb_thread, "__wrapped__") else None
    if gen is None:
        pytest.skip("qb fixture not reusable")
    w = next(gen)
    yield w
    try:
        next(gen)
    except StopIteration:
        pass


def _no_window_inspection(monkeypatch):
    from vision_station.core import engine
    calls = []
    real = engine.Project.inspect

    def spy(self, *a, **k):
        if k.get("source") not in ("teach", "warm-up"):
            calls.append(self.id)
        return real(self, *a, **k)
    monkeypatch.setattr(engine.Project, "inspect", spy)
    return calls


def test_a_two_side_board_runs_through_the_engine(qb, tmp_path, monkeypatch):
    pids, _pics = _three_jobs(qb, tmp_path)
    assert qb.station.engine_mode == "process" and qb.station._engine is not None
    calls = _no_window_inspection(monkeypatch)
    assert qb.barcode_scanned(CODE)
    _settle(qb)
    assert qb.cycle.taken == 1 and set(qb.station.last) == {pids[0]}
    for _ in range(2):
        assert qb.capture_next()
        _settle(qb)
    assert qb.cycle is None and qb.last_cycle.verdict() == "PASS"
    assert calls == [], "the window inspected: %s" % calls


def test_an_unsaved_edit_is_inspected(qb, tmp_path):
    pids, _pics = _three_jobs(qb, tmp_path)
    p = qb.station.projects[pids[0]]
    loc = next(t for t in p.spec["tools"] if t["type"] == "align")
    loc["params"]["min_score"] = 1.01                 # edited, not saved
    qb.station.run_once([pids[0]], gate=False)
    qb.station.wait(60)
    assert qb.station.last[pids[0]]["verdict"] == "FAIL"


def test_saving_a_job_reloads_it_in_the_engine(qb, tmp_path, monkeypatch):
    pids, _pics = _three_jobs(qb, tmp_path)
    sent = []
    real = qb.station._engine.reload
    monkeypatch.setattr(qb.station._engine, "reload", lambda pid: sent.append(pid) or real(pid))
    qb.save_job(pids[1])
    assert pids[1] in sent


def test_engine_crash_keeps_the_board_on_the_same_side(qb, tmp_path, monkeypatch):
    pids, _pics = _three_jobs(qb, tmp_path)
    assert qb.barcode_scanned(CODE)
    _settle(qb)
    assert qb.cycle.current()["pid"] == pids[1]
    c = qb.station._engine
    real = c._send
    killed = []

    def kill_then_send(msg):
        if msg[0] == "inspect" and not killed:
            killed.append(True)
            c.process.kill()
            c.process.join(10)
        return real(msg)
    monkeypatch.setattr(c, "_send", kill_then_send)
    qb.capture_next()
    _settle(qb)
    import time
    from PySide6.QtWidgets import QApplication
    t0 = time.time()
    while qb.station.engine_note != "Engine restarted" and time.time() - t0 < 60:
        QApplication.processEvents()
        time.sleep(0.01)
    assert killed and qb.cycle is not None
    assert qb.cycle.current()["pid"] == pids[1], "the board moved on without its picture"
    assert qb.station.engine_note == "Engine restarted"
    monkeypatch.setattr(c, "_send", real)
    for _ in range(2):
        assert qb.capture_next()
        _settle(qb)
    assert qb.cycle is None and qb.last_cycle.done


def test_no_engine_falls_back_to_the_thread(qapp, tmp_path, monkeypatch):
    from vision_station.engine import host

    def broken(workers=1):
        raise OSError("cannot start")
    monkeypatch.setattr(host, "spawn", broken)
    monkeypatch.setenv("VS_ENGINE", "process")
    gen = _qb_thread.__wrapped__(qapp, tmp_path, monkeypatch)
    qb = next(gen)
    try:
        pids, _pics = _three_jobs(qb, tmp_path)
        assert qb.station.engine_mode == "thread"
        assert qb.station.engine_note == "Engine in window process"
        assert qb.barcode_scanned(CODE)
        _settle(qb)
        for _ in range(2):
            qb.capture_next()
            _settle(qb)
        assert qb.cycle is None and qb.last_cycle.done
    finally:
        try:
            next(gen)
        except StopIteration:
            pass


def test_the_window_process_holds_no_models_after_a_board(qb, tmp_path, monkeypatch):
    """Inspections run in the engine; the window loads no network, OCR or
    surface model -- they would sit in memory twice on the line PC. Models
    load in the window only when a job is taught (Build's preview)."""
    from vision_station.core import advanced
    from vision_station.tools import defect, ocr_engine
    # empty to start with: an earlier test in this process (the thread
    # fallback) may have loaded models into these module-wide caches
    monkeypatch.setattr(advanced, "_NETS", {})
    monkeypatch.setattr(defect.Anomaly, "_sessions", {})
    monkeypatch.setitem(ocr_engine._STATE, "models", None)
    pids, _pics = _three_jobs(qb, tmp_path)
    assert qb.barcode_scanned(CODE)
    _settle(qb)
    for _ in range(2):
        qb.capture_next()
        _settle(qb)
    assert qb.cycle is None and qb.last_cycle.done
    assert advanced._NETS == {}
    assert defect.Anomaly._sessions == {}
    assert ocr_engine._STATE["models"] is None
