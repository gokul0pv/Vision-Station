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


# -- P0-07 (light): every packaged file checked against its SHA-256 ----------
DEMO = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "projects", "demo_led_panel")


@pytest.fixture
def vsp(tmp_path, monkeypatch):
    from vision_station.core import package
    monkeypatch.setenv("VISION_STATION_CACHE", str(tmp_path / "cache"))
    path = str(tmp_path / "demo.vsp")
    m = package.export_package(DEMO, path)
    return path, m


def _rewrite(src, dst, change):
    """A copy of a zip with change(name, data) -> data or None (left out)."""
    import zipfile
    with zipfile.ZipFile(src) as zi, zipfile.ZipFile(dst, "w") as zo:
        for info in zi.infolist():
            data = change(info.filename, zi.read(info))
            if data is not None:
                zo.writestr(info, data)


def test_manifest_lists_every_file(vsp):
    import zipfile
    path, m = vsp
    names = {n for n in zipfile.ZipFile(path).namelist() if n != "manifest.json"}
    assert set(m["files"]) == names
    assert all(len(h) == 64 for h in m["files"].values())


def test_changed_file_in_package_is_refused(vsp, tmp_path):
    from vision_station.core import vsruntime
    path, m = vsp
    victim = next(n for n in m["files"] if n.endswith("project.json"))
    bad = str(tmp_path / "bad.vsp")
    _rewrite(path, bad, lambda n, d: d + b" " if n == victim else d)
    with pytest.raises(vsruntime.PackageDamaged, match="changed"):
        vsruntime.load(bad)


def test_added_and_missing_files_are_refused(vsp, tmp_path):
    from vision_station.core import package, vsruntime
    path, m = vsp
    victim = next(n for n in m["files"] if n.startswith("app/"))
    bad = str(tmp_path / "bad.vsp")
    _rewrite(path, bad, lambda n, d: None if n == victim else d)
    with pytest.raises(vsruntime.PackageDamaged, match="missing"):
        vsruntime.verify_zip(bad, m)
    with pytest.raises(vsruntime.PackageDamaged):
        package.import_package(bad, str(tmp_path / "projects"))
    assert not (tmp_path / "projects").exists() or not os.listdir(tmp_path / "projects")


def test_changed_unpacked_copy_is_unpacked_again(vsp):
    from vision_station.core import vsruntime
    path, m = vsp
    root = vsruntime._extract(path)
    victim = next(n for n in m["files"] if n.endswith("project.json"))
    target = os.path.join(root, *victim.split("/"))
    with open(target, "a", encoding="utf-8") as f:
        f.write(" ")
    app = vsruntime.load(path)                 # repaired from the package
    assert app is not None
    assert vsruntime._sha256_file(target) == m["files"][victim]


def test_old_package_without_list_still_loads(vsp, tmp_path):
    from vision_station.core import vsruntime
    path, _m = vsp
    old = str(tmp_path / "old.vsp")

    def strip(n, d):
        if n == "manifest.json":
            mm = json.loads(d)
            mm.pop("files")
            return json.dumps(mm).encode()
        return d
    _rewrite(path, old, strip)
    assert vsruntime.load(old) is not None


# -- P1-02: a model retrained in place is loaded again ------------------------
def _scale_model(path, k):
    import onnx
    from onnx import TensorProto, helper
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3])
    kk = helper.make_tensor("k", TensorProto.FLOAT, [1], [float(k)])
    g = helper.make_graph([helper.make_node("Mul", ["x", "k"], ["y"])], "g", [x], [y], [kk])
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.save(m, path)


def test_model_replaced_at_same_path_is_reloaded(tmp_path):
    pytest.importorskip("onnx")
    from vision_station.core import inference
    path = str(tmp_path / "m.onnx")
    x = np.ones((1, 3), np.float32)
    _scale_model(path, 1)
    a = inference.load(path, "onnxruntime", "accuracy", "CPU")
    assert inference.load(path, "onnxruntime", "accuracy", "CPU") is a     # still cached
    assert float(a(x)[0][0, 0]) == 1.0
    _scale_model(path, 2)                                   # retrained, same file name
    st = os.stat(path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000))
    b = inference.load(path, "onnxruntime", "accuracy", "CPU")
    assert b is not a
    assert float(b(x)[0][0, 0]) == 2.0
    assert sum(1 for k in inference._CACHE if k[0] == os.path.abspath(path)) == 1


# -- P1-05 (light): a trigger's own ID comes back on its answers --------------
def test_trigger_id_is_echoed(qapp_or_skip):
    from PySide6.QtCore import QObject, Signal
    from vision_station.core import comms

    class Sock:
        def __init__(self):
            self.out = b""

        def write(self, b):
            self.out += b

        def flush(self):
            pass

    class Station(QObject):
        jobResult = Signal(str, object)
        runError = Signal(str, str)
        runFinished = Signal()
        running = False
        jobs = [{"pid": "app/top", "name": "Top"}]
        last = {}

        def run_once(self, pids):
            self.jobResult.emit("app/top", {"verdict": "PASS", "total_ms": 12.0, "tools": []})
            self.runFinished.emit()
            return True

    srv = comms.LineServer(Station())
    s = Sock()
    srv.clients.append(s)
    srv._handle(s, "TRIGGER Top ID=part-0042")
    lines = s.out.decode().split("\r\n")
    assert lines[0] == "RESULT top PASS 12 - ID=part-0042"
    assert lines[1] == "DONE PASS 1 ID=part-0042"
    s.out = b""
    srv._handle(s, "TRIGGER")                              # old form: unchanged
    assert s.out.decode().split("\r\n")[:2] == ["RESULT top PASS 12 -", "DONE PASS 1"]
    s.out = b""
    srv._handle(s, "TRIGGER ID=bad id!")
    assert s.out.startswith(b"ERROR no job") or s.out.startswith(b"ERROR ID")


# -- P1-10: watchdog for a run that never answers ----------------------------
def test_overdue_run_reports_not_inspected_and_ignores_late_results(qapp_or_skip, tmp_path):
    from vision_station.ui.main_window import Station
    st = Station(str(tmp_path / "projects"))
    try:
        errors, finished = [], []
        st.runError.connect(lambda pid, msg: errors.append((pid, msg)))
        st.runFinished.connect(lambda: finished.append(1))
        st.run_limit_s = 5
        st.running, st._seq = True, 7
        st._outstanding = {7: {"top", "bottom"}}
        st._on_failed(7, "bottom", "camera gone")          # one answered
        errors.clear()
        st._overdue(6)                                     # an older run: nothing
        assert st.running and not finished
        st._overdue(7)
        assert errors == [("top", "no result within 5 s - not inspected")]
        assert finished == [1] and not st.running and st._seq == 8
        st._on_done(7, "top", {"verdict": "PASS", "tools": []})   # the stuck one, late
        assert "top" not in st.last
    finally:
        st.shutdown()


def test_recipe_of_image_steps_only_fails(tmp_path):
    res = _project(tmp_path, [{"id": "ip", "type": "image_process", "params": {}}]).inspect(IMG)
    assert res["verdict"] == "FAIL"
    assert "no active checks" in res["aborted"]


def test_runtime_verdict_of_nothing_is_incomplete(vsp):
    from vision_station.core import vsruntime
    app = vsruntime.load(vsp[0])
    assert app.verdict({}) == "INCOMPLETE"


# -- checks side by side: the same results as one after another --------------
def _many_checks(tmp_path, n=24, extra=()):
    """The demo's reference with an align and n presence checks over it."""
    import shutil
    d = tmp_path / "many"
    shutil.copytree(DEMO, d, ignore=shutil.ignore_patterns("results"))
    spec = json.loads((d / "project.json").read_text(encoding="utf-8"))
    tools = [t for t in spec["tools"] if t["type"] == "align"]
    rng = np.random.default_rng(3)
    for k in range(n):
        x, y = int(rng.integers(0, 560)), int(rng.integers(0, 380))
        tools.append({"id": "p%02d" % k, "type": "presence",
                      "params": {"roi": [x, y, 40, 30], "min_score": 0.6}})
    tools.extend(extra)
    spec["tools"] = tools
    (d / "project.json").write_text(json.dumps(spec), encoding="utf-8")
    return Project(str(d))


def _both(monkeypatch, p, img):
    from vision_station.core import engine
    out = []
    for threads in (1, 8):
        monkeypatch.setattr(engine, "CHECK_THREADS", threads)
        monkeypatch.setattr(engine, "_POOL", None)
        res = p.inspect(img)
        out.append((res["verdict"], res["aborted"],
                    [json.dumps({k: v for k, v in t.items() if k != "ms"},   # timing differs
                                sort_keys=True, default=str) for t in res["tools"]]))
    return out


def test_parallel_checks_give_identical_results(tmp_path, monkeypatch):
    import cv2
    p = _many_checks(tmp_path)
    ref = p.reference.copy()
    moved = np.roll(ref, (3, 5), axis=(0, 1))
    damaged = moved.copy()
    cv2.rectangle(damaged, (100, 100), (300, 250), (0, 0, 0), -1)
    for img in (ref, moved, damaged):
        seq, par = _both(monkeypatch, p, img)
        assert seq == par
    assert any('"fail"' in t for t in par[2])          # the damage was seen


def test_parallel_check_error_is_the_same_error(tmp_path, monkeypatch):
    from vision_station.tools import count
    p = _many_checks(tmp_path, n=6)

    def boom(self, image, ctx):
        if self.id == "p03":
            raise RuntimeError("sensor glitch")
        return real(self, image, ctx)
    real = count.Presence.run
    monkeypatch.setattr(count.Presence, "run", boom)
    seq, par = _both(monkeypatch, p, p.reference)
    assert seq == par
    assert any("RuntimeError: sensor glitch" in t for t in par[2])


def test_parallel_checks_after_failed_alignment_are_not_reported(tmp_path, monkeypatch):
    p = _many_checks(tmp_path, n=8)
    blank = np.zeros_like(p.reference)
    seq, par = _both(monkeypatch, p, blank)
    assert seq == par and "alignment failed" in (par[1] or "")
    assert len(par[2]) == 1                             # only the align result
