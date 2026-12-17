"""The engine process (vision_station/engine/host.py): it loads the jobs from
disk and inspects pictures handed to it in shared memory, with the recipe
snapshot sent with each picture -- and nothing of the window or hardware."""
import copy
import json
import os
import shutil
import sys
import time

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from vision_station.core import imio                        # noqa: E402
from vision_station.engine import host, shm                 # noqa: E402

DEMO = os.path.join(HERE, "projects", "demo_led_panel")
GOOD = os.path.join(DEMO, "good.png")
BAD = os.path.join(DEMO, "bad.png")
PID = "demo_led_panel"


def recv_until(conn, kind, timeout=120.0):
    """Messages until one of `kind`; the others are returned too."""
    seen = []
    t0 = time.time()
    while time.time() - t0 < timeout:
        if conn.poll(0.05):
            m = conn.recv()
            seen.append(m)
            if m[0] == kind:
                return m, seen
    raise AssertionError("no %r in %.0f s (got %s)" % (kind, timeout, [s[0] for s in seen]))


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    root = tmp_path_factory.mktemp("engine") / "projects"
    shutil.copytree(DEMO, str(root / PID), ignore=shutil.ignore_patterns("results", "dataset"))
    proc, conn = host.spawn(workers=1)
    conn.send(("load", str(root), [PID]))
    m, _ = recv_until(conn, "loaded")
    assert m[1] == 1
    yield proc, conn, str(root)
    conn.send(("stop",))
    proc.join(20)


def _spec(root):
    with open(os.path.join(root, PID, "project.json"), encoding="utf-8") as f:
        return json.load(f)


def _inspect(conn, seq, img, spec):
    ref = shm.put(img)
    conn.send(("inspect", seq, PID, tuple(ref), spec, None, None))
    m, _ = recv_until(conn, "done")
    shm.release(ref)
    assert m[1] == seq and m[2] == PID
    taken = []
    res = shm.unpack(m[3], taken)
    conn.send(("release", taken))
    return res


def test_the_engine_inspects_like_the_window_did(engine):
    from vision_station.core.engine import Project
    _proc, conn, root = engine
    p = Project(os.path.join(root, PID))
    for seq, path in ((1, GOOD), (2, BAD)):
        img = imio.imread(path)
        spec = _spec(root)
        got = _inspect(conn, seq, img, spec)
        want = p.inspect(img, source="quickbuild", keep_images=True, tools=p.build_tools(spec))
        assert got["verdict"] == want["verdict"], path
        assert [t["status"] for t in got["tools"]] == [t["status"] for t in want["tools"]]
        assert got.get("input_image") is not None and got["input_image"].shape == img.shape


def test_a_spec_snapshot_is_used_as_sent(engine):
    _proc, conn, root = engine
    spec = copy.deepcopy(_spec(root))
    spec["tools"][0]["params"]["min_score"] = 1.01          # the locator can never pass
    res = _inspect(conn, 3, imio.imread(GOOD), spec)
    assert res["verdict"] == "FAIL"


def test_reload_rereads_the_reference(engine):
    _proc, conn, root = engine
    bad = imio.imread(BAD)
    imio.imwrite(os.path.join(root, PID, "reference.png"), bad)
    conn.send(("reload", PID))
    recv_until(conn, "reloaded")
    res = _inspect(conn, 4, bad, _spec(root))
    # the bad board is its own reference now: the surface check passes
    surface = next(t for t in res["tools"] if t["tool_id"] == "surface")
    assert surface["status"] == "pass"
    shutil.copy(os.path.join(DEMO, "reference.png"), os.path.join(root, PID, "reference.png"))
    conn.send(("reload", PID))
    recv_until(conn, "reloaded")


def test_the_engine_holds_no_window_or_hardware_code(engine):
    _proc, conn, _root = engine
    conn.send(("modules",))
    m, _ = recv_until(conn, "modules")
    bad = [n for n in m[1] if n.startswith(("vision_station.ui", "vision_station.hardware",
                                            "PySide6.QtWidgets"))]
    assert bad == [], bad


def test_results_released_by_the_window_leave_no_blocks(engine):
    _proc, conn, root = engine
    _inspect(conn, 5, imio.imread(GOOD), _spec(root))
    conn.send(("held",))
    m, _ = recv_until(conn, "held")
    assert m[1] == [], "blocks still held: %s" % m[1]


def test_stop_ends_the_process(tmp_path):
    proc, conn = host.spawn(workers=1)
    conn.send(("stop",))
    proc.join(20)
    assert proc.exitcode == 0


def test_main_with_engine_selftest_starts_an_engine_without_window_code():
    """VisionStation.exe --engine-selftest: an engine process from the same
    program (multiprocessing's freeze support), holding no window code."""
    import subprocess
    r = subprocess.run([sys.executable, "-m", "vision_station", "--engine-selftest"],
                       cwd=HERE, capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "engine ok" in r.stdout, r.stdout
    assert "window modules in engine: none" in r.stdout, r.stdout


def test_both_launchers_call_freeze_support_first():
    for name in ("launcher.py", "launcher_result.py"):
        src = open(os.path.join(HERE, "packaging", name), encoding="utf-8").read()
        main_block = src[src.index('if __name__ == "__main__":'):]
        assert "freeze_support()" in main_block.splitlines()[1], name
