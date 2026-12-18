"""A board lying turned and tilted: Align's whole-board map, each check given
the map at its own place, and Part present's 'sits right' shift judged
against the parts around it.

    python -m pytest tests/test_board_fit.py -q
"""
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from vision_station.core import engine                     # noqa: E402
from vision_station.core.engine import Context             # noqa: E402
from vision_station.tools.align import Align               # noqa: E402
from vision_station.tools.base import ToolResult           # noqa: E402


def _board(seed=3, w=2400, h=1600):
    """A detailed picture: random parts on a plain board."""
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 255, (h // 4, w // 4), dtype=np.uint8)
    noise = cv2.resize(cv2.GaussianBlur(noise, (0, 0), 1.2), (w, h), interpolation=cv2.INTER_CUBIC)
    img = cv2.cvtColor((noise // 3 + 60).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for _ in range(900):
        x, y = int(rng.integers(0, w - 40)), int(rng.integers(0, h - 40))
        cw, ch = int(rng.integers(8, 40)), int(rng.integers(8, 40))
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        cv2.rectangle(img, (x, y), (x + cw, y + ch), c, -1)
    return img


def test_the_local_fixture_is_exact_at_its_point():
    H = np.array([[1.01, -0.02, 40.0], [0.018, 0.995, -25.0], [2e-6, -1.5e-6, 1.0]])
    for x, y in ((100, 200), (2000, 1400)):
        A = engine._local_fixture(H, x, y)
        p = H @ [x, y, 1.0]
        assert np.allclose(A @ [x, y, 1.0], [p[0] / p[2], p[1] / p[2], 1.0], atol=1e-9)
        # and turns as H does around it
        q = H @ [x + 3, y + 2, 1.0]
        assert np.allclose((A @ [x + 3, y + 2, 1.0])[:2], q[:2] / q[2], atol=1e-3)


def test_a_tilted_board_is_mapped_everywhere_not_only_at_the_fixture():
    ref = _board()
    h, w = ref.shape[:2]
    # turned 1 degree, moved, and its far side smaller: tilted to the camera
    H = np.array([[0.9998, -0.0175, 60.0], [0.0175, 0.9998, -35.0], [6e-6, 3e-6, 1.0]])
    img = cv2.warpPerspective(ref, H, (w, h), borderValue=(90, 90, 90))

    class Check:
        type_name = "presence"
        enabled = True

        def __init__(self, roi):
            self.roi = roi
    al = Align("fixture", {"method": "template", "roi": [300, 300, 220, 120],
                           "angle_range": [-5, 5]})
    ctx = Context(reference=ref)
    ctx.tools = {"fixture": al, "a": Check([200, 200, 40, 40]),
                 "b": Check([2100, 1350, 40, 40])}
    r = al.run(img, ctx)
    assert r.status == "pass", r.message
    board = r.values.get("board") or {}
    assert board.get("used"), board
    assert board["fit_px"] < 0.6
    far = (2120.0, 1370.0)
    want = H @ [far[0], far[1], 1.0]
    want = want[:2] / want[2]
    only_fixture = (np.asarray(ctx.fixture, np.float64) @ [far[0], far[1], 1.0])[:2]
    tctx = engine._tool_ctx(ctx.tools["b"], ctx)
    local = (np.asarray(tctx.fixture, np.float64) @ [far[0], far[1], 1.0])[:2]
    assert np.hypot(*(local - want)) < 1.0, "the far check still looks in the wrong place"
    assert np.hypot(*(local - want)) < np.hypot(*(only_fixture - want))
    assert tctx is not ctx and tctx.results is ctx.results, "results not shared"
    assert engine._tool_ctx(al, ctx) is ctx, "the fixture itself got a local map"


def _part(tid, at, move, status="pass", over=False):
    v = {"seat_at": list(at), "seat_move": list(move), "shift_limit_px": 3.0}
    msg = ""
    if over:
        v["shift_over"] = True
        status = "fail"
        msg = "found %.1f px from its place (allowed 3.0) - lifted, turned or not on its " \
              "pads?" % np.hypot(*move)
    return ToolResult(tid, "presence", status, 0.95, v, [], msg)


def test_parts_moved_together_sit_right_and_one_moved_alone_does_not():
    ctx = Context()
    ctx.tools = {}
    # a row of parts all found 6 px right: the board's map, not the parts
    parts = [_part("p%d" % i, (100 + 60 * i, 500), (6.0, 1.0), over=True) for i in range(6)]
    # one lifted: 5 px further than its neighbours
    parts.append(_part("lifted", (100 + 60 * 6, 500), (11.0, 1.0), over=True))
    # one near its taught place while its neighbours all moved: pushed back
    parts.append(_part("pushed", (100 + 60 * 7, 500), (0.0, 0.0)))
    engine._seated_by_neighbours(parts, ctx)
    by = {r.tool_id: r for r in parts}
    assert all(by["p%d" % i].status == "pass" for i in range(6)), \
        [by["p%d" % i].message for i in range(6)]
    assert by["lifted"].status == "fail"
    assert by["pushed"].status == "fail" and "parts around it" in by["pushed"].message


def test_a_part_failed_for_how_it_looks_stays_failed():
    ctx = Context()
    ctx.tools = {}
    parts = [_part("p%d" % i, (100 * i, 100), (5.0, 0.0), over=True) for i in range(5)]
    parts[2].message = "40 % of the part looks different from the reference (allowed 4 %)"
    engine._seated_by_neighbours(parts, ctx)
    assert parts[2].status == "fail" and parts[0].status == "pass"
