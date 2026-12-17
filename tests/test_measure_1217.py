"""12-17: exact lengths, pixels to millimetres.

A bar of known width is drawn at 1/32 pixel (supersampled), with noise; the
scale is set from it, then lengths are measured and made into checks."""
import math
import time

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QApplication

from test_board_cycle import qapp, qb  # noqa: F401

from vision_station.core import scale as S
from vision_station.core.engine import Context
from vision_station.core.schema import ESSENTIAL
from vision_station.tools import make_tool
from vision_station.ui import main_window as V


def pump(s=0.1):
    t0 = time.time()
    while time.time() - t0 < s:
        QApplication.processEvents()
        time.sleep(0.005)


def bar(L, angle=0.0, W=700, H=700, S_=32, seed=1, centre=(350, 350)):
    big = np.full((H * S_, W * S_), 200, np.uint8)
    c = (centre[0] * S_ + S_ / 2 - 0.5, centre[1] * S_ + S_ / 2 - 0.5)
    box = np.round(cv2.boxPoints((c, (L * S_, 60 * S_), angle))).astype(np.int32)
    cv2.fillPoly(big, [box], 40)
    img = cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
    img += np.random.default_rng(seed).normal(0, 3, img.shape)
    return cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def ends(L, angle, c=(350, 350), extra=25):
    a = math.radians(angle)
    e = L / 2 + extra
    return ((c[0] - e * math.cos(a), c[1] - e * math.sin(a)),
            (c[0] + e * math.cos(a), c[1] + e * math.sin(a)))


@pytest.mark.parametrize("angle", [0, 17.3, 45, 90, 133])
@pytest.mark.parametrize("L", [400.0, 401.25, 433.7])
def test_a_drawn_line_snaps_to_the_edges_within_a_tenth_of_a_pixel(L, angle):
    img = bar(L, angle)
    p0, p1 = ends(L, angle)
    r = S.measure_line(img, p0, p1)
    assert r["snapped"]
    assert abs(r["px"] - L) < 0.1, r["px"]
    # the check made from the same line measures the same
    t = make_tool({"id": "m", "type": "measure_length",
                   "params": dict(S.check_region(r["a"], r["b"]), min_contrast=4.0)})
    res = t.run(img, Context(reference=img, mm_per_px=0.02))
    assert res.status == "pass"
    assert abs(res.values["length_px"] - L) < 0.2, res.values
    assert abs(res.values["length_mm"] - L * 0.02) < 0.004


def test_without_snapping_or_edges_the_line_is_as_drawn():
    img = np.full((300, 300, 3), 128, np.uint8)
    r = S.measure_line(img, (10, 10), (110, 10))
    assert not r["snapped"] and abs(r["px"] - 100) < 1e-9
    r = S.measure_line(bar(200, 0, 300, 300, 8, centre=(150, 150)), (20, 150), (280, 150),
                       snap=False)
    assert not r["snapped"] and abs(r["px"] - 260) < 1e-9


def test_the_scale_follows_the_cameras_picture_size():
    spec = {"mm_per_px": 0.02, "scale": {"image_size": [2000, 1500]}}
    assert S.for_frame(spec, None, np.zeros((1500, 2000), np.uint8)) == 0.02
    assert abs(S.for_frame(spec, None, np.zeros((750, 1000), np.uint8)) - 0.04) < 1e-12
    cal = {"mm_per_px": 0.01, "image_size": [4000, 3000]}
    assert abs(S.for_frame({}, cal, np.zeros((1500, 2000), np.uint8)) - 0.02) < 1e-12
    assert S.for_frame({"mm_per_px": 0.05}, cal, np.zeros((10, 10), np.uint8)) == 0.05
    assert S.for_frame({}, None, np.zeros((10, 10), np.uint8)) == 0.0


def test_a_length_check_without_a_nominal_measures_and_passes():
    img = bar(300, 0, 500, 400, 8, centre=(250, 200))
    t = make_tool({"id": "m", "type": "measure_length",
                   "params": {"roi": [60, 180, 380, 40], "nominal_mm": 0.0,
                              "tolerance_mm": 0.05}})
    res = t.run(img, Context(reference=img, mm_per_px=0.1))
    assert res.status == "pass" and abs(res.values["length_mm"] - 30.0) < 0.03
    assert res.values["nominal_mm"] is None


def test_the_check_settings_show_the_exact_values():
    for k in ("nominal_mm", "tolerance_mm", "mm_per_px"):
        assert k in ESSENTIAL["measure_length"]


# ------------------------------------------------------------------ the panel
@pytest.fixture
def job(qb, tmp_path):
    img = bar(433.7, 17.3)
    ref = str(tmp_path / "bar.png")
    cv2.imwrite(ref, img)
    qb.new_application("Gauge", ref)
    pid = qb.station.jobs[0]["pid"]
    ed = qb.open_job_editor(pid)
    pump(0.2)
    return qb, pid, ed, img


def _add_by_line(ed, p0, p1):
    ed.begin_add("measure_length")
    assert ed.display.canvas.mode == "draw_line" and ed._armed == "measure_length"
    return ed._canvas_drawn("line", {"points": [list(p0), list(p1)]})


def test_measure_length_is_a_check_drawn_as_a_line_and_set_in_its_settings(job):
    qb, pid, ed, img = job
    p = qb.station.projects[pid]
    p0, p1 = ends(433.7, 17.3)
    tid = _add_by_line(ed, p0, p1)
    assert tid and ed._armed is None and ed.display.canvas.mode != "draw_line"
    t = next(t for t in p.spec["tools"] if t["id"] == tid)
    prm = t["params"]
    assert prm["pick"] == "ends" and abs(prm["angle"] - 17.3) < 0.2
    assert not prm.get("nominal_mm"), "no scale yet: measured, not judged"
    # the selected check's Settings: Known length -> the job's scale
    assert ed.props.tool is t
    prm["known_mm"] = 8.674
    ed._props_changed()
    assert abs(p.spec["mm_per_px"] - 0.02) < 0.02 * 0.0003
    assert p.spec["scale"]["tool"] == tid and p.spec["scale"]["image_size"] == [700, 700]
    assert prm["nominal_mm"] == 8.674 and pid in qb.dirty
    # a second length check reads in mm at once, nominal taught
    q0, q1 = ends(433.7, 17.3, extra=30)
    tid2 = _add_by_line(ed, q0, q1)
    t2 = next(t for t in p.spec["tools"] if t["id"] == tid2)
    assert abs(t2["params"]["nominal_mm"] - 8.674) < 0.004
    ctx = Context(reference=img, mm_per_px=S.for_frame(p.spec, None, img))
    res = make_tool(t2).run(img, ctx)
    assert res.status == "pass" and abs(res.values["length_mm"] - 8.674) < 0.004
    # a nominal typed exactly stays when the scale changes; a taught one follows
    t2["params"]["nominal_mm"] = 8.7
    ed._props_changed()
    prm["known_mm"] = 17.348                   # twice the length: twice the scale
    ed.select_tool(tid)
    ed._props_changed()
    assert abs(p.spec["mm_per_px"] - 0.04) < 0.04 * 0.0003
    assert t2["params"]["nominal_mm"] == 8.7
    # 0 takes the scale away
    prm["known_mm"] = 0.0
    ed._props_changed()
    assert "mm_per_px" not in p.spec and "scale" not in p.spec
    qb.undo()
    pump(0.1)
    assert qb.station.projects[pid].spec.get("mm_per_px")


def test_the_check_settings_offer_known_length_and_exact_values(job):
    qb, pid, ed, img = job
    tid = _add_by_line(ed, *ends(433.7, 17.3))
    assert ed.props.tool["id"] == tid
    from PySide6.QtWidgets import QDoubleSpinBox
    pump(0.1)
    spins = [w for w in ed.props.findChildren(QDoubleSpinBox) if w.isVisibleTo(ed.props)]
    assert len(spins) >= 4                      # nominal, tolerance, known length, scale
    assert any(w.decimals() >= 6 for w in spins), "the scale cannot be typed exactly"


def test_a_line_drawn_with_the_mouse_adds_the_check(job):
    from PySide6.QtTest import QTest
    qb, pid, ed, img = job
    c = ed.display.canvas
    ed.begin_add("measure_length")
    p0, p1 = ends(433.7, 17.3)
    a, b = c.mapFromScene(*p0), c.mapFromScene(*p1)
    vp = c.viewport()
    QTest.mousePress(vp, Qt.LeftButton, Qt.NoModifier, a)
    for i in range(1, 6):
        QTest.mouseMove(vp, a + (b - a) * i / 5)
    assert c._line_label is not None and "px" in c._line_label.text()
    QTest.mouseRelease(vp, Qt.LeftButton, Qt.NoModifier, b)
    pump(0.05)
    tools = qb.station.projects[pid].spec["tools"]
    assert any(t["type"] == "measure_length" and t["params"].get("pick") == "ends"
               for t in tools)


def test_escape_while_drawing_the_line_adds_nothing(job):
    qb, pid, ed, img = job
    n = len(qb.station.projects[pid].spec.get("tools", []))
    ed.begin_add("measure_length")
    ed.cancel_add()
    assert ed._armed is None and ed.display.canvas.mode != "draw_line"
    assert len(qb.station.projects[pid].spec.get("tools", [])) == n


def test_an_axis_aligned_drawn_box_measures_its_long_side(job):
    qb, pid, ed, img = job
    ed._keep_pending_area("rect", {"roi": [300, 100, 40, 500]})
    tid = ed.add_tool("measure_length")
    t = next(t for t in qb.station.projects[pid].spec["tools"] if t["id"] == tid)
    assert t["params"]["axis"] == "y"
