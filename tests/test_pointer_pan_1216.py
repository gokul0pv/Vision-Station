"""One pointer that is also the hand (16 December).

The Pan button is gone from the display rail. Holding the left button on the
picture drags it, with the hand cursor showing while the button is held, in
every display (camera, teach picture, job editor). Regions, Find parts marks
and the drawing tools take the left button exactly as before; Shift-drag on
empty canvas is the marquee."""

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QPointF, QRectF, Qt          # noqa: E402
from PySide6.QtTest import QTest                         # noqa: E402
from PySide6.QtWidgets import QApplication, QGraphicsRectItem   # noqa: E402


@pytest.fixture
def c():
    from vision_station.ui.canvas import ImageCanvas
    QApplication.instance() or QApplication([])
    cv = ImageCanvas()
    cv.resize(800, 600)
    cv.set_image(np.full((400, 600, 3), 80, np.uint8), keep_view=False)
    cv.sync_regions([
        {"id": "a", "params": {"roi": [100, 100, 120, 80], "enabled": True}},
        {"id": "b", "params": {"roi": [320, 220, 100, 60], "enabled": True}},
    ])
    cv.resetTransform()
    cv.centerOn(300, 200)
    yield cv
    cv.deleteLater()


def _vp(cv, x, y):
    return cv.mapFromScene(QPointF(x, y))


def _press(cv, x, y, mod=Qt.NoModifier):
    QTest.mousePress(cv.viewport(), Qt.LeftButton, mod, _vp(cv, x, y))


def _drag(cv, x0, y0, x1, y1, mod=Qt.NoModifier, steps=4):
    start = _vp(cv, x0, y0)
    QTest.mousePress(cv.viewport(), Qt.LeftButton, mod, start)
    # viewport steps, not scene ones: the scene slides under the pointer
    for i in range(1, steps + 1):
        QTest.mouseMove(cv.viewport(), _step(start, x1 - x0, y1 - y0, i / steps))
    end = _step(start, x1 - x0, y1 - y0, 1.0)
    QTest.mouseRelease(cv.viewport(), Qt.LeftButton, mod, end)


def _step(start, dx, dy, t):
    from PySide6.QtCore import QPoint
    return QPoint(int(round(start.x() + dx * t)), int(round(start.y() + dy * t)))


def _centre(cv):
    return cv.mapToScene(cv.viewport().rect().center())


def test_holding_the_pointer_on_the_picture_drags_it(c):
    before = _centre(c)
    rois = {k: c.regions[k].roi() for k in "ab"}
    _drag(c, 500, 60, 560, 100)
    after = _centre(c)
    assert abs((before.x() - after.x()) - 60) <= 2, (before, after)
    assert abs((before.y() - after.y()) - 40) <= 2, (before, after)
    assert {k: c.regions[k].roi() for k in "ab"} == rois, "a pan moved a region"
    assert c.mode == "select"


def test_the_hand_shows_only_while_the_button_is_held(c):
    assert c.viewport().cursor().shape() == Qt.ArrowCursor
    _press(c, 500, 60)
    assert c.viewport().cursor().shape() == Qt.ClosedHandCursor
    QTest.mouseRelease(c.viewport(), Qt.LeftButton, Qt.NoModifier, _vp(c, 500, 60))
    assert c.viewport().cursor().shape() == Qt.ArrowCursor


def test_a_region_still_moves_with_the_pointer(c):
    before = c.regions["a"].roi()
    centre = _centre(c)
    _drag(c, 150, 140, 210, 190)
    after = c.regions["a"].roi()
    assert abs((after[0] - before[0]) - 60) <= 3 and abs((after[1] - before[1]) - 50) <= 3
    assert abs(_centre(c).x() - centre.x()) < 1, "dragging a region panned the picture"


def test_panning_keeps_the_selection_and_a_click_clears_it(c):
    c.select_ids(["a"])
    _drag(c, 500, 60, 540, 90)
    assert c.selected_ids() == ["a"], "panning dropped the selection"
    p = _vp(c, 500, 330)
    QTest.mousePress(c.viewport(), Qt.LeftButton, Qt.NoModifier, p)
    QTest.mouseRelease(c.viewport(), Qt.LeftButton, Qt.NoModifier, p)
    assert c.selected_ids() == [], "a click on the picture kept the selection"


def test_shift_drag_on_empty_canvas_is_the_marquee(c):
    centre = _centre(c)
    QTest.mousePress(c.viewport(), Qt.LeftButton, Qt.ShiftModifier, _vp(c, 60, 60))
    for i in range(1, 5):
        QTest.mouseMove(c.viewport(), _vp(c, 60 + 400 * i / 4, 60 + 260 * i / 4))
    QTest.mouseRelease(c.viewport(), Qt.LeftButton, Qt.ShiftModifier, _vp(c, 460, 320))
    assert set(c.selected_ids()) == {"a", "b"}
    assert abs(_centre(c).x() - centre.x()) < 1


def test_drawing_tools_still_draw(c):
    got = []
    c.shapeDrawn.connect(lambda kind, p: got.append((kind, p)))
    c.set_mode("draw_rect")
    centre = _centre(c)
    _drag(c, 450, 40, 520, 90)
    assert got and got[0][0] == "rect", "the rectangle tool panned instead of drawing"
    assert abs(_centre(c).x() - centre.x()) < 1
    c.set_mode("select")


def test_an_item_with_its_own_click_gets_the_press(c):
    """Find parts marks take clicks themselves; holding on one must not pan."""
    hits = []

    class Mark(QGraphicsRectItem):
        def mousePressEvent(self, e):
            hits.append(1)
            e.accept()

    m = Mark(QRectF(450, 30, 60, 40))
    m.setZValue(50)
    c.sc.addItem(m)
    centre = _centre(c)
    _drag(c, 470, 50, 520, 90)
    assert hits, "the mark never got its click"
    assert abs(_centre(c).x() - centre.x()) < 1, "holding on a mark panned"
    assert c.viewport().cursor().shape() != Qt.ClosedHandCursor


def test_h_now_picks_the_one_pointer(c):
    c.set_mode("draw_rect")
    QTest.keyClick(c, Qt.Key_H)
    assert c.mode == "select"


@pytest.mark.parametrize("records", [True, False])
def test_displays_have_no_pan_button_and_still_pan(records):
    """Image displays and the camera's live display (records=False)."""
    from vision_station.ui.display import VisionDisplay
    QApplication.instance() or QApplication([])
    d = VisionDisplay(records=records)
    d.resize(900, 650)
    d.show()
    QApplication.processEvents()
    names = [a.text() for a in d._bar.actions()]
    assert "Pan" not in names and not hasattr(d, "aPan"), names
    cv = d.canvas
    cv.set_image(np.full((400, 600, 3), 80, np.uint8), keep_view=False)
    cv.resetTransform()
    cv.centerOn(300, 200)
    QApplication.processEvents()
    before = _centre(cv)
    _drag(cv, 300, 200, 350, 240)
    after = _centre(cv)
    assert abs((before.x() - after.x()) - 50) <= 2, (before, after)
    # the space key and middle button still pan; H keeps the pointer checked
    QTest.keyClick(cv, Qt.Key_H)
    assert cv.mode == "select" and d.aPointer.isChecked()
    d.close()
    d.deleteLater()


def test_middle_button_still_pans_over_a_region(c):
    centre = _centre(c)
    p = _vp(c, 150, 140)
    QTest.mousePress(c.viewport(), Qt.MiddleButton, Qt.NoModifier, p)
    QTest.mouseMove(c.viewport(), _step(p, 30, 20, 1.0))
    QTest.mouseRelease(c.viewport(), Qt.MiddleButton, Qt.NoModifier, _step(p, 30, 20, 1.0))
    assert abs((centre.x() - _centre(c).x()) - 30) <= 2
    assert c.viewport().cursor().shape() == Qt.ArrowCursor
