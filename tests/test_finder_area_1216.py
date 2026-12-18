"""12-16: Find parts' Draw area. Pressed, then the finder closed (or drawn
and closed), the canvas stayed in rectangle mode: the next drag made a
dashed area that was no check -- it stayed on the picture after the window
closed, and Delete could not remove it."""
from test_board_cycle import qapp, qb  # noqa: F401


def _mode(editor):
    return editor.display.canvas.mode


def test_closing_the_finder_after_draw_area_puts_the_pointer_back(qb):
    editor = qb.open_job_editor(qb.station.jobs[0]["pid"])
    panel = editor.find_parts()
    panel.drawArea.click()
    assert _mode(editor) == "draw_rect"
    panel.reject()
    assert _mode(editor) == "select", "still drawing after the finder closed"
    assert getattr(editor, "_draw_hook", None) is None
    editor.close()


def test_the_area_drawn_for_the_finder_goes_with_it(qb):
    editor = qb.open_job_editor(qb.station.jobs[0]["pid"])
    panel = editor.find_parts()
    panel.drawArea.click()
    editor._canvas_drawn("rect", {"roi": [10, 10, 80, 60]})
    assert panel.area == [10, 10, 80, 60] and panel._area_item is not None
    assert getattr(editor, "_pending_area", None) is None
    box = panel._area_item
    panel.reject()
    assert box.scene() is None, "the finder's area stayed on the picture"
    assert getattr(editor, "_pending_area", None) is None
    editor.close()


def test_a_drawn_area_waiting_for_its_check_can_be_removed(qb):
    editor = qb.open_job_editor(qb.station.jobs[0]["pid"])
    editor._keep_pending_area("rect", {"roi": [10, 10, 80, 60]})
    item = editor._pending_area[2]
    assert item.scene() is not None
    assert editor.remove_pending_area()
    assert item.scene() is None and editor._pending_area is None
    editor.close()


def test_delete_removes_a_waiting_area_when_no_check_is_selected(qb):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    editor = qb.open_job_editor(qb.station.jobs[0]["pid"])
    n = len(editor._tools())
    editor.tree.setCurrentItem(None)
    editor.display.canvas.clear_selection() if hasattr(editor.display.canvas,
                                                       "clear_selection") else None
    editor._keep_pending_area("rect", {"roi": [10, 10, 80, 60]})
    item = editor._pending_area[2]
    QTest.keyClick(editor.display.canvas, Qt.Key_Delete)
    assert item.scene() is None, "Delete left the waiting area"
    assert len(editor._tools()) == n, "Delete removed a check"
    editor.close()


def test_the_drawn_menu_offers_to_remove_the_area(qb):
    editor = qb.open_job_editor(qb.station.jobs[0]["pid"])
    editor._keep_pending_area("rect", {"roi": [10, 10, 80, 60]})
    m = editor._offer_checks()
    act = next((a for a in m.actions() if "Remove" in a.text()), None)
    assert act is not None
    m.close()
    act.trigger()
    assert editor._pending_area is None
    editor.close()


# ---------------------------------------------------------------- 12-16 completion
def test_more_like_these_follows_the_sensitivity(monkeypatch):
    """The parts found by their look were worked out once, at the first
    sensitivity, and kept: raising it found more parts with the network,
    but none of their copies."""
    import numpy as np
    from vision_station.core import part_finder as pf, part_library
    calls = []

    def net(image, rect, angle, sens, any_angle, progress, raw):
        n = 1 if sens < 0.7 else 3
        parts = [{"box": [10 + 40 * i, 10, 30, 30], "score": 0.5, "type": 0} for i in range(n)]
        return {"parts": parts, "types": 1, "ms": 1.0, "device": "CPU",
                "candidates": raw if raw is not None else {0.0: ("raw",)}}

    def extras(image, parts, rect, angle, cancelled=None, any_angle=False):
        calls.append(len(parts))
        return []
    monkeypatch.setattr(pf, "_find_parts_net", net)
    monkeypatch.setattr(part_library, "extras", extras)
    img = np.zeros((100, 200, 3), np.uint8)
    r = pf.find_parts_turned(img, None, 0.0, 0.5)
    r = pf.find_parts_turned(img, None, 0.0, 0.6, raw=r["candidates"])
    assert calls == [1], "searched again for the same parts"
    r = pf.find_parts_turned(img, None, 0.0, 0.9, raw=r["candidates"])
    assert calls == [1, 3], "the new parts' copies were never looked for"
    pf.find_parts_turned(img, None, 0.0, 0.5, raw=r["candidates"])
    assert calls == [1, 3], "back to a sensitivity already searched: searched again"


def test_a_big_part_seen_once_is_completed():
    """Three identical big parts; the network saw one: the other two come by
    their look (a kind seen once was never completed)."""
    import numpy as np
    import cv2
    from vision_station.core import part_library
    board = np.full((400, 300, 3), (60, 110, 40), np.uint8)
    part = np.full((70, 80, 3), 120, np.uint8)            # a grey body, printed
    cv2.putText(part, "R15", (8, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 30, 30), 3)
    part[:, :6] = part[:, -6:] = 200                       # its two leads
    for y in (20, 150, 280):
        board[y:y + 70, 100:180] = part
    seen = [{"box": [100, 150, 80, 70], "score": 0.25, "type": 0}]
    got = part_library.extras(board, seen, [0, 0, 300, 400], use_library=False)
    tops = sorted(f["box"][1] for f in got)
    assert len(got) == 2 and abs(tops[0] - 20) <= 3 and abs(tops[1] - 280) <= 3, got


def test_a_small_part_seen_once_is_not_completed():
    """A small find seen once may be the network's mistake (holes, springs):
    still not completed."""
    import numpy as np
    from vision_station.core import part_library
    rng = np.random.default_rng(4)
    board = np.full((200, 200, 3), (60, 110, 40), np.uint8)
    part = (rng.random((24, 24, 3)) * 200).astype(np.uint8)
    for x in (20, 80, 140):
        board[50:74, x:x + 24] = part
    seen = [{"box": [80, 50, 24, 24], "score": 0.25, "type": 0}]
    assert part_library.extras(board, seen, [0, 0, 200, 200], use_library=False) == []


def test_raising_the_sensitivity_in_the_finder_completes_the_new_parts(qb, monkeypatch):
    import time
    from PySide6.QtWidgets import QApplication
    from vision_station.core import part_finder as pf, part_library
    calls = []

    def net(image, rect, angle, sens, any_angle, progress, raw):
        n = 1 if sens < 0.7 else 3
        parts = [{"box": [10 + 40 * i, 10, 30, 30], "score": 0.5, "type": 0} for i in range(n)]
        return {"parts": parts, "types": 1, "ms": 1.0, "device": "CPU",
                "candidates": raw if raw is not None else {0.0: ("raw",)}}

    def extras(image, parts, rect, angle, cancelled=None, any_angle=False):
        calls.append(len(parts))
        return [{"box": [10, 200, 30, 30], "score": 0.9, "type": 0, "how": "like"}] \
            if len(parts) == 3 else []
    monkeypatch.setattr(pf, "_find_parts_net", net)
    monkeypatch.setattr(pf, "available", lambda: True)
    monkeypatch.setattr(part_library, "extras", extras)
    monkeypatch.setattr(part_library, "merge", lambda r, found: dict(
        r, parts=r["parts"] + [dict(f) for f in found]))
    editor = qb.open_job_editor(qb.station.jobs[0]["pid"])
    panel = editor.find_parts()
    panel.thresholds = {}
    panel.find(wait=True)
    assert len(panel.parts) == 1 and calls == [1]
    panel.thresholds = {0: 0.5}                     # the person's own setting
    panel.sens.setValue(90)
    panel._apply_filter()
    t0 = time.time()
    while panel._job is not None and time.time() - t0 < 10:
        QApplication.processEvents()
        time.sleep(0.01)
    assert calls == [1, 3], calls
    assert len(panel.parts) == 4, "the copies of the new parts were not added"
    assert panel.thresholds == {0: 0.5}, "a sensitivity change threw away the thresholds"
    panel.sens.setValue(50)
    panel._apply_filter()
    assert panel._job is None and len(panel.parts) == 1 and calls == [1, 3]
    panel.reject()
    editor.close()
