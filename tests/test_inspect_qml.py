"""The Qt Quick Inspect view (ui/inspect/qml): it loads without errors at
every size the line uses, in both themes, and its parts keep the design's
sizes. Screenshots land in build/inspect-shots/ to compare with the
mockups."""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qml_harness import close, find, pump, show                     # noqa: E402
from test_board_cycle import CODE, GOOD, _settle, _three_jobs, qapp, qb  # noqa: E402,F401

SIZES = [(980, 620), (1366, 768), (1440, 860), (1920, 1080)]


def _model(qb):
    from vision_station.ui.inspect.models import bind
    return bind(qb)


def test_shell_loads_at_every_size(qb, tmp_path):
    _three_jobs(qb, tmp_path)
    m = _model(qb)
    for dark in (True, False):
        for w, h in SIZES:
            view, _img = show(qb, m, (w, h), dark=dark,
                              shot="shell_%dx%d_%s" % (w, h, "dark" if dark else "light"))
            try:
                assert view.errors() == [], [e.toString() for e in view.errors()]
                compact = w < 1600
                assert m.compact == compact, (w, m.compact)
                assert find(view, "boardTrack").height() == (58 if compact else 68)
                assert find(view, "shiftStrip").height() == (34 if compact else 40)
                assert find(view, "deviceLabels").isVisible() == (w >= 1500), w
            finally:
                close(view)


# ---------------------------------------------------------------- helpers
def _items(view, name):
    """Items by objectName in the visual tree (ListView and Repeater
    delegates are not QObject children of the view, so findChildren misses
    them)."""
    out, todo = [], [view.rootObject()]
    while todo:
        it = todo.pop()
        if it.objectName() == name:
            out.append(it)
        todo.extend(it.childItems())
    return out


def _force(m, **v):
    """The model as a given state shows it (the copy itself is tested in
    test_inspect_models.py)."""
    m.refresh = lambda *a: None             # the window's own refreshes would undo it
    m._v.update(v)
    m.changed.emit()
    pump(0.05)


def _rows(n, active):
    return [{"name": "Side %d" % (i + 1),
             "state": "pass" if i < active else ("turn" if i == active else "wait"),
             "sub": "", "timeText": "", "progress": 0.0} for i in range(n)]


def _scene_x(item):
    return item.mapToScene(item.position() * 0).x()


def _reject(qb, tmp_path):
    """A board whose second side fails (a black picture: the part is not found)."""
    import cv2
    import numpy as np
    pids, _pics = _three_jobs(qb, tmp_path)
    blank = str(tmp_path / "blank.png")
    cv2.imwrite(blank, np.zeros((480, 640, 3), np.uint8))
    qb.station.sources[pids[1]].use_files([blank])
    m = _model(qb)
    assert qb.barcode_scanned(CODE)
    _settle(qb)
    for _ in range(2):
        qb.capture_next()
        _settle(qb)
    assert m.state == "reject"
    return m


# ---------------------------------------------------------------- Task 16: board track
def test_two_sides_share_the_width(qb, tmp_path):
    from test_board_cycle import _two_sides_no_barcode
    _two_sides_no_barcode(qb, tmp_path)
    m = _model(qb)
    view, _ = show(qb, m, (1366, 768), shot="track_two")
    try:
        segs = _items(view, "sideSegment")
        lst = find(view, "sideList")
        assert len(segs) == 2
        assert abs(segs[0].width() - segs[1].width()) < 0.5
        assert segs[0].width() * 2 + 8 == pytest.approx(lst.width(), abs=1)
    finally:
        close(view)


def test_all_job_photos_stay_in_order_through_capture_and_undo(qb, tmp_path):
    from urllib.parse import unquote
    pids, _pics = _three_jobs(qb, tmp_path)
    m = _model(qb)
    view, _ = show(qb, m, (1366, 768))
    try:
        def check(taken):
            pump(.15)
            tiles = _items(view, "stage") + _items(view, "otherStage")
            assert len(tiles) == 3
            images = _items(view, "stageImage") + _items(view, "other_stageImage")
            assert len(images) == 3 and all(i.property("progress") == 1 for i in images)
            for t in tiles:
                i = t.property("sideIndex")
                assert t.isVisible() and t.width() > 0 and t.height() > 0
                assert unquote(t.property("photoUrl")).startswith("image://station/" + pids[i] + "/")
                assert t.property("photoUrl").endswith("/stage" if i < taken else "/reference")
        check(0)
        assert qb.barcode_scanned(CODE)
        _settle(qb)
        check(1)
        assert qb.undo_last_job()
        check(0)
        for n in (1, 2, 3):
            qb.capture_next()
            _settle(qb)
            check(n)
        assert qb.barcode_scanned(CODE)
        _settle(qb)
        check(1)
    finally:
        close(view)


def test_twelve_sides_fit_at_1366(qb, tmp_path):
    _three_jobs(qb, tmp_path)
    m = _model(qb)
    view, _ = show(qb, m, (1366, 768))
    try:
        m.sides.set_rows(_rows(12, 0))
        _force(m, sideCount=12, activeIndex=0)
        pump(0.2)
        segs = _items(view, "sideSegment")
        lst = find(view, "sideList")
        left = lst.mapToScene(lst.position() * 0).x()
        assert len(segs) == 12
        for s in segs:
            x = s.mapToScene(s.position() * 0).x()
            assert s.width() >= 64
            assert x >= left - 0.5 and x + s.width() <= left + lst.width() + 0.5, "clipped"
        view.grabWindow().save(os.path.join(os.path.dirname(__file__), "..", "build",
                                            "inspect-shots", "track_twelve.png"))
    finally:
        close(view)


def test_more_than_twelve_scrolls_to_current(qb, tmp_path):
    _three_jobs(qb, tmp_path)
    m = _model(qb)
    view, _ = show(qb, m, (1366, 768))
    try:
        m.sides.set_rows(_rows(16, 14))
        _force(m, sideCount=16, activeIndex=14)
        pump(0.3)
        lst = find(view, "sideList")
        left = lst.mapToScene(lst.position() * 0).x()
        cur = next(s for s in _items(view, "sideSegment") if s.property("number") == 15)
        x = cur.mapToScene(cur.position() * 0).x()
        assert x >= left - 0.5 and x + cur.width() <= left + lst.width() + 0.5
        assert lst.property("contentX") > 0
    finally:
        close(view)


# ---------------------------------------------------------------- Task 17: stage
def test_reject_marks_every_failure_on_the_picture(qb, tmp_path):
    m = _reject(qb, tmp_path)
    view, _ = show(qb, m, (1920, 1080), shot="stage_reject", settle=0.8)
    try:
        boxes = [b for b in _items(view, "faultBox") if b.isVisible()]
        rows = [m.failures.rows()[i] for i in range(m.failures.rowCount())]
        assert len(boxes) == len(rows) > 0
        pic = find(view, "stageImage")
        k = pic.property("paintedWidth") / m.imageW
        offx = (pic.width() - pic.property("paintedWidth")) / 2
        offy = (pic.height() - pic.property("paintedHeight")) / 2
        for b, r in zip(sorted(boxes, key=lambda b: (b.x(), b.y())),
                        sorted(rows, key=lambda r: (r["box"].x(), r["box"].y()))):
            assert abs(b.x() - (offx + r["box"].x() * k)) <= 2
            assert abs(b.y() - (offy + r["box"].y() * k)) <= 2
    finally:
        close(view)


def test_turn_state_shows_the_teach_picture_and_outline(qb, tmp_path):
    """Ruling (Task 14): the turn state shows the teach picture, not live video."""
    _three_jobs(qb, tmp_path)
    m = _model(qb)
    assert qb.barcode_scanned(CODE)
    _settle(qb)
    assert m.state == "turn"
    view, _ = show(qb, m, (1366, 768), shot="stage_turn", settle=0.8)
    try:
        pic = find(view, "stageImage")
        assert "/reference" in pic.property("source").toString()
        assert pic.property("progress") == 1.0      # loaded
        assert find(view, "outline").isVisible()
        assert not _items(view, "faultBox") or not any(b.isVisible() for b in _items(view, "faultBox"))
    finally:
        close(view)


def test_jump_to_fault_zooms_to_its_box(qb, tmp_path):
    m = _reject(qb, tmp_path)
    view, _ = show(qb, m, (1920, 1080), settle=0.8)
    try:
        m.jumpToFault(0)
        pump(0.45)
        zoomer, stage_view = find(view, "zoomer"), find(view, "stageView")
        assert zoomer.scale() > 1.0
        box = next(b for b in _items(view, "faultBox") if b.isVisible())
        c = box.mapToItem(stage_view, box.width() / 2, box.height() / 2)
        assert abs(c.x() - stage_view.width() / 2) <= 8
        assert abs(c.y() - stage_view.height() / 2) <= 8
        tag = next(t for t in box.childItems() if t.objectName() == "faultTag")
        assert tag.isVisible(), "the fault jumped to is named on the picture"
    finally:
        close(view)


# ---------------------------------------------------------------- Task 18: decision column
STATES = [
    dict(state="ready", title="Scan the board", subtitle="Hold the label under the reader. Top is "
         "taken first.", nextText="The board starts as soon as a valid code is read.",
         buttonText="Scan now", buttonKey="F6", buttonEnabled=True),
    dict(state="inspecting", title="Top", subtitle="3 checks · inspecting",
         nextText="Keep the board in place.", buttonText="Inspecting…", buttonKey="",
         buttonEnabled=False),
    dict(state="turn", title="Turn the board", subtitle="Bottom side up, then Capture.",
         nextText="Place Bottom on the fixture.", buttonText="Capture Bottom", buttonKey="F5",
         buttonEnabled=True),
    dict(state="accept", title="ACCEPT", subtitle="Every side passed · 9 checks",
         nextText="Take the board away and scan the next one.", buttonText="Scan next board",
         buttonKey="F6", buttonEnabled=True),
    dict(state="reject", title="REJECT", subtitle="Bottom failed 1 of 3 checks",
         nextText="Put the board on the reject rack, then scan the next one.",
         buttonText="Scan next board", buttonKey="F6", buttonEnabled=True),
    dict(state="error", title="No picture", subtitle="the camera gave no picture",
         nextText="Place Top on the fixture.", buttonText="Capture Top", buttonKey="F5",
         buttonEnabled=True),
]


def test_each_state_shows_its_copy_and_button(qb, tmp_path):
    _three_jobs(qb, tmp_path)
    m = _model(qb)
    view, _ = show(qb, m, (1920, 1080))
    try:
        for s in STATES:
            _force(m, **s)
            assert find(view, "verdictWord").property("text") == s["title"]
            assert find(view, "verdictSub").property("text") == s["subtitle"]
            assert find(view, "nextText").property("text") == s["nextText"]
            b = find(view, "primaryButton")
            assert b.property("text") == s["buttonText"]
            assert b.property("key") == s["buttonKey"]
            assert b.isEnabled() == s["buttonEnabled"], s["state"]
            view.grabWindow().save(os.path.join(os.path.dirname(__file__), "..", "build",
                                                "inspect-shots", "state_%s.png" % s["state"]))
    finally:
        close(view)


def test_column_width_500_or_380(qb, tmp_path):
    _three_jobs(qb, tmp_path)
    m = _model(qb)
    for (w, h), want in (((1920, 1080), 500), ((1600, 900), 500), ((1366, 768), 380),
                         ((980, 620), 380)):
        view, _ = show(qb, m, (w, h))
        try:
            assert find(view, "decisionColumn").width() == want, w
        finally:
            close(view)


def test_failed_check_shows_value_limit_and_margin(qb, tmp_path):
    m = _reject(qb, tmp_path)
    view, _ = show(qb, m, (1920, 1080), settle=0.6)
    try:
        cards = _items(view, "failedCheck")
        rows = [m.failures.rows()[i] for i in range(m.failures.rowCount())]
        assert len(cards) == len(rows) > 0
        for c, r in zip(cards, rows):
            assert c.property("checkName") == r["name"]
            assert c.property("value") == r["value"]
            assert c.property("limit") == r["limit"]
            assert c.property("margin") == pytest.approx(r["margin"])
    finally:
        close(view)


# ---------------------------------------------------------------- Task 19: motion
def test_no_frames_at_rest(qb, tmp_path):
    from test_board_cycle import _two_sides_no_barcode
    _two_sides_no_barcode(qb, tmp_path)
    m = _model(qb)
    view, _ = show(qb, m, (1920, 1080))
    try:
        for _ in range(2):                           # a real board, accepted
            qb.run_once()
            _settle(qb)
        assert m.state == "accept"
        pump(0.6)                                    # the verdict settles in 180 ms
        frames = []
        view.frameSwapped.connect(lambda: frames.append(1))
        pump(1.5)
        assert frames == [], "%d frames drawn at rest" % len(frames)
    finally:
        close(view)


def test_sweep_runs_only_while_inspecting(qb, tmp_path):
    _three_jobs(qb, tmp_path)
    m = _model(qb)
    view, _ = show(qb, m, (1366, 768))
    try:
        sweep = find(view, "sweep")
        for s in STATES:
            _force(m, **s)
            busy = s["state"] == "inspecting"
            assert sweep.isVisible() == busy and sweep.property("animating") == busy, s["state"]
    finally:
        close(view)


def test_no_frames_at_rest_after_a_reject(qb, tmp_path):
    """The failed-checks list stays still too (a ListView whose delegates
    take the view's width, as the board track's once did)."""
    m = _reject(qb, tmp_path)
    view, _ = show(qb, m, (1366, 768), settle=1.0)
    try:
        frames = []
        view.frameSwapped.connect(lambda: frames.append(1))
        pump(1.5)
        assert frames == [], "%d frames drawn at rest" % len(frames)
    finally:
        close(view)


def test_labels_of_side_by_side_faults_do_not_overlap(qb, tmp_path):
    """Two faults next to each other: "Part pre" was covered by "Part present 3"."""
    from PySide6.QtCore import QRectF
    m = _reject(qb, tmp_path)
    pid = m.activePid
    w = m.imageW
    rows = [{"name": "Part present %d" % i, "where": "Top", "value": "Match 0.53 below 0.80",
             "limit": "", "margin": 0.1, "pid": pid, "cropUrl": "",
             "box": QRectF(w * 0.30 + i * w * 0.06, w * 0.2, w * 0.055, w * 0.1)} for i in range(2)]
    view, _ = show(qb, m, (1366, 768), settle=0.8)
    try:
        m.refresh = lambda *a: None              # the window's timers keep their hands off
        m.failures.set_rows(rows)
        m.changed.emit()
        pump(0.3)
        tags = [t.mapRectToScene(t.boundingRect()) for t in _items(view, "faultTag")
                if t.isVisible()]
        for i, a in enumerate(tags):
            for b in tags[i + 1:]:
                assert not a.intersects(b), (a, b)
        view.grabWindow().save(os.path.join(os.path.dirname(__file__), "..", "build",
                                            "inspect-shots", "fault_tags.png"))
    finally:
        close(view)
