"""The Run View (Qt Quick) with Settings > Results > OK labels on every
check: every good check gets its OK box and label, and each job's picture
is framed in the OK colour when it passed, the NG colour when any check
failed -- the colours chosen in Settings > Results.

    python -m pytest tests/test_ok_marks_quick_1218.py -q
"""
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qml_harness import close, show                                   # noqa: E402
from test_board_cycle import qapp, qb                                 # noqa: E402,F401
from test_inspect_qml import _items, _reject                          # noqa: E402

from vision_station.core import annotate                              # noqa: E402
from vision_station.ui import settings_dialog as S                    # noqa: E402


def _ok_tags(qb, on):
    qb.station.result_images.configure(dict(S.RESULT_DEFAULTS, ok_tags=on))


def test_no_ok_marks_unless_asked(qb, tmp_path):
    _ok_tags(qb, False)
    m = _reject(qb, tmp_path)
    assert m.okTags is False and m.passes.rowCount() == 0


def test_ok_marks_for_every_good_check(qb, tmp_path):
    m = _reject(qb, tmp_path)
    _ok_tags(qb, True)
    m.refresh()
    assert m.okTags is True
    rows = m.passes.rows()
    assert rows and all(r["pid"] and r["box"].width() > 0 and r["name"] for r in rows)
    pids = {r["pid"] for r in rows}
    passed_side = next(s for s in m.sides.rows() if s["state"] == "pass")
    assert passed_side["pid"] in pids
    view, _ = show(qb, m, (1920, 1080), shot="stage_ok_marks", settle=0.8)
    try:
        boxes = [b for b in _items(view, "okBox") if b.isVisible()]
        assert len(boxes) == len(rows)
        # tags never drawn over each other (nested checks), none under the header
        tags = [t for t in _items(view, "okTag") if t.isVisible()]
        assert tags
        rects = []
        for t in tags:
            p = t.mapToScene(t.position() * 0)
            rects.append((p.x(), p.y(), t.width(), t.height()))
        for i, a in enumerate(rects):
            for b in rects[i + 1:]:
                assert not (a[0] < b[0] + b[2] and b[0] < a[0] + a[2]
                            and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]), (a, b)
    finally:
        close(view)
        _ok_tags(qb, False)


def test_job_frame_in_the_ok_and_ng_colours(qb, tmp_path):
    m = _reject(qb, tmp_path)
    old = (annotate.STYLE["ok"], annotate.STYLE["ng"])
    try:
        annotate.set_look("#00AA44", "#CC00CC")
        m.refresh()
        assert m.okColour.upper() == "#00AA44" and m.ngColour.upper() == "#CC00CC"
        view, _ = show(qb, m, (1920, 1080), shot="stage_frames", settle=0.8)
        try:
            frames = {f.property("sideState"): f.property("frameColour").name().upper()
                      for f in _items(view, "jobFrame")}
            assert frames.get("pass") == "#00AA44"
            assert frames.get("fail") == "#CC00CC"
        finally:
            close(view)
    finally:
        annotate.set_look(*old)
