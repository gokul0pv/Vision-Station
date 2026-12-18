"""What the Qt Quick Inspect view shows, as data (ui/inspect/models.py): the
state of the board, the words and the one button for the next step, the
sides, and the failed checks lowest margin first."""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from test_board_cycle import (BAD, CODE, GOOD, _settle, _three_jobs,  # noqa: E402,F401
                              _two_sides_no_barcode, qapp, qb)


def _roles(model):
    names = {bytes(v).decode(): k for k, v in model.roleNames().items()}
    out = []
    for r in range(model.rowCount()):
        ix = model.index(r, 0)
        out.append({n: model.data(ix, k) for n, k in names.items()})
    return out


def test_states_follow_the_board(qb, tmp_path):
    from vision_station.ui.inspect.models import bind
    pids, _pics = _three_jobs(qb, tmp_path)
    names = [j["name"] for j in qb.station.jobs]
    m = bind(qb)
    assert m.state == "ready"
    assert m.title == "Scan the board"
    assert m.subtitle == "Hold the label under the reader. %s is taken first." % names[0]
    assert (m.buttonText, m.buttonKey, m.buttonEnabled) == ("Scan now", "F6", True)
    assert qb.barcode_scanned(CODE)
    assert m.state == "inspecting" and m.title == names[0]
    assert m.buttonText == "Inspecting…" and not m.buttonEnabled
    _settle(qb)
    assert m.state == "turn" and m.boardCode == CODE and m.activeIndex == 1
    assert m.title == "Turn the board"
    assert m.subtitle == "%s side up, then Capture." % names[1]
    assert (m.buttonText, m.buttonKey) == ("Capture %s" % names[1], "F5")
    for _ in range(2):
        qb.capture_next()
        _settle(qb)
    k = sum(len(r["tools"]) for r in qb.last_cycle.results.values())
    assert m.state == "accept" and m.title == "ACCEPT"
    assert m.subtitle == "Every side passed · %d check%s" % (k, "" if k == 1 else "s")
    assert m.boardCode == qb.last_cycle.label          # finished board keeps its code
    assert (m.buttonText, m.buttonKey) == ("Scan next board", "F6")
    assert m.lastBoards == [True]
    assert (m.okCount, m.ngCount) == (1, 0)                # boards, not sides


def test_a_rejected_side_lists_failures_lowest_margin_first(qb, tmp_path):
    from vision_station.ui.inspect.models import bind
    import cv2
    import numpy as np
    pids, _pics = _three_jobs(qb, tmp_path)
    blank = str(tmp_path / "blank.png")
    cv2.imwrite(blank, np.zeros((480, 640, 3), np.uint8))     # no board: the part is not found
    qb.station.sources[pids[1]].use_files([blank])
    m = bind(qb)
    assert qb.barcode_scanned(CODE)
    _settle(qb)
    for _ in range(2):
        qb.capture_next()
        _settle(qb)
    assert m.state == "reject" and m.title == "REJECT"
    side = qb.station.jobs[1]["name"]
    res = qb.last_cycle.results[pids[1]]
    f = sum(1 for t in res["tools"] if t.get("status") != "pass")
    n = len(res["tools"])
    assert m.subtitle == "%s failed %d of %d check%s" % (side, f, n, "" if n == 1 else "s")
    assert m.boardCode == qb.last_cycle.label
    assert m.nextText == ("Put the board on the reject rack, then scan the next one. "
                          "Placed wrong? Undo and capture %s again." % side)
    rows = _roles(m.failures)
    assert len(rows) == f and f > 0
    margins = [r["margin"] for r in rows]
    assert margins == sorted(margins)
    assert all(0.0 <= x <= 1.0 for x in margins)
    assert all(r["name"] and r["where"] == side for r in rows)
    assert any(r["box"].width() > 0 for r in rows)
    assert all(r["cropUrl"].startswith("image://station/") for r in rows)
    assert m.lastBoards == [False]


def test_sides_model_states_for_two_and_twelve_jobs(qb, tmp_path):
    from vision_station.ui.inspect.models import bind
    pids, _pics = _three_jobs(qb, tmp_path)
    m = bind(qb)
    assert [r["state"] for r in _roles(m.sides)] == ["wait", "wait", "wait"]
    assert qb.barcode_scanned(CODE)
    _settle(qb)
    assert [r["state"] for r in _roles(m.sides)] == ["pass", "turn", "wait"]
    for i in range(9):
        qb.add_job("Extra %d" % i, GOOD)
    qb.cancel_board(ask=False)
    m.refresh()
    assert m.sides.rowCount() == 12


def test_no_barcode_board_says_run_next_board(qb, tmp_path):
    from vision_station.ui.inspect.models import bind
    _two_sides_no_barcode(qb, tmp_path)
    m = bind(qb)
    first = qb.station.jobs[0]["name"]
    assert m.state == "ready" and m.title == "Ready"
    assert (m.buttonText, m.buttonKey) == ("Run %s" % first, "F5")
    for _ in range(2):
        qb.run_once()
        _settle(qb)
    assert m.state == "accept"
    assert (m.buttonText, m.buttonKey) == ("Run next board", "F5")


def test_primary_slot_captures_the_current_side(qb, tmp_path, monkeypatch):
    from vision_station.ui.inspect.models import bind
    _three_jobs(qb, tmp_path)
    m = bind(qb)
    assert qb.barcode_scanned(CODE)
    _settle(qb)
    assert m.state == "turn"
    calls = []
    real = qb.capture_next
    monkeypatch.setattr(qb, "capture_next", lambda: calls.append(1) or real())
    m.primary()
    _settle(qb)
    assert calls == [1]
    assert qb.cycle.taken == 2


def test_stage_image_is_device_pixel_sized(qb, tmp_path):
    """At 200 % a stage drawn from a picture sized in points was blurred."""
    import threading
    import numpy as np
    from PySide6.QtCore import QSize
    from vision_station.ui.inspect.images import StationImages
    from vision_station.ui.inspect.models import bind
    pids, _pics = _three_jobs(qb, tmp_path)
    m = bind(qb)
    qb.station.last[pids[0]] = {"verdict": "PASS", "tools": [],
                                "input_image": np.zeros((3000, 4000, 3), np.uint8)}
    prov = StationImages(qb, m)
    prov.dpr = 2.0
    size = QSize()
    from urllib.parse import quote
    img = prov.requestImage("%s/1/stage" % quote(pids[0], safe=""), size, QSize(800, 600))
    assert (img.width(), img.height()) == (1600, 1200)
    assert img.devicePixelRatio() == 2.0
    assert (size.width(), size.height()) == (1600, 1200)


def test_crop_contains_the_fault_box_with_padding(qb, tmp_path):
    import cv2
    import numpy as np
    from PySide6.QtCore import QSize
    from vision_station.ui.inspect.images import StationImages
    from vision_station.ui.inspect.models import bind
    pids, _pics = _three_jobs(qb, tmp_path)
    blank = str(tmp_path / "blank.png")
    cv2.imwrite(blank, np.zeros((480, 640, 3), np.uint8))
    qb.station.sources[pids[1]].use_files([blank])
    m = bind(qb)
    assert qb.barcode_scanned(CODE)
    _settle(qb)
    for _ in range(2):
        qb.capture_next()
        _settle(qb)
    rows = m.failures.rows()
    assert rows
    prov = StationImages(qb, m)
    url = rows[0]["cropUrl"][len("image://station/"):]
    img = prov.requestImage(url, QSize(), QSize(264, 176))
    assert not img.isNull() and img.width() <= 264 and img.height() <= 176


def test_an_unknown_picture_is_an_empty_image_not_an_error(qb, tmp_path):
    from PySide6.QtCore import QSize
    from vision_station.ui.inspect.images import StationImages
    from vision_station.ui.inspect.models import bind
    _three_jobs(qb, tmp_path)
    prov = StationImages(qb, bind(qb))
    img = prov.requestImage("nojob/1/stage", QSize(), QSize(100, 100))
    assert img.isNull() or img.width() <= 100


def test_an_accepted_board_shows_its_last_side_on_the_stage(qb, tmp_path):
    """The stage stayed black after ACCEPT: no side was made the active one."""
    from vision_station.ui.inspect.models import bind
    _two_sides_no_barcode(qb, tmp_path)
    m = bind(qb)
    for _ in range(2):
        qb.run_once()
        _settle(qb)
    assert m.state == "accept"
    last = qb.station.jobs[-1]
    assert m.activePid == last["pid"] and m.activeName == last["name"]
    assert m.imageW > 0 and m.imageKind == "stage"
    assert m.scanning is False


def test_a_sharp_picture_landing_does_not_count_the_board_again(qb, tmp_path):
    """"Last 2" after one board: the picture's reload (bump) looked like a
    new board to the shift strip."""
    from vision_station.ui.inspect.models import bind
    qb.new_application("Board", GOOD)                  # one inspection: no board cycle
    for pid in qb.station.sources:
        qb.station.sources[pid].use_files([GOOD])
    m = bind(qb)
    qb.run_once()
    _settle(qb)
    assert m.state == "accept" and m.lastBoards == [True]
    for j in qb.station.jobs:
        m.bump(j["pid"])
    assert m.lastBoards == [True]


def test_the_side_badge_counts_only_that_sides_failures(qb, tmp_path):
    """The badge over a side that failed 4 said 5: it counted the
    failures of every side."""
    import cv2
    import numpy as np
    from vision_station.ui.inspect.models import bind
    pids, _pics = _three_jobs(qb, tmp_path)
    blank = str(tmp_path / "blank.png")
    cv2.imwrite(blank, np.zeros((480, 640, 3), np.uint8))
    for pid in pids[1:]:
        qb.station.sources[pid].use_files([blank])
    m = bind(qb)
    assert qb.barcode_scanned(CODE)
    _settle(qb)
    for _ in range(2):
        qb.capture_next()
        _settle(qb)
    assert m.state == "reject" and m.activePid == pids[1]
    rows = m.failures.rows()
    mine = sum(1 for r in rows if r["pid"] == pids[1])
    assert len(rows) > mine > 0
    assert m.activeFailCount == mine


def test_the_strip_counts_boards_not_sides(qb, tmp_path):
    """One two-sided board with both sides bad showed NG 2."""
    import cv2
    import numpy as np
    from vision_station.ui.inspect.models import bind
    pids, _pics = _three_jobs(qb, tmp_path)
    blank = str(tmp_path / "blank.png")
    cv2.imwrite(blank, np.zeros((480, 640, 3), np.uint8))
    for pid in pids[1:]:
        qb.station.sources[pid].use_files([blank])
    m = bind(qb)
    assert qb.barcode_scanned(CODE)
    _settle(qb)
    for _ in range(2):
        qb.capture_next()
        _settle(qb)
    assert m.state == "reject"
    assert (m.okCount, m.ngCount) == (0, 1)
    assert m.yieldPct == 0.0
    # both bad sides named, not only the first
    names = [j["name"] for j in qb.station.jobs]
    assert names[1] in m.subtitle and names[2] in m.subtitle, m.subtitle


def test_reset_counts_clears_the_strip(qb, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    from vision_station.ui.inspect.models import bind
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes))
    qb.new_application("Board", GOOD)
    for pid in qb.station.sources:
        qb.station.sources[pid].use_files([GOOD])
    m = bind(qb)
    qb.run_once()
    _settle(qb)
    assert m.okCount == 1
    acts = [a for a in qb.findChildren(__import__("PySide6.QtGui", fromlist=["QAction"]).QAction)
            if a.text().lower() == "reset counts"]
    assert acts
    acts[0].trigger()                            # as from the menu
    assert (m.okCount, m.ngCount, m.lastBoards, m.avgCycleS) == (0, 0, [], 0.0)
