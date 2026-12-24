"""12-22: editing and deleting jobs with the mouse and the keyboard, through
the jobs popup's own buttons.

Found by driving each of them in the real window: a name typed and not
confirmed was thrown away without a word; deleting one job closed the editor
of the job being worked on; a deleted job's result columns stayed and a new
job of the same name got them; a rename the disk refused was not said; Delete
did nothing in the jobs list.
"""
import json
import os
import sys
import time

import pytest

from test_board_cycle import GOOD, qapp, qb  # noqa: F401
from PySide6.QtCore import QEvent, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

VIA = ["menu", "editor"]


def _pump(s=0.2):
    end = time.time() + s
    while time.time() < end:
        QApplication.processEvents()
        time.sleep(0.005)
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    QApplication.processEvents()


@pytest.fixture
def said(monkeypatch):
    """Boxes shown, answered Yes; an exception in a click handler fails the test."""
    boxes, errors = [], []
    monkeypatch.setattr(sys, "excepthook", lambda t, e, tb: errors.append("%s: %s" % (t.__name__, e)))
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes))
    for n in ("information", "warning"):
        monkeypatch.setattr(QMessageBox, n, staticmethod(lambda *a, **k: boxes.append(a[2])))
    yield boxes
    assert not errors


def _three(qb):
    qb.new_application("Board", GOOD)
    qb.add_job("Top", GOOD)
    qb.add_job("Bottom", GOOD)
    qb.show()
    _pump()
    return [j["pid"] for j in qb.station.jobs]


def _popup(qb, via, pid):
    if via == "menu":
        return qb.jobs_popup()
    ed = qb.open_job_editor(pid)
    _pump()
    ed.jobPick.showPopup()
    return ed.jobPick.popup_widget


def _click(b):
    QTest.mouseClick(b, Qt.LeftButton)


def _type(pp, pid, text):
    _click(pp.buttons[pid][1])                   # the pencil
    ed = pp.buttons[pid][0]
    ed.clear()
    QTest.keyClicks(ed, text)
    return ed


def _job_json(qb):
    with open(os.path.join(qb.station.app_folder(), "job.json"), encoding="utf-8") as f:
        return json.load(f)


@pytest.mark.parametrize("via", VIA)
@pytest.mark.parametrize("how", ["enter", "click away", "another pencil"])
def test_a_typed_name_is_kept(qb, said, via, how):
    a, b, c = _three(qb)
    pp = _popup(qb, via, a)
    ed = _type(pp, b, "Side two")
    if how == "enter":
        QTest.keyClick(ed, Qt.Key_Return)
    elif how == "click away":
        pp.close()
    else:
        _click(pp.buttons[c][1])
    _pump()
    assert qb.job_name(b) == "Side two" and not said
    assert [m["name"] for m in _job_json(qb)["sides"]] == ["Job 1", "Side two", "Bottom"]


def test_escape_drops_a_typed_name(qb, said):
    a, b, _c = _three(qb)
    pp = _popup(qb, "menu", a)
    QTest.keyClick(_type(pp, b, "Side two"), Qt.Key_Escape)
    pp.close()
    _pump()
    assert qb.job_name(b) == "Top" and not said


@pytest.mark.parametrize("which", [0, 1, 2])
def test_deleting_a_job_leaves_the_other_editors_open(qb, said, which):
    pids = _three(qb)
    for p in reversed(pids):
        qb.open_job_editor(p)
    pp = _popup(qb, "editor", pids[0])
    _click(pp.buttons[pids[which]][2])           # the bin
    _pump()
    left = [p for p in pids if p != pids[which]]
    assert [j["pid"] for j in qb.station.jobs] == left == sorted(qb._job_editors, key=pids.index)
    for ed in qb._job_editors.values():
        assert [ed.jobPick.itemData(i) for i in range(ed.jobPick.count())] == left
    if which:
        assert qb.mdi.activeSubWindow().widget().pid == pids[0], "not the job being worked on"


def test_a_deleted_jobs_result_columns_go_with_it(qb, said):
    a, b, c = _three(qb)
    qb.station.set_posted([b + "/align_1.score", c + "/align_1.score"])
    assert qb.remove_job(b, confirm=False)
    assert qb.station.posted == _job_json(qb)["posted"] == [c + "/align_1.score"]


def test_a_rename_the_disk_refuses_is_said(qb, said, monkeypatch):
    from vision_station.core import atomic
    a, b, _c = _three(qb)

    def refuse(*x, **k):
        raise PermissionError(13, "Access is denied")
    monkeypatch.setattr(atomic, "write_text", refuse)
    pp = _popup(qb, "menu", a)
    QTest.keyClick(_type(pp, b, "Side two"), Qt.Key_Return)
    qb.rename_project("Other")
    _pump()
    assert len(said) == 2 and "Top was not renamed" in said[0] and "Access is denied" in said[0]
    assert qb.job_name(b) == "Top"


def test_delete_key_in_the_jobs_list(qb, said):
    a, b, c = _three(qb)
    qb.jobs.setCurrentItem(qb.jobs.topLevelItem(1))
    qb.jobs.setFocus()
    _pump()
    QTest.keyClick(qb.jobs, Qt.Key_Delete)
    _pump()
    assert [j["pid"] for j in qb.station.jobs] == [a, c]
