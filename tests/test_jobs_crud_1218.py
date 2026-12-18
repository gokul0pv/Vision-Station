"""12-18: adding, renaming and deleting jobs -- every path, checked step by step.

Found on the station and by driving each path: a delete that raced the
engine process left a job half deleted (gone from job.json, its folder half
copied to removed/ and half left in sides/); the right-click menu deleted the
last job; a cancelled save question or an unfinished board after the folder
had moved left the window listing a job that was gone; other open editors'
job dropdowns kept the old name; a long name stopped Add job with an error.
"""
import json
import os

import pytest

from test_board_cycle import GOOD, qapp, qb  # noqa: F401
from vision_station.core import job as jobmod
from vision_station.ui import main_window as V  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402


def _three(qb):
    qb.new_application("Board", GOOD)
    qb.add_job("Top", GOOD)
    qb.add_job("Bottom", GOOD)
    return [j["pid"] for j in qb.station.jobs]


def _disk(qb):
    with open(os.path.join(qb.station.app_folder(), "job.json"), encoding="utf-8") as f:
        return [("%s/%s" % (qb.station.app_id, m["id"]), m["name"])
                for m in json.load(f)["sides"]]


def _run_view(qb):
    import time
    qb.show_run_view()
    t0 = time.time()
    while time.time() - t0 < 5 and getattr(qb, "inspect_model", None) is None:
        QApplication.processEvents()
        time.sleep(0.02)
    if getattr(qb, "inspect_model", None) is None:
        pytest.skip("no Quick Run View here")
    return qb.inspect_model


def _consistent(qb):
    mem = [(j["pid"], j["name"]) for j in qb.station.jobs]
    assert _disk(qb) == mem
    for pid, _n in mem:
        assert os.path.exists(os.path.join(qb.station.store._folder(pid), "project.json"))
    side = [qb.jobs.topLevelItem(i).data(0, 0x100) for i in range(qb.jobs.topLevelItemCount())]
    assert side == [p for p, _n in mem]
    assert set(qb._displays) == {p for p, _n in mem}


# ------------------------------------------------------------------ core
def test_remove_side_never_leaves_a_half_deleted_job(tmp_path, monkeypatch):
    j = jobmod.create_job(str(tmp_path / "b"), "B")
    import numpy as np
    img = np.zeros((20, 20, 3), np.uint8)
    j.add_side("job_1", "Job 1", img)
    j.add_side("top", "Top", img)
    monkeypatch.setattr(jobmod, "REMOVE_WAIT_S", 0.0)

    def busy(*a):
        raise PermissionError(32, "being used by another process")
    monkeypatch.setattr(jobmod.os, "rename", busy)
    with pytest.raises(OSError):
        j.remove_side("top")
    j = jobmod.Job(str(tmp_path / "b"))
    assert [m["id"] for m in j.spec["sides"]] == ["job_1", "top"], "job.json lost the job"
    assert os.path.exists(tmp_path / "b" / "sides" / "top" / "project.json")
    assert not os.path.exists(tmp_path / "b" / "removed") or not os.listdir(tmp_path / "b" / "removed")


def test_remove_side_waits_for_a_busy_folder(tmp_path, monkeypatch):
    j = jobmod.create_job(str(tmp_path / "b"), "B")
    import numpy as np
    j.add_side("top", "Top", np.zeros((20, 20, 3), np.uint8))
    real, n = os.rename, []
    monkeypatch.setattr(jobmod.time, "sleep", lambda s: None)

    def twice_busy(a, b):
        n.append(1)
        if len(n) < 3:
            raise PermissionError(5, "Access is denied")
        return real(a, b)
    monkeypatch.setattr(jobmod.os, "rename", twice_busy)
    j.remove_side("top")
    assert j.spec["sides"] == [] and os.listdir(tmp_path / "b" / "removed")


def test_side_ids_stay_short_and_never_a_windows_device_name(tmp_path):
    j = jobmod.create_job(str(tmp_path / "b"), "B")
    assert len(j.unique_side_id("x" * 240)) <= 40
    for dev in ("CON", "nul", "Com7", "LPT1", "aux", "prn"):
        assert j.unique_side_id(dev).lower() not in ("con", "nul", "com7", "lpt1", "aux", "prn")


# ------------------------------------------------------------------ window
def test_rename_shows_in_every_open_editors_job_dropdown(qb):
    a, b, c = _three(qb)
    eds = [qb.open_job_editor(p) for p in (a, b, c)]
    qb.rename_job(b, "Top side")
    for ed in eds:
        assert ed.jobPick.itemText(ed.jobPick.findData(b)).rstrip(" *") == "Top side"


def test_the_last_job_cannot_be_removed_from_any_menu(qb, monkeypatch):
    said = []
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *x, **k: said.append(x[2])))
    qb.new_application("Board", GOOD)
    pid = qb.station.jobs[0]["pid"]
    assert not qb.remove_job(pid, confirm=False)
    assert [j["pid"] for j in qb.station.jobs] == [pid] and said
    _consistent(qb)


def test_a_busy_folder_is_said_and_nothing_is_lost(qb, monkeypatch):
    a, b, c = _three(qb)
    monkeypatch.setattr(jobmod, "REMOVE_WAIT_S", 0.0)
    monkeypatch.setattr(jobmod.os, "rename", lambda *x: (_ for _ in ()).throw(
        PermissionError(32, "being used by another process")))
    said = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *x, **k: said.append(x[2])))
    assert not qb.remove_job(c, confirm=False)
    assert said and "Bottom" in said[0]
    assert [j["pid"] for j in qb.station.jobs] == [a, b, c]
    _consistent(qb)


def test_a_cancelled_save_question_deletes_nothing(qb, monkeypatch):
    a, b, c = _three(qb)
    qb.open_job_editor(a)
    qb.mark_dirty(a)
    monkeypatch.setattr(V, "confirm_unsaved", lambda *x, **k: "cancel")
    assert not qb.remove_job(c, confirm=False)
    assert [j["pid"] for j in qb.station.jobs] == [a, b, c]
    assert a in qb.dirty
    _consistent(qb)


def test_an_unfinished_board_is_asked_about_first(qb, monkeypatch):
    a, b, c = _three(qb)
    monkeypatch.setattr(V.QuickBuild, "_cycle_open", lambda self: True)

    class Cycle:
        code, taken, total = "FIC1", 1, 3
    qb.cycle = Cycle()
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *x, **k: QMessageBox.No))
    assert not qb.remove_job(b, confirm=False)
    qb.cycle = None
    assert [j["pid"] for j in qb.station.jobs] == [a, b, c]
    _consistent(qb)


def test_a_long_name_adds_a_job(qb):
    qb.new_application("Board", GOOD)
    pid = qb.add_job("Long " + "x" * 240, GOOD)
    assert pid and qb.job_name(pid).startswith("Long xxx")
    _consistent(qb)


def test_two_jobs_cannot_share_a_name(qb, monkeypatch):
    a, b, c = _three(qb)
    said = []
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *x, **k: said.append(x[2])))
    assert qb.add_job("top", GOOD) is None
    assert len(qb.station.jobs) == 3
    qb.rename_job(c, " TOP ")
    assert qb.job_name(c) == "Bottom" and len(said) == 2
    qb.rename_job(b, "top")                      # its own name in other letters: fine
    assert qb.job_name(b) == "top"
    _consistent(qb)


def test_a_job_added_again_does_not_show_the_deleted_ones_picture(qb):
    a, b, c = _three(qb)
    m = _run_view(qb)
    before = m.version(b)
    assert qb.remove_job(b, confirm=False)
    assert qb.add_job("Top", GOOD) == b          # the same folder name again
    assert m.version(b) > before, "the Run View would show the deleted job's cached picture"


def test_closing_with_the_run_view_already_deleted(qb):
    _run_view(qb)
    c = getattr(qb, "_inspect_container", None)
    if c is None:
        pytest.skip("no Quick Run View here")
    import shiboken6
    shiboken6.delete(c)
    qb._drop_inspect()                           # raised; the window then did not close


def test_the_engine_skips_a_job_whose_folder_is_gone(tmp_path):
    from vision_station.engine.host import _Engine
    import shutil
    from test_board_cycle import HERE
    shutil.copytree(os.path.join(HERE, "projects", "demo_led_panel"), str(tmp_path / "demo"),
                    ignore=shutil.ignore_patterns("results", "dataset"))
    sent = []

    class Conn:
        def send(self, m):
            sent.append(m)
    e = _Engine(Conn(), 1)
    e.warm = lambda: None
    e.load(str(tmp_path), ["demo", "gone/job_1"])
    assert list(e.projects) == ["demo"] and sent[0][0] == "loaded"
