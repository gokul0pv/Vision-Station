"""12-26: faults read from the line PC's crash.log and light.log.

- Keep adjusted changed the light on nearly every part (29, 35, 29, 35 ...;
  back between 32 and 131), so no two pictures of one part were as bright
- the crash log's own dump of the other threads ended the program
  (12-23 10:25: access violation inside the dump of a harmless 0x8001010d)
- one unreadable job.json, and the program did not start at all (12-22 14:38)
- one result graphic already deleted, and every later edit raised (12-17)
- a job could not be deleted while anything had its folder open
"""
import json
import os
import sys

import numpy as np
import pytest

from test_board_cycle import GOOD, qapp, qb  # noqa: F401
from vision_station.core import job as jobmod
from vision_station.hardware import light as L
from vision_station.ui import main_window as V
from PySide6.QtWidgets import QMessageBox


# ------------------------------------------------------------------ light
def _board(shine, bg):
    b = np.full((300, 400), bg, float)
    b[50:100, 50:350] = bg * 2.2
    b[150:190, 150:150 + shine] = np.linspace(4, 14, shine) * bg
    return b


def _shot(b, level, rng):
    g = np.clip(b * level / 40.0 + rng.normal(0, 1.5, b.shape), 0, 255).astype(np.uint8)
    return np.dstack([g] * 3)


def _light(level=40):
    from test_light import FakeController, opener_for
    lt = L.Light(opener_for(FakeController(level=level)))
    lt.configure({"enabled": True, "port": "COM7", "auto": True, "target": "reference"})
    return lt


def _levels(boards, teach, runs, start=40):
    lt, rng, out = _light(), np.random.default_rng(1), []
    for i in range(runs):
        out.append(lt.job_level("j", start))
        lt.auto_step(_shot(boards(rng), out[-1], rng), teach, pid="j", taught=start)
    return out


def test_parts_that_differ_do_not_move_the_light_every_run():
    teach = _shot(_board(75, 55), 40, np.random.default_rng(0))
    got = _levels(lambda r: _board(int(r.integers(60, 160)), float(r.normal(50, 4))), teach, 60)
    changes = sum(a != b for a, b in zip(got, got[1:]))
    assert changes <= 6, got
    assert max(got[20:]) / min(got[20:]) < 1.35, got


def test_too_dark_and_burnt_out_at_once_does_not_swing():
    teach = _shot(_board(75, 55), 40, np.random.default_rng(0))
    got = _levels(lambda r: _board(int(r.integers(198, 203)), 41), teach, 80)
    assert len(set(got[40:])) == 1, got


def test_an_aged_lamp_is_still_made_up_for():
    teach = _shot(_board(75, 55), 40, np.random.default_rng(0))
    got = _levels(lambda r: _board(75, 55) * 0.7, teach, 30)
    assert 52 <= got[-1] <= 61, got


# --------------------------------------------------------------- crash log
HARMLESS = ("Windows fatal exception: code 0x8001010d\n\n"
            "Thread 0x00002f94 (most recent call first):\n"
            '  File "threading.py", line 1012 in run\n\n'
            "Current thread 0x00002454 (most recent call first):\n"
            '  File "launcher.py", line 16 in <module>\n')


def test_harmless_windows_messages_become_one_line(tmp_path):
    p = tmp_path / "crash.log"
    real = ("Windows fatal exception: code 0x8001010d\n\n"
            "Thread 0x00002008 (most recent call first):\n"
            '  File "vision_station\\ui\\previews.py", line 156 in reduce\n'
            "  File Windows fatal exception: access violation\n\n")
    p.write_text("\n==== started A\n" + HARMLESS + HARMLESS + "[exception 10:00:00]\nValueError: x\n"
                 "\n==== started B\n" + real + "\n==== started C\n", encoding="utf-8")
    V.tidy_crash_log(str(p))
    t = p.read_text(encoding="utf-8")
    a, b = t.split("==== started B")
    assert "fatal" not in a and a.count("0x8001010d") == 1 and "2 times" in a
    assert "ValueError: x" in a and "started A" in a
    assert "access violation" in b and "previews.py" in b and "started C" in b
    before = t
    V.tidy_crash_log(str(p))
    assert p.read_text(encoding="utf-8") == before, "changed again"


def test_on_windows_only_the_faulting_thread_is_dumped(tmp_path, monkeypatch, qapp):
    import faulthandler
    got = {}
    monkeypatch.setattr(V.paths, "LOGS", str(tmp_path))
    monkeypatch.setattr(V.sys, "platform", "win32")
    monkeypatch.setattr(faulthandler, "enable", lambda **k: got.update(k))
    from PySide6 import QtCore
    monkeypatch.setattr(QtCore, "qInstallMessageHandler", lambda h: None)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    import threading
    monkeypatch.setattr(threading, "excepthook", threading.excepthook)
    f = V._crash_log()
    f.close()
    assert got["all_threads"] is False


# ---------------------------------------------------------- a broken project
def _job_file(qb):
    return os.path.join(qb.station.app_folder(), "job.json")


def test_a_job_file_saved_by_notepad_opens(qb):
    qb.new_application("Board", GOOD)
    with open(_job_file(qb), encoding="utf-8") as f:
        t = f.read()
    with open(_job_file(qb), "w", encoding="utf-8-sig") as f:
        f.write(t)
    assert qb.open_application(qb.station.app_id)
    assert len(qb.station.jobs) == 1


def test_an_unreadable_job_file_does_not_stop_the_start(qb, tmp_path, monkeypatch):
    said = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: said.append(a[2])))
    qb.new_application("Board", GOOD)
    app, root = qb.station.app_id, qb.root
    with open(_job_file(qb), "w", encoding="utf-8") as f:
        f.write('{"name": "Board", "sides": [,]}')
    for a in list(os.listdir(root)):               # it is the only project
        if a != app and os.path.isdir(os.path.join(root, a)):
            os.rename(os.path.join(root, a), str(tmp_path / ("away_" + a)))
    w = V.QuickBuild(root)
    try:
        assert w.station.jobs == [] and app in w.start_problem and "line 1" in w.start_problem
        assert not w.open_application(app)
        assert said and "job.json" in said[-1]
    finally:
        w.dirty.clear()
        w.close()


def test_choosing_an_unreadable_project_keeps_the_open_one(qb, monkeypatch):
    said = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: said.append(a[2])))
    qb.new_application("Board", GOOD)
    app = qb.station.app_id
    os.makedirs(os.path.join(qb.root, "broken"))
    with open(os.path.join(qb.root, "broken", "job.json"), "w") as f:
        f.write("{")
    assert not qb.open_application("broken")
    assert said and qb.station.app_id == app and len(qb.station.jobs) == 1


def test_an_unreadable_job_in_a_project_keeps_the_open_one(qb, monkeypatch):
    said = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: said.append(a[2])))
    qb.new_application("Board", GOOD)
    app, pid = qb.station.app_id, qb.station.jobs[0]["pid"]
    with open(os.path.join(qb.station.app_folder(), "sides", pid.split("/")[1],
                           "project.json"), "w") as f:
        f.write("")
    assert not qb.open_application(app)
    assert "project.json" in said[-1] and [j["pid"] for j in qb.station.jobs] == [pid]


def test_a_new_teach_picture_forgets_what_the_last_runs_asked():
    teach = _shot(_board(75, 55), 40, np.random.default_rng(0))
    lt, dark = _light(), (teach * 0.6).astype(np.uint8)
    for _ in range(L.STEADY_RUNS - 1):
        assert lt.auto_step(dark, teach, pid="j", taught=40) is None
    lt.forget_job("j")
    assert lt.auto_step(dark, teach, pid="j", taught=40) is None
    assert lt.job_level("j", 40) == 40


# ------------------------------------------------------------ result graphics
def test_a_graphic_already_deleted_does_not_stop_the_drawing(qapp):
    import shiboken6
    from vision_station.ui.canvas import ImageCanvas
    c = ImageCanvas()
    c.set_image(np.zeros((60, 80, 3), np.uint8))
    res = [{"tool_id": "a", "status": "pass", "caption": ["OK"],
            "graphics": [{"kind": "rect", "points": [(5, 5), (30, 30)], "status": "pass",
                          "role": "region", "label": ""}]}]
    c.draw_results(res)
    shiboken6.delete(c.overlay[0])
    c.draw_results(res)
    c.draw_results(res)
    assert len(c.overlay) == 2 and all(shiboken6.isValid(i) for i in c.overlay)


# ---------------------------------------------------------------- deleting
def _busy(monkeypatch, on):
    real = os.rename

    def rename(a, b):
        if on[0] and os.sep + "sides" + os.sep in str(a):
            raise PermissionError(32, "being used by another process")
        return real(a, b)
    monkeypatch.setattr(jobmod.os, "rename", rename)
    monkeypatch.setattr(jobmod, "REMOVE_WAIT_S", 0.0)


def test_a_job_is_deleted_while_its_folder_is_in_use(qb, monkeypatch):
    said = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: said.append(a[2])))
    qb.new_application("Board", GOOD)
    qb.add_job("Top", GOOD)
    a, b = [j["pid"] for j in qb.station.jobs]
    side = b.split("/")[1]
    folder = os.path.join(qb.station.app_folder(), "sides", side)
    on = [True]
    _busy(monkeypatch, on)
    assert qb.remove_job(b, confirm=False) and not said
    assert [j["pid"] for j in qb.station.jobs] == [a]
    with open(_job_file(qb), encoding="utf-8") as f:
        spec = json.load(f)
    assert [m["id"] for m in spec["sides"]] == ["job_1"] and spec["leftover"] == [side]
    assert os.path.exists(os.path.join(folder, "project.json")), "half moved"
    # a new job of the same name does not get the old folder
    new = qb.add_job("Top", GOOD)
    assert new and new != b
    on[0] = False                                  # let go: moved at the next opening
    qb.open_application(qb.station.app_id)
    assert not os.path.exists(folder)
    kept = os.listdir(os.path.join(qb.station.app_folder(), "removed"))
    assert len(kept) == 1 and kept[0].startswith(side)
    with open(_job_file(qb), encoding="utf-8") as f:
        assert "leftover" not in json.load(f)
    assert [j["pid"] for j in qb.station.jobs] == [a, new]


# -------------------------------------------------------- Vision Result's page
def test_the_pages_colours_wait_for_the_page(qapp):
    """"Cannot read properties of null (reading 'style')" at every start."""
    from PySide6.QtQml import QJSEngine
    from vision_station.results_app import app as R
    js = QJSEngine()
    js.evaluate("""var told = null, stopped = 0, got = {};
        var document = {documentElement: null};
        function MutationObserver(f) { this.f = f; told = this; }
        MutationObserver.prototype.observe = function () {};
        MutationObserver.prototype.disconnect = function () { stopped++; };""")
    r = js.evaluate(R.tokens_script({"--bg": "#101010"}))
    assert not r.isError(), r.toString()
    js.evaluate("""told.f([], told);
        document.documentElement = {style: {setProperty: function (k, v) { got[k] = v; }}};
        told.f([], told);""")
    assert js.evaluate("got['--bg']").toString() == "#101010"
    assert js.evaluate("stopped").toInt() == 1
