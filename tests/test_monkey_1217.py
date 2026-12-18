"""12-17: not one path from A to Z -- random actions in random order, the
way a person jumps between things: a tool open, then suddenly another job,
Run, Operator Mode, a rename, the theme, another project... After every
action the program must be in one piece:

- at most one Picture settings panel in the whole program
- an editor's side column holds Layers or one tool, never both or neither
- a live picture only while its Picture settings is open
- every camera a closed Picture settings opened is let go
- in Build (simple view) the jobs list is there to choose another job
- nothing raised (exceptions in Qt slots are collected)

Seeds are fixed so a failure can be replayed: VS_MONKEY_SEEDS=1,2,3
VS_MONKEY_STEPS=80."""
import os
import random
import sys
import time
import traceback

import cv2
import pytest
from PySide6.QtWidgets import QApplication, QFileDialog, QInputDialog, QMessageBox

from test_board_cycle import qapp, qb  # noqa: F401
from test_end_to_end import FakeCam, Line

from vision_station.ui import main_window as V
from vision_station.ui.picture_settings import LIVE, PictureSettingsPanel

SEEDS = [int(s) for s in os.environ.get("VS_MONKEY_SEEDS", "11,22,33").split(",")]
STEPS = int(os.environ.get("VS_MONKEY_STEPS", "70"))


def pump(s=0.05, until=None):
    t0 = time.time()
    while time.time() - t0 < s:
        QApplication.processEvents()
        if until is not None and until():
            return True
        time.sleep(0.005)
    return until() if until is not None else True


class World:
    def __init__(self, qb, rng, ref):
        self.qb, self.rng, self.ref = qb, rng, ref
        self.log = []
        self.n = 0
        self.did = {"picture": 0, "finder": 0, "runs": 0, "live": 0, "switch": 0, "measure": 0}

    # ---------------------------------------------------------------- helpers
    def jobs(self):
        return [j["pid"] for j in self.qb.station.jobs]

    def editors(self):
        return [e for e in list(self.qb._job_editors.values())]

    def an_editor(self, open_one=True):
        eds = self.editors()
        if eds and self.rng.random() < 0.7:
            return self.rng.choice(eds)
        if open_one and self.jobs():
            return self.qb.open_job_editor(self.rng.choice(self.jobs()))
        return None

    def wait_run(self):
        pump(3.0, lambda: not self.qb.station.running)
        if self.qb.station.running:
            self.qb.stop()
            pump(3.0, lambda: not self.qb.station.running)

    # ---------------------------------------------------------------- actions
    def a_open_editor(self):
        if self.jobs():
            self.qb.open_job_editor(self.rng.choice(self.jobs()))

    def a_close_editor(self):
        eds = self.editors()
        if eds:
            self.rng.choice(eds).close()

    def a_pick_job(self):
        ed = self.an_editor()
        if ed is None or ed.jobPick.count() < 2:
            return
        i = self.rng.randrange(ed.jobPick.count())
        ed.jobPick.setCurrentIndex(i)
        ed.jobPick.activated.emit(i)
        self.did["switch"] += 1

    def a_picture_settings(self):
        ed = self.an_editor()
        if ed is not None and ed.picture_settings() is not None:
            self.did["picture"] += 1
            if pump(0.5, lambda: ed._live is not None):
                self.did["live"] += 1

    def a_picture_change(self):
        for ed in self.editors():
            p = ed._side_panel
            if isinstance(p, PictureSettingsPanel):
                w = self.rng.choice(["sat", "black", "clear", "ms", "gain", "auto"])
                if w == "sat":
                    p.sat.setValue(self.rng.randrange(50, 200))
                elif w == "black":
                    p.black.setValue(self.rng.randrange(0, 80))
                elif w == "clear":
                    p.clear.setChecked(not p.clear.isChecked())
                elif w == "ms":
                    p.ms.setValue(self.rng.choice([5.0, 10.0, 20.0]))
                elif w == "gain":
                    p.gainOwn.setChecked(not p.gainOwn.isChecked())
                else:
                    p._auto_colour()
                pump(0.05)
                return

    def a_picture_end(self):
        for ed in self.editors():
            p = ed._side_panel
            if isinstance(p, PictureSettingsPanel):
                how = self.rng.choice(["save", "close", "reference", "side"])
                if how == "save":
                    p._save()
                elif how == "close":
                    p.close_panel()
                elif how == "reference":
                    p._use_as_reference()
                else:
                    ed.close_side_panel()
                return

    def a_find(self):
        ed = self.an_editor()
        if ed is not None and (ed.find_parts if self.rng.random() < 0.5
                               else ed.find_text)() is not None:
            self.did["finder"] += 1

    def a_measure(self):
        """12-17: a Measure length check -- drawn as a line, its Known length
        typed (the job's scale), or the drawing given up."""
        ed = self.an_editor()
        if ed is None or ed.project().reference is None:
            return
        what = self.rng.choice(["add", "add", "known", "escape"])
        if what == "known":
            t = next((t for t in ed._tools() if t["type"] == "measure_length"), None)
            if t is not None:
                ed.select_tool(t["id"])
                t["params"]["known_mm"] = self.rng.choice([0.0, 5.0, 12.5])
                ed._props_changed()
                self.did["measure"] += 1
            return
        ed.begin_add("measure_length")
        if what == "escape":
            ed.cancel_add()
            return
        h, w = ed.project().reference.shape[:2]
        pts = [[self.rng.uniform(0, w), self.rng.uniform(0, h)] for _ in range(2)]
        if ed._armed == "measure_length":
            ed._canvas_drawn("line", {"points": pts})
            self.did["measure"] += 1

    def a_find_close(self):
        for ed in self.editors():
            if ed._part_finder is not None:
                if self.rng.random() < 0.5:
                    ed._part_finder.close()
                else:
                    ed._part_finder.reject()           # Escape
                return

    def a_run(self):
        if not self.qb.station.running:
            n = sum(self.qb.station.counts.values())
            self.qb.run_once()
            self.wait_run()
            if sum(self.qb.station.counts.values()) > n:
                self.did["runs"] += 1
        self.wait_run()

    def a_mode(self):
        m = self.rng.choice(["run", "build", "history"])
        self.qb._mode_chosen(m)

    def a_rename(self):
        if self.jobs():
            self.qb.rename_job(self.rng.choice(self.jobs()), "Job %d" % self.rng.randrange(99))

    def a_rename_project(self):
        self.qb.rename_project("Board %d" % self.rng.randrange(99))

    def a_add_job(self):
        if len(self.jobs()) < 4:
            pid = self.qb.add_job("Side %d" % self.rng.randrange(99), self.ref)
            p = self.qb.station.projects.get(pid) if pid else None
            if p is not None:                   # a camera job, as on the line
                V.write_recipe_keys(p.path, {"image_source": {
                    "mode": "camera", "paths": [], "folder": "", "camera": 0}})
                self.qb.open_application(self.qb.station.app_id)

    def a_remove_job(self):
        if len(self.jobs()) > 1:
            self.qb.remove_job(self.rng.choice(self.jobs()), confirm=False)

    def a_save(self):
        self.qb.save_all()

    def a_undo_redo(self):
        (self.qb.undo if self.rng.random() < 0.5 else self.qb.redo)()

    def a_counts(self):
        self.qb.reset_counts()

    def a_operator(self):
        if getattr(self.qb, "operator_mode", False):
            self.qb.exit_operator_mode()
        else:
            self.qb.enter_operator_mode("Monkey")

    def a_advanced(self):
        self.qb.set_advanced(not self.qb.advanced, save=False)

    def a_theme(self):
        self.qb.set_theme(self.rng.choice(["light", "dark"]))

    def a_reopen(self):
        self.qb.open_application(self.qb.station.app_id)

    def a_settings(self):
        dlg = self.qb.show_settings()
        pump(0.05)
        try:
            (dlg or self.qb._settings_dialog).close()
        except (AttributeError, RuntimeError):
            pass

    ACTIONS = ["a_open_editor", "a_close_editor", "a_pick_job", "a_picture_settings",
               "a_picture_change", "a_picture_change", "a_picture_end", "a_find",
               "a_find_close", "a_measure", "a_run", "a_mode", "a_rename", "a_rename_project",
               "a_add_job", "a_remove_job", "a_save", "a_undo_redo", "a_counts",
               "a_operator", "a_advanced", "a_theme", "a_reopen", "a_settings"]

    def step(self):
        name = self.rng.choice(self.ACTIONS)
        self.n += 1
        self.log.append(name)
        getattr(self, name)()
        pump(0.03)
        self.check(name)

    # ---------------------------------------------------------------- the rules
    def check(self, name):
        where = "after %d steps (%s)" % (self.n, " > ".join(self.log[-6:]))
        panels = []
        for ed in self.editors():
            try:
                side, w = ed.side.isVisible(), ed._side_panel
            except RuntimeError:
                continue
            if not ed.isVisible():
                continue
            assert side != (w is not None), "side column: Layers %s, tool %r %s" % (
                side, w, where)
            if isinstance(w, PictureSettingsPanel):
                panels.append(w)
                assert w._open, "a closed Picture settings still in the column " + where
            if ed._live is not None:
                assert isinstance(w, PictureSettingsPanel), "live picture left " + where
            elif LIVE in ed.display._records:
                assert False, "the Live camera picture stayed in the display " + where
            if ed._part_finder is not None:
                assert w is ed._part_finder, "the finder is open outside the column " + where
            if ed._armed != "measure_length":
                assert ed.display.canvas.mode != "draw_line", "still drawing lines " + where
        assert len(panels) <= 1, "%d Picture settings open %s" % (len(panels), where)
        for p in self.qb._closed_panels:
            assert p._cam is None and p._thread is None and not p._held, \
                "a closed Picture settings kept the camera or light " + where
        assert not self.qb.station.running or name == "a_run", "still running " + where
        if (not self.qb.advanced and not getattr(self.qb, "operator_mode", False)
                and self.qb._current_mode() == "build"):
            assert self.qb.jobsDock.isVisible(), "no jobs list in Build " + where


@pytest.mark.parametrize("seed", SEEDS)
def test_random_cross_use(qb, monkeypatch, tmp_path, seed):
    rng = random.Random(seed)
    line = Line()
    monkeypatch.setattr(V, "open_camera", lambda i: FakeCam(line))
    ref = str(tmp_path / "good.png")
    cv2.imwrite(ref, line.picture())
    # every question answered, as a person would -- at random
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: rng.choice(
        [QMessageBox.Yes, QMessageBox.No, QMessageBox.Save, QMessageBox.Discard,
         QMessageBox.Cancel])))
    for n in ("information", "warning", "critical"):
        monkeypatch.setattr(QMessageBox, n, staticmethod(lambda *a, **k: QMessageBox.Ok))
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(
        lambda *a, **k: ("Name %d" % rng.randrange(99), True)))
    monkeypatch.setattr(QInputDialog, "getItem", staticmethod(lambda *a, **k: (a[3][0], True)))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (ref, "")))
    monkeypatch.setattr(V.QuickBuild, "choose_reference_source", lambda self, title: "file")
    monkeypatch.setattr(V.QuickBuild, "_ask_image", lambda self, title: ref)
    # every Picture settings panel remembered, to check it let go when closed
    qb._closed_panels = []
    real_close = PictureSettingsPanel.close_panel

    def close_panel(self):
        real_close(self)
        qb._closed_panels.append(self)
    monkeypatch.setattr(PictureSettingsPanel, "close_panel", close_panel)
    errors = []
    old_hook = sys.excepthook
    sys.excepthook = lambda t, v, tb: errors.append("".join(
        traceback.format_exception(t, v, tb)))
    try:
        qb.new_application("Board", ref)
        qb.add_job("Back", ref)
        for j in qb.station.jobs:
            p = qb.station.projects[j["pid"]]
            V.write_recipe_keys(p.path, {"image_source": {"mode": "camera", "paths": [],
                                                          "folder": "", "camera": 0}})
        qb.open_application(qb.station.app_id)
        w = World(qb, rng, ref)
        for _ in range(STEPS):
            w.step()
            assert not errors, "raised %s:\n%s" % (" > ".join(w.log[-6:]), errors[0])
        # a short walk can miss a tool by chance: walk on until it has used each
        extra = 0
        while not (w.did["picture"] and w.did["live"] and w.did["finder"]
                   and w.did["runs"]) and extra < 2 * STEPS:
            w.step()
            extra += 1
            assert not errors, "raised %s: %s" % (" > ".join(w.log[-6:]), errors[0])
        print("seed %d: %s (+%d steps)" % (seed, w.did, extra))
        # the random walk really used the tools, not only clicked past them
        assert w.did["picture"] and w.did["live"] and w.did["finder"] and w.did["runs"], w.did
    finally:
        sys.excepthook = old_hook
        if getattr(qb, "operator_mode", False):
            qb.exit_operator_mode()
        for ed in list(qb._job_editors.values()):
            try:
                ed._side_panel is not None and ed.close_side_panel()
            except RuntimeError:
                pass
