"""12-17: rename a job or the project from where it is seen, Add job on the
command bar, Open project with Browse, clearer colour for the AI reference
image (one fixed transform per job, applied to every camera picture of that
job), and each job's own camera gain."""
import json
import os
import shutil

import numpy as np
import pytest

from test_board_cycle import GOOD, qapp, qb  # noqa: F401
from test_job_exposure import Thread, base, ticking

from vision_station.core import picture_colour as PC
from vision_station.ui import main_window as V  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402


# ---------------------------------------------------------------- the colour
def _dull(h=120, w=180):
    """A flat, greyish picture: a raw Bayer picture with no colour matrix."""
    x = np.linspace(0, 1, w, dtype=np.float32)
    img = np.zeros((h, w, 3), np.float32)
    img[:, :, 0] = 70 + 60 * x          # B
    img[:, :, 1] = 80 + 50 * x          # G
    img[:, :, 2] = 90 + 40 * x[::-1]    # R
    return img.astype(np.uint8)


def test_measure_and_apply_widen_the_levels_and_lift_the_colour():
    img = _dull()
    c = PC.measure(img)
    assert c["black"] > 0 and c["white"] < 255
    out = PC.apply(img, c)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert int(out.max()) - int(out.min()) > int(img.max()) - int(img.min()) + 40

    def chroma(a):
        a = a.astype(np.float32)
        return float((a.max(axis=2) - a.min(axis=2)).mean())
    assert chroma(out) > 1.3 * chroma(img), "the colour was not lifted"


def test_grey_stays_grey_and_none_changes_nothing():
    grey = np.full((10, 10, 3), 128, np.uint8)
    out = PC.apply(grey, {"black": 20, "white": 230, "saturation": 1.5})
    assert np.ptp(out.astype(int), axis=2).max() <= 1, "a grey part got a colour cast"
    img = _dull()
    assert PC.apply(img, None) is img
    assert PC.clean({"black": 0, "white": 255, "saturation": 1.0}) is None
    assert PC.clean("nonsense") is None


def test_levels_never_stretch_too_far():
    dark = np.full((50, 50, 3), 5, np.uint8)
    dark[:5, :5] = 60
    c = PC.measure(dark)
    assert c["white"] >= PC.MIN_WHITE and c["black"] <= PC.MAX_BLACK


# ---------------------------------------------------------------- the job's pictures
class _P:
    spec = {}
    reference = None


class _Cam:
    backend = "pylon"
    fresh_frames = 3

    def __init__(self):
        self.asked = []

    def is_alive(self):
        return True

    def frame_after(self, *a, **k):
        return _dull()

    def frame_at_exposure(self, ms, settle=3, timeout_s=3.0, **kw):
        self.asked.append((ms, kw.get("gain")))
        return _dull()


def test_a_job_with_colour_gets_it_on_every_camera_picture_and_keeps_it():
    from vision_station.ui.main_window import ImageSource
    c = PC.measure(_dull())
    p = _P()
    p.spec = {"image_source": {"mode": "camera", "camera": 0, "colour": c}}
    src = ImageSource.from_spec(p)
    assert src.colour == PC.clean(c)
    assert src.to_spec()["colour"] == PC.clean(c)
    src.camera = _Cam()
    got = src.grab()
    assert np.array_equal(got, PC.apply(_dull(), c))
    plain = ImageSource.from_spec(_P())
    assert plain.colour is None and "colour" not in plain.to_spec()


def test_a_job_with_its_own_gain_asks_the_camera_for_it():
    from vision_station.ui.main_window import ImageSource
    p = _P()
    p.spec = {"camera_exposure_ms": 20.0, "camera_gain": 6.0}
    src = ImageSource(p)
    src.mode, src.camera = "camera", _Cam()
    src.grab()
    assert src.camera.asked[-1] == (20.0, 6.0)
    p.spec = {}
    src.grab()
    assert src.camera.asked[-1] == (None, None)


class GainThread(Thread):
    def tick(self):
        with self._lock:
            if self._settings_dirty:
                self._settings_dirty = False
                self.applied.append((self.settings.exposure_ms, self.settings.gain_db))
                self._applied_gen, self._applied_seq = self._gen, self._seq
            self._seq += 1
            f = np.zeros((4, 4, 3), np.uint8)
            f[..., 0] = int(self.settings.exposure_ms)
            f[..., 1] = int(self.settings.gain_db)
            self._frame = f


def test_the_camera_takes_a_job_gain_and_gives_its_own_back():
    s = base(10)
    s.gain_db = 0.0
    t = GainThread(s)
    img = ticking(t, lambda: t.frame_at_exposure(None, gain=9.0))
    assert (img[0, 0, 0], img[0, 0, 1]) == (10, 9)
    assert t.base_settings.gain_db == 0.0, "the job's gain became the camera's setting"
    img = ticking(t, lambda: t.frame_at_exposure(25, gain=9.0))
    assert (img[0, 0, 0], img[0, 0, 1]) == (25, 9)
    img = ticking(t, lambda: t.frame_at_exposure(None))
    assert (img[0, 0, 0], img[0, 0, 1]) == (10, 0)


# ---------------------------------------------------------------- jobs and projects
def test_rename_a_job_and_the_project(qb):
    from vision_station.core import job as jobmod
    qb.new_application("Board", GOOD)
    qb.add_job("Top", GOOD)
    pid = qb.station.jobs[1]["pid"]
    ed = qb.open_job_editor(pid)
    qb.rename_job(pid, "Top side")
    assert qb.job_name(pid) == "Top side"
    assert "Top side" in ed.windowTitle()
    assert any(m["name"] == "Top side"
               for m in jobmod.Job(qb.station.app_folder()).spec["sides"])
    qb.rename_project("Board 2")
    with open(os.path.join(qb.station.app_folder(), "job.json"), encoding="utf-8") as f:
        assert json.load(f)["name"] == "Board 2"
    assert qb.windowTitle().startswith("Board 2")
    assert qb.station.app_id == "board", "the folder must keep its name"


def test_rename_a_single_model(qb):
    qb.open_application("demo_led_panel")
    qb.rename_job("demo_led_panel", "LED panel")
    p = qb.station.projects["demo_led_panel"]
    with open(p.path, encoding="utf-8") as f:
        assert json.load(f)["name"] == "LED panel"
    assert qb.job_name("demo_led_panel") == "LED panel"


def test_add_job_and_rename_are_on_screen(qb):
    assert qb.aAddJob.isVisible() or qb.commandBar.widgetForAction(qb.aAddJob) is not None
    assert qb.aAddJob.shortcut().toString() == "Ctrl+J"
    assert qb.jobAddBtn.text() == "Add job" and qb.jobRenameBtn.text() == "Rename"
    assert any(a.shortcut().toString() == "F2" for a in qb.jobs.actions())


def test_open_a_project_from_another_folder(qb, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    from vision_station.ui import open_project
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: QMessageBox.Ok))
    elsewhere = tmp_path / "usb" / "Customer A"
    elsewhere.mkdir(parents=True)
    shutil.copytree(os.path.join(qb.root, "demo_led_panel"), str(elsewhere / "led_copy"))
    folder = str(elsewhere / "led_copy")
    assert qb.open_project_folder(folder)
    assert os.path.normcase(qb.root) == os.path.normcase(str(elsewhere))
    assert qb.station.app_id == "led_copy" and qb.station.jobs
    assert os.path.normcase(qb.station.app_folder()) == os.path.normcase(folder)
    rec = open_project.recent(qb._settings())
    assert rec and os.path.normcase(rec[0]) == os.path.normcase(folder)
    assert not qb.open_project_folder(str(tmp_path))     # not a project


def test_the_open_project_window_lists_recent_folders_and_opens(qb, tmp_path):
    from PySide6.QtCore import Qt
    from vision_station.ui import open_project
    other = tmp_path / "other"
    shutil.copytree(os.path.join(qb.root, "demo_led_panel"), str(other / "x"))
    open_project.remember(qb._settings(), str(other / "x"))
    dlg = open_project.OpenProjectDialog(qb)
    kinds = [dlg.list.item(i).data(Qt.UserRole) for i in range(dlg.list.count())]
    assert ("id", "demo_led_panel") in [tuple(k) for k in kinds if k]
    assert ("folder", str(other / "x")) in [tuple(k) for k in kinds if k]
    dlg.close()


def test_the_ai_chooses_the_colour_lift_it_reads_best():
    img = _dull()

    reads = iter([(200, 400), (210, 430), (190, 400), (190, 380)])   # best at 1.2

    def judge(pic):
        parts, text = next(reads)
        return {"parts": parts, "text": text}
    params, rows = PC.choose(img, judge)
    assert params["saturation"] == 1.2 and len(rows) == len(PC.OPTIONS)
    # no AI: the measured default
    params, _ = PC.choose(img, lambda pic: {"parts": None, "text": None})
    assert params["saturation"] == PC.SATURATION


def test_the_ai_reference_image_gives_the_job_its_colour(qb, monkeypatch):
    from vision_station.core import light_tuning
    from test_job_exposure import _line_ai_reference
    from PySide6.QtWidgets import QDialog
    calls = []
    monkeypatch.setattr(PC, "choose", lambda img, judge, **k: (
        calls.append(img.shape) or ({"black": 0, "white": 250, "saturation": 1.2}, [])))
    _line, got = _line_ai_reference(qb, monkeypatch, lambda dlg: QDialog.Accepted)
    assert got and calls, "the AI did not choose the colour"
    assert got["colour"] == {"black": 0, "white": 250, "saturation": 1.2}


def test_within_the_ai_noise_the_stronger_colour_is_taken():
    # 12-17 live, the text read at each lift (parts alike): x1.35 is within
    # the AI's noise of x1.0, x1.2 and x1.5 are not
    reads = iter([(100, 227.2), (100, 211.5), (100, 218.2), (100, 211.8)])
    params, _ = PC.choose(_dull(), lambda pic: dict(zip(("parts", "text"), next(reads))))
    assert params["saturation"] == 1.35


def test_build_reaches_every_job(qb):
    """12-17 on the station: a project has Job 1 and Back; Build opened Job 1
    and, with the jobs list put away, Back could not be chosen."""
    from PySide6.QtWidgets import QApplication
    qb.new_application("Board", GOOD)
    qb.add_job("Back", GOOD)
    first, back = (j["pid"] for j in qb.station.jobs)
    qb.set_advanced(False, save=False)
    qb.jobsDock.hide()                       # as a saved layout left it
    qb.show_run_view()
    QApplication.processEvents()
    assert qb.build_current()
    QApplication.processEvents()
    assert qb.jobsDock.isVisible(), "the jobs list stayed away in Build"
    ed = qb._job_editors[first]
    assert [ed.jobPick.itemData(i) for i in range(ed.jobPick.count())] == [first, back]
    assert ed.jobPick.currentData() == first
    ed.jobPick.setCurrentIndex(1)
    ed.jobPick.activated.emit(1)
    QApplication.processEvents()
    other = qb._job_editors.get(back)
    assert other is not None and qb.mdi.activeSubWindow().widget() is other
    assert other.jobPick.currentData() == back
    qb.rename_job(back, "Back side")
    assert other.jobPick.itemText(1) == "Back side"


# ------------------------------------------------------------------ 12-17 the jobs popup
def _popup_project(qb):
    qb.new_application("Board", GOOD)
    qb.add_job("Back", GOOD)
    return [j["pid"] for j in qb.station.jobs]


def test_the_job_dropdown_opens_the_jobs_popup_with_pencil_and_bin(qb, monkeypatch):
    from vision_station.ui.jobs_popup import JobsPopup
    a, b = _popup_project(qb)
    ed = qb.open_job_editor(a)
    ed.jobPick.showPopup()
    pop = ed.jobPick.popup_widget
    assert isinstance(pop, JobsPopup) and pop.isVisible()
    assert set(pop.buttons) == {a, b}
    name, ren, rm = pop.buttons[b]
    assert name.text().startswith("Back") and ren.isEnabled() and rm.isEnabled()
    # rename in place
    ren.click()
    edit = pop.buttons[b][0]
    edit.setText("Rear")
    edit.returnPressed.emit()
    assert qb.job_name(b) == "Rear"
    import time
    t0 = time.time()
    while time.time() - t0 < 0.5 and ed.jobPick.itemText(ed.jobPick.findData(b)) != "Rear":
        QApplication.processEvents()
    assert ed.jobPick.itemText(ed.jobPick.findData(b)) == "Rear"
    # a click on a name opens that job
    pop.buttons[b][0].click()
    QApplication.processEvents()
    assert qb._job_editors.get(b) is not None and not pop.isVisible()


def test_delete_from_the_popup_and_the_last_job_stays(qb, monkeypatch):
    a, b = _popup_project(qb)
    pop = qb.jobs_popup()
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *x, **k: QMessageBox.Yes))
    assert pop.delete(b)
    assert [j["pid"] for j in qb.station.jobs] == [a]
    pop = qb.jobs_popup()
    assert not pop.buttons[a][2].isEnabled(), "the only job could be deleted"
    pop.close()


def test_add_from_the_popup_opens_the_new_job(qb, monkeypatch):
    a, b = _popup_project(qb)
    ed = qb.open_job_editor(a)
    monkeypatch.setattr(V.QuickBuild, "add_job", lambda self, *x, **k: b)
    ed.jobPick.showPopup()
    ed.jobPick.popup_widget.addBtn.click()
    QApplication.processEvents()
    assert qb._job_editors.get(b) is not None


def test_file_menu_has_one_jobs_entry(qb):
    _popup_project(qb)
    texts = [a.text() for m in qb._menus for a in m.actions()]
    assert any(t.startswith("Jobs...") for t in texts)
    assert "Add Job..." not in texts and not any(t.startswith("Rename Job") for t in texts)
    assert qb.enter_operator_mode("Op")
    assert qb.jobs_popup() is None
    assert qb.exit_operator_mode()
