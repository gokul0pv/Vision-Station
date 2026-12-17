"""12-17 cross tests: one tool in use, another started suddenly.

Picture settings and Find parts sit in the Job Editor's side column (no
windows over the picture); only one is open at a time, one Picture settings
in the whole program, and the camera and light are let go whatever closes
it -- another tool, another job, Run, a rename, another project, the editor
closing."""
import time

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox

from test_board_cycle import GOOD, qapp, qb  # noqa: F401
from test_end_to_end import FakeCam, Line

from vision_station.ui import main_window as V
from vision_station.ui.picture_settings import LIVE, PictureSettingsPanel


def pump(until=None, s=3.0):
    t0 = time.time()
    while time.time() - t0 < s:
        QApplication.processEvents()
        if until is not None and until():
            return True
        time.sleep(0.01)
    return until() if until is not None else True


@pytest.fixture
def two(qb, monkeypatch, tmp_path):
    """A project of two camera jobs on a fake line; cameras counted."""
    line = Line()
    cams = []

    def opener(i):
        c = FakeCam(line)
        cams.append(c)
        return c
    monkeypatch.setattr(V, "open_camera", opener)
    import cv2
    ref = str(tmp_path / "camera_good.png")
    cv2.imwrite(ref, line.picture())          # the camera's own size
    qb.new_application("Board", ref)
    qb.add_job("Back", ref)
    for j in qb.station.jobs:
        p = qb.station.projects[j["pid"]]
        V.write_recipe_keys(p.path, {"image_source": {"mode": "camera", "paths": [],
                                                      "folder": "", "camera": 0}})
    qb.open_application(qb.station.app_id)
    qb.t_line, qb.cams = line, cams
    return qb


def _live(ed):
    return pump(lambda: ed._live is not None and ed.display.current_record() == LIVE)


def _open_cams(qb):
    return [c for c in qb.cams if not c.stopped]


def test_picture_settings_is_a_side_panel_with_a_zoomable_live_picture(two):
    pid = two.station.jobs[0]["pid"]
    ed = two.open_job_editor(pid)
    panel = ed.picture_settings()
    assert isinstance(panel, PictureSettingsPanel)
    assert panel.parent() is ed.split and not ed.side.isVisible(), "not in the side column"
    assert panel.isWindow() is False
    assert _live(ed), "the live picture is not in the editor's display"
    # zoomed in, the next frames keep the zoom
    ed.display.canvas.zoom(3.0)
    z = ed.display.canvas.transform().m11()
    n = len(two.t_line.grabs)
    pump(lambda: len(two.t_line.grabs) > n + 2)
    assert abs(ed.display.canvas.transform().m11() - z) < 1e-6, "a new frame reset the zoom"
    assert ed.picture_settings() is panel, "a second panel opened"
    panel.close_panel()
    pump(lambda: ed.side.isVisible())
    assert ed.side.isVisible() and ed._side_panel is None
    assert LIVE not in ed.display._records
    assert not _open_cams(two), "the camera was not let go"


def test_find_parts_while_picture_settings_is_open_and_back(two, monkeypatch):
    pid = two.station.jobs[0]["pid"]
    ed = two.open_job_editor(pid)
    panel = ed.picture_settings()
    assert _live(ed)
    finder = ed.find_parts()                       # suddenly another tool
    assert finder is not None and ed._side_panel is finder
    assert not finder.isWindow() and finder.parent() is ed.split
    assert not panel._open and not _open_cams(two)
    assert LIVE not in ed.display._records and ed.display.current_record() == V.TEACH
    again = ed.picture_settings()                   # and back again
    assert isinstance(again, PictureSettingsPanel) and ed._side_panel is again
    assert ed._part_finder is None, "the finder stayed open behind it"
    assert _live(ed)
    again.close_panel()
    pump(lambda: ed.side.isVisible())
    assert ed.side.isVisible()


def test_escape_in_the_docked_finder_brings_layers_back(two):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    ed = two.open_job_editor(two.station.jobs[0]["pid"])
    finder = ed.find_parts()
    QTest.keyClick(finder, Qt.Key_Escape)
    assert pump(lambda: ed.side.isVisible())
    assert ed._side_panel is None and ed._part_finder is None


def test_unsaved_picture_settings_are_asked_about(two, monkeypatch):
    pid = two.station.jobs[0]["pid"]
    ed = two.open_job_editor(pid)
    panel = ed.picture_settings()
    assert _live(ed)
    panel.clear.setChecked(True)
    panel.sat.setValue(140)
    asked = []
    monkeypatch.setattr(QMessageBox, "question", staticmethod(
        lambda *a, **k: asked.append(a[2]) or QMessageBox.Cancel))
    assert ed.find_parts() is None, "Cancel did not keep the panel"
    assert ed._side_panel is panel and panel._open and asked
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Save))
    assert ed.find_parts() is not None
    p = two.station.projects[pid]
    assert p.spec["image_source"]["colour"]["saturation"] == 1.4, "not saved"
    assert two.station.sources[pid].colour["saturation"] == 1.4


def test_one_picture_settings_in_the_whole_program(two):
    a, b = (j["pid"] for j in two.station.jobs)
    ea = two.open_job_editor(a)
    pa = ea.picture_settings()
    assert _live(ea)
    eb = two.open_job_editor(b)                     # the other job, by the job picker
    pb = eb.picture_settings()
    assert pb is not None and not pa._open and ea._side_panel is None
    assert ea.side.isVisible() and LIVE not in ea.display._records
    assert len(_open_cams(two)) == 1
    pb.close_panel()


def test_run_while_picture_settings_is_open(two, monkeypatch):
    pid = two.station.jobs[0]["pid"]
    ed = two.open_job_editor(pid)
    panel = ed.picture_settings()
    assert _live(ed)
    resumed = []
    monkeypatch.setattr(panel, "_send_light", lambda: resumed.append(1))
    panel._held = True                              # as with the light under control
    two.run_once()
    assert pump(lambda: not two.station.running, 30)
    pump(s=0.3)
    assert resumed, "the panel's light level was not put back after the run"
    assert panel._open and ed._side_panel is panel
    panel._held = False
    panel.close_panel()


def test_rename_and_switch_job_while_picture_settings_is_open(two):
    a, b = (j["pid"] for j in two.station.jobs)
    ed = two.open_job_editor(a)
    panel = ed.picture_settings()
    assert _live(ed)
    two.rename_job(a, "Front")
    assert ed.jobPick.itemText(0) == "Front" and panel._open
    i = ed.jobPick.findData(b)
    ed.jobPick.setCurrentIndex(i)
    ed.jobPick.activated.emit(i)
    pump(s=0.2)
    assert two._job_editors.get(b) is not None
    assert panel._open, "switching tabs is not closing the tool"
    panel.close_panel()


def test_another_project_or_closing_the_editor_lets_the_camera_go(two):
    pid = two.station.jobs[0]["pid"]
    ed = two.open_job_editor(pid)
    panel = ed.picture_settings()
    assert _live(ed)
    ed.close()
    pump(s=0.3)
    assert not panel._open and not _open_cams(two), "closing the editor kept the camera"
    ed = two.open_job_editor(pid)
    panel = ed.picture_settings()
    assert _live(ed)
    two.open_application(two.station.app_id)          # the project opened again
    pump(s=0.3)
    assert not panel._open and not _open_cams(two)


def test_use_as_reference_from_the_panel(two):
    pid = two.station.jobs[0]["pid"]
    ed = two.open_job_editor(pid)
    panel = ed.picture_settings()
    assert _live(ed)
    panel.clear.setChecked(True)
    panel.sat.setValue(120)
    live = panel.picture()
    assert panel._use_as_reference()
    p = two.station.projects[pid]
    assert p.reference.shape == live.shape
    assert p.spec["image_source"]["colour"]["saturation"] == 1.2
    assert ed._side_panel is None and not _open_cams(two)


def test_the_ai_pictures_zoom_and_keep_the_place_between_them(qapp):
    cands = [dict(image=np.full((900, 1200, 3), 40 * i, np.uint8), level=30 + 5 * i,
                  exposure_ms=10.0, mean=0.1 * i, score=1 - 0.1 * i) for i in range(5)]
    dlg = V.ReferencePickerDialog(None, "Teach", cands)
    dlg.show()
    pump(s=0.2)
    c = dlg.preview.canvas
    c.zoom(4.0)
    z = c.transform().m11()
    dlg.strip.setCurrentRow(3)
    pump(s=0.1)
    assert c._img is cands[3]["image"]
    assert abs(c.transform().m11() - z) < 1e-6, "switching pictures lost the zoom"
    dlg.close()


def test_a_reference_of_another_size_saves_nothing(two, monkeypatch):
    pid = two.station.jobs[0]["pid"]
    ed = two.open_job_editor(pid)
    p = two.station.projects[pid]
    p.set_reference(np.zeros((100, 100, 3), np.uint8))    # drawn on another camera
    panel = ed.picture_settings()
    assert _live(ed)
    panel.clear.setChecked(True)
    warned = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: warned.append(1)))
    assert not panel._use_as_reference()
    assert warned and "colour" not in (p.spec.get("image_source") or {}),         "settings saved without their reference"
    assert panel._open
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Discard))
    assert ed.close_side_panel()
