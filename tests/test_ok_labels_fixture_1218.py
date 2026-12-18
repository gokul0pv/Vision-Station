"""Settings > Results > "OK labels on every check" (the Run View labels good
checks too, however many the job has) and the fixture check that cannot be
deleted (every other check follows it).

    python -m pytest tests/test_ok_labels_fixture_1218.py -q
"""
import os
import shutil
import sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QSettings                        # noqa: E402
from PySide6.QtWidgets import QApplication                  # noqa: E402

from vision_station.core import schema                      # noqa: E402
from vision_station.ui import main_window as V              # noqa: E402
from vision_station.ui import settings_dialog as S          # noqa: E402


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def qb(qapp, tmp_path, monkeypatch):
    shutil.copytree(os.path.join(HERE, "projects", "demo_led_panel"),
                    str(tmp_path / "projects" / "demo_led_panel"),
                    ignore=shutil.ignore_patterns("results", "dataset"))
    ini = str(tmp_path / "settings.ini")
    monkeypatch.setattr(V.QuickBuild, "_settings",
                        lambda self: QSettings(ini, QSettings.IniFormat))
    w = V.QuickBuild(str(tmp_path / "projects"))
    w.show()
    QApplication.processEvents()
    yield w
    w.dirty.clear()
    w.close()
    QApplication.processEvents()


def _pump(n=10):
    for _ in range(n):
        QApplication.processEvents()


# ---------------------------------------------------------------- OK labels
def test_ok_labels_default_off_and_kept(qb):
    assert S.RESULT_DEFAULTS["ok_tags"] is False
    d = S.SettingsDialog(qb, qs=qb._settings(), qb=qb, page="results")
    page = d.resultsPage
    assert page.values()["ok_tags"] is False
    page.okTags.setChecked(True)
    assert page.values()["ok_tags"] is True
    page.show_values(dict(S.RESULT_DEFAULTS, ok_tags=True))
    assert page.okTags.isChecked()
    d.close()


def test_run_view_labels_good_checks_when_asked():
    many = V.RUN_VIEW_ALL_TAGS + 1
    assert V.tags_only_failures(many, {}) is True             # as before
    assert V.tags_only_failures(many, {"ok_tags": False}) is True
    assert V.tags_only_failures(many, {"ok_tags": True}) is False
    assert V.tags_only_failures(V.RUN_VIEW_ALL_TAGS, {}) is False


def test_the_run_view_follows_the_setting(qb):
    qb.station.result_images.configure(dict(S.RESULT_DEFAULTS, ok_tags=True))
    assert qb._tags_only_failures(V.RUN_VIEW_ALL_TAGS + 5) is False
    qb.station.result_images.configure(dict(S.RESULT_DEFAULTS, ok_tags=False))
    assert qb._tags_only_failures(V.RUN_VIEW_ALL_TAGS + 5) is True


# ---------------------------------------------------------------- fixture
def test_only_the_jobs_fixture_is_fixed():
    tools = [{"id": "fixture", "type": "align"}, {"id": "a", "type": "presence"},
             {"id": "n", "type": "fixture_npoint"}, {"id": "b", "type": "ocr"}]
    # the first Locate check is the fixture; one added later can go
    assert schema.deletable(tools, ["fixture", "a", "n", "b"]) == ["a", "n", "b"]
    assert schema.deletable(tools, ["fixture"]) == []
    assert schema.deletable(tools, ["missing"]) == ["missing"]
    npoint_first = [{"id": "n", "type": "fixture_npoint"}, {"id": "x", "type": "align"}]
    assert schema.deletable(npoint_first, ["n", "x"]) == ["x"]
    assert schema.deletable([{"id": "a", "type": "presence"}], ["a"]) == ["a"]


def _fixture_id(je):
    return next(t["id"] for t in je._tools() if t["type"] == "align")


def test_job_editor_keeps_the_fixture(qb):
    je = qb.open_job_editor(qb.station.jobs[0]["pid"])
    fid = _fixture_id(je)
    other = next(t["id"] for t in je._tools() if t["type"] != "align")
    je.delete_tools([fid, other])
    _pump()
    ids = [t["id"] for t in je._tools()]
    assert fid in ids and other not in ids
    je.delete_tool(fid)
    _pump()
    assert fid in [t["id"] for t in je._tools()]
    assert "cannot be deleted" in je.statusBar().currentMessage()


def test_fixture_delete_key_and_menu_go_through_the_guard(qb):
    je = qb.open_job_editor(qb.station.jobs[0]["pid"])
    fid = _fixture_id(je)
    je.display.canvas.deleteRequested.emit([fid])
    _pump()
    assert fid in [t["id"] for t in je._tools()]
