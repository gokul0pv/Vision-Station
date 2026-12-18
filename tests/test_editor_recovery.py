"""AI finder shutdown, recovery and GUI collection on private test jobs."""
import gc
import json
import threading
from pathlib import Path

from test_board_cycle import qapp, qb  # noqa: F401
from PySide6.QtWidgets import QMessageBox
from vision_station.core import editor_drafts, part_finder
from vision_station.ui.qt_gc import GuiCollector


def test_accepted_text_is_recoverable_before_save(qb, monkeypatch):
    pid = qb.station.jobs[0]["pid"]
    editor = qb.open_job_editor(pid)
    p = editor.project()
    original = Path(p.path).read_bytes()
    panel = editor.find_parts("text")
    panel._show(dict(parts=[dict(text="R15", score=.99, box=[20, 40, 60, 30], type=0)],
                     ms=10, device="CPU"))
    added = panel.add_checks()
    assert len(added) == 1
    assert Path(p.path).read_bytes() == original
    target = editor_drafts.path(qb.root, pid)
    assert json.loads(target.read_text())["spec"]["tools"][-1]["id"] == added[0]
    editor.close()
    # Restart with only the saved recipe and the on-disk draft.
    qb.dirty.clear()
    qb.reload_job(pid)
    qb._reset_history()
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.Cancel)
    assert qb.open_job_editor(pid) is None
    assert not qb.dirty and target.exists()
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.Yes)
    editor = qb.open_job_editor(pid)
    assert pid in qb.dirty and editor._tools()[-1]["id"] == added[0]
    qb.undo(pid)
    assert added[0] not in [t["id"] for t in json.loads(target.read_text())["spec"]["tools"]]
    qb.redo(pid)
    assert qb.save_job(pid)
    assert not target.exists()
    assert json.loads(Path(p.path).read_bytes())["tools"][-1]["id"] == added[0]


def test_discard_and_stale_recovery(qb, monkeypatch):
    pid = qb.station.jobs[0]["pid"]
    p = qb.station.projects[pid]
    p.spec["light_level"] = 39
    qb.mark_dirty(pid)
    target = editor_drafts.path(qb.root, pid)
    qb.discard_changes()
    assert not target.exists()
    p = qb.station.projects[pid]
    p.spec["light_level"] = 38
    qb.mark_dirty(pid)
    qb.dirty.clear()
    qb.reload_job(pid)
    p = qb.station.projects[pid]
    assert editor_drafts.read(qb.root, pid, p)
    original = target.read_bytes()
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.No)
    assert qb.open_job_editor(pid)
    assert not target.exists() and not qb.dirty
    target.write_bytes(original)
    recipe = Path(p.path)
    recipe.write_bytes(recipe.read_bytes() + b" ")
    assert editor_drafts.read(qb.root, pid, p) is None
    target.write_text("{")
    assert editor_drafts.read(qb.root, pid, p) is None


def test_escape_and_editor_close_cancel_search(qb, monkeypatch):
    editor = qb.open_job_editor(qb.station.jobs[0]["pid"])
    panel = editor.find_parts()
    panel.set_area([5, 5, 100, 100])
    box = panel._area_item
    panel.reject()
    assert box.scene() is None and box.on_change is None
    assert editor._part_finder is None
    panel = editor.find_parts()
    started, finish = threading.Event(), threading.Event()

    def find(*args, **kwargs):
        started.set()
        finish.wait(5)
        return {}

    monkeypatch.setattr(part_finder, "find_parts_turned", find)
    panel.find()
    job = panel._job
    try:
        assert started.wait(2)
        editor.close()
        assert job["cancelled"]
        assert panel._job is None
        assert not panel._timer.isActive() and not panel._refilter.isActive()
    finally:
        finish.set()


def test_gui_collector_sweeps_worker_cycles_on_gui_thread(qapp):
    enabled = gc.isenabled()
    collector = GuiCollector(qapp)
    seen = []

    class Cycle:
        def __init__(self):
            self.me = self

        def __del__(self):
            seen.append(threading.get_ident())

    try:
        assert not gc.isenabled()
        worker = threading.Thread(target=lambda: [Cycle() for _ in range(2000)])
        worker.start()
        worker.join()
        assert not seen
        collector._round = 59
        collector.collect()
        assert seen == [threading.get_ident()] * 2000
    finally:
        collector.stop()
        collector.deleteLater()
    assert gc.isenabled() == enabled
