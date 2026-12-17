"""The Qt Quick Inspect view inside the window (Task 21) and its keys
(Task 20): made only when it is on screen, gone before the window closes,
software rendering when Direct3D does not work, and the station's keys
working with the focus inside it."""
import os
import subprocess
import sys
import textwrap

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QSettings, Qt                         # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox          # noqa: E402

from test_board_cycle import CODE, GOOD, _settle, _three_jobs, qapp  # noqa: E402,F401
from qml_harness import pump                                      # noqa: E402
from vision_station.ui import main_window as V                    # noqa: E402


@pytest.fixture
def quick_qb(qapp, tmp_path, monkeypatch):
    import shutil
    shutil.copytree(os.path.join(HERE, "projects", "demo_led_panel"),
                    str(tmp_path / "projects" / "demo_led_panel"),
                    ignore=shutil.ignore_patterns("results", "dataset"))
    ini = str(tmp_path / "settings.ini")
    monkeypatch.setenv("VS_INSPECT_QUICK", "1")
    monkeypatch.setattr(V.QuickBuild, "_settings",
                        lambda self: QSettings(ini, QSettings.IniFormat))
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes))
    w = V.QuickBuild(str(tmp_path / "projects"))
    yield w
    w.dirty.clear()
    w.cycle = w.last_cycle = None
    w.close()
    QApplication.processEvents()


def test_quick_view_is_made_on_first_show_only(quick_qb, tmp_path):
    qb = quick_qb
    _three_jobs(qb, tmp_path)                 # hidden, as Vision Result keeps it
    assert qb.barcode_scanned(CODE)
    _settle(qb)
    for _ in range(2):
        qb.capture_next()
        _settle(qb)
    assert qb._inspect_view is None
    qb.show()
    qb.show_run_view()
    pump(0.5)
    assert qb._inspect_view is not None
    assert qb._inspect_view.errors() == []
    assert qb.inspect_model.state in ("accept", "reject")


def test_the_view_is_deleted_when_the_window_closes(quick_qb, tmp_path):
    import shiboken6
    qb = quick_qb
    _three_jobs(qb, tmp_path)
    qb.show()
    pump(0.5)
    v = qb._inspect_view
    assert v is not None
    qb.close()
    pump(0.1)
    assert qb._inspect_view is None and not shiboken6.isValid(v)


def test_software_backend_when_d3d11_fails(qapp, monkeypatch):
    from vision_station.ui.inspect import backend
    from PySide6.QtQuick import QQuickWindow, QSGRendererInterface
    monkeypatch.setattr(backend, "probe", lambda timeout=25: False)
    monkeypatch.setenv("QT_QPA_PLATFORM", "windows")          # not offscreen: it asks
    store = {}
    s = type("S", (), {"value": lambda self, k, d="": store.get(k, d),
                       "setValue": lambda self, k, v: store.__setitem__(k, v)})()
    assert backend.choose(s) == "software"
    assert store[backend.KEY] == "software"
    assert QQuickWindow.sceneGraphBackend() == "software"     # graphicsApi() reports the RHI API
    assert backend.choose(s) == "software"                     # remembered, not asked again


def _press(view, key, mods=Qt.NoModifier):
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtCore import QEvent
    e = QKeyEvent(QEvent.KeyPress, key, mods)
    e.ignore()
    view.keyPressEvent(e)
    return e.isAccepted()


def test_f5_f6_ctrlz_esc_work_with_focus_in_quick(quick_qb, tmp_path, monkeypatch):
    qb = quick_qb
    _three_jobs(qb, tmp_path)
    qb.show()
    pump(0.5)
    v = qb._inspect_view
    assert v is not None
    calls = []
    for name in ("capture_next", "undo_last_job", "cancel_board", "scan_now", "_mode_chosen"):
        monkeypatch.setattr(qb, name, lambda *a, n=name, **k: calls.append(n))
    assert qb.barcode_scanned(CODE)
    _settle(qb)
    calls.clear()                             # the scan itself captures the first side
    assert _press(v, Qt.Key_F5)
    assert _press(v, Qt.Key_Z, Qt.ControlModifier)
    assert _press(v, Qt.Key_Escape)
    assert _press(v, Qt.Key_F6)
    assert calls == ["capture_next", "undo_last_job", "cancel_board", "scan_now"], calls
    # any other key: the window's action with that shortcut (Ctrl+2: Build)
    hit = [a for a in qb.findChildren(__import__("PySide6.QtGui", fromlist=["QAction"]).QAction)
           if any(s.toString() == "Ctrl+2" for s in a.shortcuts())]
    assert hit
    fired = []
    hit[0].triggered.connect(lambda *_: fired.append(1))
    _press(v, Qt.Key_2, Qt.ControlModifier)            # Qt passes it on to the window
    assert fired


def test_closing_during_an_inspection_exits_cleanly(tmp_path):
    """Review Focus 3: the window closed while a side is being inspected ->
    exit code 0 and no engine child left running."""
    code = textwrap.dedent('''
        import os, shutil, sys, time
        sys.path.insert(0, %(here)r); sys.path.insert(0, %(tests)r)
        os.environ["VS_INSPECT_QUICK"] = "1"
        from PySide6.QtCore import QSettings
        from PySide6.QtWidgets import QApplication
        app = QApplication([])
        from vision_station.ui import main_window as V
        tmp = %(tmp)r
        shutil.copytree(os.path.join(%(here)r, "projects", "demo_led_panel"),
                        os.path.join(tmp, "projects", "demo_led_panel"),
                        ignore=shutil.ignore_patterns("results", "dataset"))
        V.QuickBuild._settings = lambda self: QSettings(os.path.join(tmp, "s.ini"), QSettings.IniFormat)
        w = V.QuickBuild(os.path.join(tmp, "projects"))
        w.show()
        t0 = time.time()
        while time.time() - t0 < 1.0:
            app.processEvents(); time.sleep(0.01)
        assert w._inspect_view is not None
        w.run_once()
        app.processEvents()
        w.dirty.clear()
        w.close()
        app.processEvents()
        import multiprocessing
        left = multiprocessing.active_children()
        print("children", len(left))
        sys.exit(0 if not left else 3)
    ''') % {"here": HERE, "tests": os.path.join(HERE, "tests"), "tmp": str(tmp_path)}
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", VS_INSPECT_QUICK="1")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       timeout=180, env=env, cwd=HERE)
    assert r.returncode == 0, (r.returncode, r.stdout[-800:], r.stderr[-1500:])
    assert "children 0" in r.stdout


def test_the_view_fills_the_run_view(quick_qb, tmp_path):
    """Added to a page already on screen, it kept its first size in a corner."""
    qb = quick_qb
    _three_jobs(qb, tmp_path)
    qb.resize(1500, 950)
    qb.show()
    pump(0.6)
    c, holder = qb._inspect_container, qb._inspectHolder
    assert c is not None and c.isVisible()
    assert abs(c.width() - holder.width()) <= 2 and abs(c.height() - holder.height()) <= 2
    qb.resize(1300, 800)
    pump(0.3)
    assert abs(c.width() - holder.width()) <= 2
