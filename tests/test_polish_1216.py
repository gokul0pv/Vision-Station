"""2026-12-16: the Add a check picker flashed a small empty window per check
card before it opened; the start-up splash had its logo, name and status
line out of line with each other."""
import os

from PySide6.QtCore import QEvent, QObject
from PySide6.QtWidgets import QApplication


def _app():
    return QApplication.instance() or QApplication([])


class _Windows(QObject):
    def __init__(self):
        super().__init__()
        self.shown = []

    def eventFilter(self, o, e):
        if e.type() == QEvent.Show and getattr(o, "isWindow", None) and o.isWindow():
            self.shown.append(type(o).__name__)
        return False


def test_the_check_picker_opens_no_window_per_card():
    app = _app()
    from vision_station.ui import simple_view as simple
    f = _Windows()
    app.installEventFilter(f)
    try:
        dlg = simple.CheckPicker(None)
        dlg.show()
        app.processEvents()
        dlg.search.setText("count")          # filtering shows cards again
        dlg.search.setText("")
        app.processEvents()
    finally:
        app.removeEventFilter(f)
    assert f.shown == ["CheckPicker"], f.shown
    assert all(not k.isWindow() for k in dlg.visible_cards())
    dlg.close()


def test_the_splash_lines_up_logo_name_and_status():
    app = _app()
    from vision_station.ui import icons, main_window as V
    sp = V.show_splash(app, "Vision Station", icons.app_icon())
    try:
        r = sp.layout_rects
        logo, title, sub, steps = r["logo"], r["title"], r["subtitle"], r["steps"]
        assert abs(title.left() - sub.left()) < 0.5, "name and its line start together"
        assert title.left() >= logo.right() + 12
        block = title.united(sub)
        assert abs(block.center().y() - logo.center().y()) <= 4, "name block centred on the logo"
        assert steps.left() == logo.left(), "the steps start under the logo"
        assert steps.right() <= sp.width() - 24, "the steps fit with a margin"
        assert sp.current == 0 and sp.steps == V.SPLASH_STEPS
        sp.step(1, "networks")
        assert sp.current == 1 and 1 / 3.0 < sp.frac < 2 / 3.0
        on_wait = V.warm_progress(sp)
        on_wait(60.0)
        assert sp.frac < 2 / 3.0, "the line never claims the networks are done"
        sp.say("Getting the inspection networks ready...")
        assert sp.message() == "Getting the inspection networks ready..."
    finally:
        sp.close()


def test_the_note_over_the_picture_is_not_typewriter_text():
    """The "Drag on the picture where the ... check goes" note was set in
    the monospace style meant for number readouts."""
    app = _app()
    from vision_station.ui import design
    from vision_station.ui.display import VisionDisplay
    from vision_station.ui.main_window import apply_theme
    apply_theme(app)
    d = VisionDisplay()
    d.resize(800, 600)
    d.show()
    d.set_note("Drag on the picture where the Part present check goes.", ("Cancel", lambda: None))
    app.processEvents()
    d.noteText.ensurePolished()
    fam = d.noteText.fontInfo().family()
    assert fam not in design.MONO_FONTS, fam
    d.close()


def test_the_run_view_fills_the_window_when_it_first_opens(tmp_path, monkeypatch):
    """Opened, the Run View sometimes sat in a 640 x 480 corner of the
    window until something resized it: the one resize at the first show
    came while it did not count as visible yet, and was skipped."""
    import shutil
    import subprocess
    import sys
    from PySide6.QtCore import QSettings
    app = _app()
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if app.platformName() == "offscreen" and sys.platform == "win32":
        # the offscreen platform resizes once more after the show, which hid
        # the bug: checked on the Windows platform, in a process of its own
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                            __file__ + "::test_the_run_view_fills_the_window_when_it_first_opens"],
                           cwd=here, capture_output=True, text=True, timeout=180,
                           env=dict(os.environ, QT_QPA_PLATFORM="windows"))
        assert r.returncode == 0, r.stdout[-1500:]
        return
    from vision_station.ui import main_window as V
    shutil.copytree(os.path.join(here, "projects", "demo_led_panel"),
                    str(tmp_path / "projects" / "demo_led_panel"),
                    ignore=shutil.ignore_patterns("results", "dataset"))
    ini = str(tmp_path / "s.ini")
    monkeypatch.setattr(V.QuickBuild, "_settings", lambda self: QSettings(ini, QSettings.IniFormat))
    w = V.QuickBuild(str(tmp_path / "projects"))
    try:
        w.resize(1500, 900)
        w.show()
        for _ in range(20):
            app.processEvents()
        assert w.runSub.geometry() == w.mdi.viewport().rect(), (
            w.runSub.geometry().getRect(), w.mdi.viewport().rect().getRect())
    finally:
        w.dirty.clear()
        w.close()
        app.processEvents()
