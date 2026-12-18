"""12-17: a change of appearance reaches every page and every icon.

The Run View (Qt Quick) stayed white after switching to dark; buttons that
were not actions kept icons in the old ink (dark on dark: invisible); and
"Use Windows setting" did not follow Windows while running.

    python -m pytest tests/test_theme_switch_1217.py -q
"""
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import (QAbstractButton, QApplication, QLabel,  # noqa: E402
                               QListWidget, QTreeWidget, QTreeWidgetItemIterator)

from test_board_cycle import GOOD, qapp, qb  # noqa: E402,F401
from test_inspect_embed import quick_qb      # noqa: E402,F401
from qml_harness import pump                 # noqa: E402
from vision_station.ui import icons, theme   # noqa: E402


def _stale_icons():
    """Icons drawn in a theme's ink that is no longer the theme's."""
    out = []

    def chk(ic, where):
        k = icons.name_of(ic)
        if k and icons.icon(k[0], on=k[1]).cacheKey() != ic.cacheKey():
            out.append((where, k[0]))
    for w in QApplication.allWidgets():
        spec = w.property("vsIconLabel") if isinstance(w, QLabel) else None
        if spec:
            want = w.pixmap().toImage()
            icons._paint_label(w)
            if w.pixmap().toImage() != want:
                out.append(("label", spec[0]))
        if isinstance(w, QAbstractButton):
            chk(w.icon(), "%s '%s'" % (type(w).__name__, w.text()))
        for a in w.actions():
            chk(a.icon(), "action '%s'" % a.text())
        if isinstance(w, QListWidget):
            for i in range(w.count()):
                chk(w.item(i).icon(), "item '%s'" % w.item(i).text())
        if isinstance(w, QTreeWidget):
            it = QTreeWidgetItemIterator(w)
            while it.value():
                chk(it.value().icon(0), "item '%s'" % it.value().text(0))
                it += 1
    return out


def test_every_button_icon_is_redrawn_in_the_new_ink(qb):
    qb.new_application("Board", GOOD)
    qb.set_theme("light")
    qb.open_job_editor(qb.station.jobs[0]["pid"])
    qb.show_history()
    qb.show_run_view()
    QApplication.processEvents()
    qb.set_theme("dark")
    QApplication.processEvents()
    assert _stale_icons() == []
    qb.set_theme("light")
    QApplication.processEvents()
    assert _stale_icons() == []


def test_settings_every_page_and_the_simple_view_follow_the_theme(qb):
    """Switched from Settings > General, as an operator does: the Settings
    sidebar, every page's buttons and the simple view's labels too."""
    qb.new_application("Board", GOOD)
    qb.set_theme("light")
    qb.show_settings("general")
    QApplication.processEvents()
    dlg = qb._settings_dialog
    for key in dlg._pages:
        dlg.show_page(key)
        QApplication.processEvents()
    pid = qb.station.jobs[0]["pid"]
    qb.open_job_editor(pid)
    ed = qb._job_editors[pid]
    ed.set_simple(not ed.simple)            # both editor faces built
    ed.set_simple(not ed.simple)
    QApplication.processEvents()
    for mode in ("dark", "light", "dark"):
        dlg.generalPage.appearance.setCurrentIndex(dlg.generalPage.appearance.findData(mode))
        QApplication.processEvents()
        assert theme.mode() == mode
        assert _stale_icons() == [], mode
    side = dlg.sidebar
    for i in range(side.count()):
        k = icons.name_of(side.item(i).icon())
        assert k and icons.icon(k[0]).cacheKey() == side.item(i).icon().cacheKey()
    dlg.close()


def test_the_run_view_follows_the_theme(quick_qb):
    qb = quick_qb
    qb.set_theme("light")
    qb.show()
    qb.show_run_view()
    pump(0.5)
    v = qb._inspect_view
    assert v is not None
    assert v.rootContext().contextProperty("T")["dark"] is False
    qb.set_theme("dark")
    pump(0.2)
    assert v.rootContext().contextProperty("T")["dark"] is True, "Run View stayed light"
    qb.set_theme("light")
    pump(0.2)
    assert v.rootContext().contextProperty("T")["dark"] is False


def test_windows_setting_is_followed_while_running(qb, monkeypatch):
    qb.set_theme("system")
    monkeypatch.setattr(theme, "system_prefers_dark", lambda: True)
    qb.system_scheme_changed()
    assert theme.is_dark()
    monkeypatch.setattr(theme, "system_prefers_dark", lambda: False)
    qb.system_scheme_changed()
    assert not theme.is_dark()
    # a mode chosen by hand is kept whatever Windows does
    qb.set_theme("dark")
    qb.system_scheme_changed()
    assert theme.is_dark()
