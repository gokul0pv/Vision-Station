"""The glass look (Settings > General > Glass effect) and the layout fixes:
settings pages never wider than Settings, rows hidden with their hairline,
the command bar fitted to the window.

    python -m pytest tests/test_glass_and_layout.py -q
"""
import os
import shutil
import sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QSettings                        # noqa: E402
from PySide6.QtWidgets import QApplication, QLineEdit, QWidget   # noqa: E402

from vision_station.ui import glass, theme                  # noqa: E402
from vision_station.ui import main_window as V              # noqa: E402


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
    w.set_glass(False)
    w.dirty.clear()
    w.close()
    QApplication.processEvents()


def _pump(n=10):
    for _ in range(n):
        QApplication.processEvents()


# ---------------------------------------------------------------- glass
def test_glass_switches_the_look_and_is_kept(qb):
    qb.set_glass(False)
    plain = QApplication.instance().styleSheet()
    assert plain
    qb.set_glass(True)
    assert glass.enabled() and qb.glass_on()
    sheet = QApplication.instance().styleSheet()
    assert sheet != plain and "frosted glass" in sheet
    # code that paints keeps solid colours: only the stylesheet is see-through
    assert theme.color("bg").startswith("#")
    qb.set_glass(False)
    assert not glass.enabled() and QApplication.instance().styleSheet() == plain
    assert not qb.glass_on()


def test_no_live_glass_without_a_compositor(qb):
    """Offscreen (no compositor): the glass panels, never the live blur --
    and a window is never switched see-through after it was made."""
    qb.set_glass(True)
    assert not glass.live()
    assert not qb.property("_vsLive")


def test_the_glass_switch_is_in_settings_general(qb):
    from vision_station.ui.settings_dialog import SettingsDialog
    d = SettingsDialog(qb, qs=qb._settings(), qb=qb, page="general")
    assert not d.generalPage.glass.isChecked()
    d.generalPage.glass.setChecked(True)
    assert glass.enabled() and qb.glass_on()
    d.generalPage.glass.setChecked(False)
    assert not glass.enabled()
    d.close()


def test_glass_paints_the_window_without_error(qb):
    qb.set_glass(True)
    img = qb.grab()
    assert not img.isNull()


# ---------------------------------------------------------------- layout
def test_no_settings_page_is_wider_than_settings(qb):
    from vision_station.ui.settings_dialog import PAGES, SettingsDialog
    d = SettingsDialog(qb, qs=qb._settings(), qb=qb, page="general")
    d.resize(d.minimumWidth(), 700)
    d.show()
    _pump()
    for key, _t, _i in PAGES:
        page = d.show_page(key)
        _pump()
        need = page.widget().minimumSizeHint().width()
        assert need <= page.viewport().width(), \
            "%s needs %d px, has %d: cut off at the right" % (key, need,
                                                             page.viewport().width())
    d.close()


def test_a_hidden_row_takes_its_hairline_with_it(qapp):
    from vision_station.ui.design import FormGroup
    g = FormGroup("x")
    g.add_row("first", QLineEdit())
    hidden = QWidget()
    hidden.setVisible(False)
    wrap = g.add_widget(hidden)
    assert wrap.isHidden(), "an empty band was left for a hidden row"
    hidden.setVisible(True)
    assert not wrap.isHidden()


def test_a_fixed_width_field_gives_way(qapp):
    from vision_station.ui.design import FormGroup
    e = QLineEdit()
    e.setFixedWidth(300)
    g = FormGroup("x")
    g.add_row("Folder", e)
    assert e.minimumWidth() < 300 and e.maximumWidth() == 300
    g.widget.deleteLater()


def test_the_command_bar_keeps_settings_on_screen(qb):
    # measured in the application's own look (typeface and stylesheet), as
    # the station shows it: the window alone, unstyled, is narrower and
    # passed while the real bar pushed Settings off at 1000 px
    qb.set_glass(False)
    _pump(20)
    assert QApplication.instance().styleSheet()
    for w in (1400, 1000):
        qb.resize(w, 700)
        _pump(20)
        assert qb._bar_needs(qb.commandBar) <= qb.width(), "the bar overflows at %d" % w
