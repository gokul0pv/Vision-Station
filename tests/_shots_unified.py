"""Scratch (not collected): every screen in the Line console look, light and
dark, on the real Windows platform with a private settings file (never the
user's: COM7 light). Plan 2026-12-17 Task 6.

    set QT_QPA_PLATFORM=windows & set VS_INSPECT_QUICK=1
    python -m pytest tests/_shots_unified.py -q -s
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from PySide6.QtWidgets import QApplication                       # noqa: E402
from test_board_cycle import _settle, qapp, qb                    # noqa: E402,F401
from test_inspect_qml import _reject                               # noqa: E402
from test_results_app import make_package, settings_ini           # noqa: E402,F401

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "build", "unified")
os.makedirs(OUT, exist_ok=True)


def pump(s=0.6):
    end = time.time() + s
    while time.time() < end:
        QApplication.processEvents()
        time.sleep(0.02)


def save(widget, name):
    pump()
    widget.grab().save(os.path.join(OUT, name + ".png"))


def test_station(qb, tmp_path):
    _reject(qb, tmp_path)
    qb.resize(1600, 950)
    for mode in ("dark", "light"):
        qb.set_theme(mode)
        qb.show_run_view()
        pump(1.0)
        qb._ensure_inspect()
        pump(1.2)
        v = qb._inspect_view
        if v is not None:
            v.grabWindow().save(os.path.join(OUT, "run_quick_%s.png" % mode))
        save(qb, "run_window_%s" % mode)
        qb.show_history()
        save(qb, "history_%s" % mode)
        qb.open_job_editor(qb.station.jobs[0]["pid"])
        save(qb, "build_%s" % mode)
        qb.show_settings("light")
        dlg = qb._settings_dialog
        dlg.resize(1000, 720)
        for page in ("general", "light", "results"):
            dlg.show_page(page)
            save(dlg, "settings_%s_%s" % (page, mode))
        dlg.close()
        qb.show_run_view()


def test_vision_result(qapp, settings_ini, tmp_path):
    from vision_station.results_app.app import ResultWindow
    from vision_station.ui import theme
    vsp = make_package(qapp, tmp_path)[0]
    for mode in ("dark", "light"):
        theme.apply(qapp, mode)
        w = ResultWindow(vsp)
        w.resize(1600, 950)
        w.show()
        pump(4.0)
        save(w, "result_%s" % mode)
        w.host.close() if w.host else None
        w.close()
        pump(0.3)
