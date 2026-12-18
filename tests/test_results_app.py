"""Vision Result, the result-only program: a package opened and run on the
line, jobs whose taught folder is not on this PC said to be "not set", and
their source changed there.

    python -m pytest tests/test_results_app.py -q
"""
import json
import os
import shutil
import sys
import time

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QSettings                        # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog     # noqa: E402

from vision_station.ui import main_window as V              # noqa: E402

GOOD = os.path.join(HERE, "projects", "demo_led_panel", "good.png")
BAD = os.path.join(HERE, "projects", "demo_led_panel", "bad.png")
DEMO = os.path.join(HERE, "projects", "demo_led_panel", "project.json")
CODE = "FIC24120418"


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def settings_ini(tmp_path, monkeypatch):
    ini = str(tmp_path / "settings.ini")
    monkeypatch.setattr(V.QuickBuild, "_settings", lambda self: QSettings(ini, QSettings.IniFormat))
    monkeypatch.setenv("VS_RESULT_HOME", str(tmp_path / "home"))
    return ini


def make_package(qapp, tmp_path, missing_last=True):
    """A 3-job application whose jobs read job folders; the last job's
    folder is a path from another PC."""
    from vision_station.core import package
    proj = tmp_path / "build"
    qb = V.QuickBuild(str(proj))
    qb.new_application("Panel", GOOD)
    qb.add_job("Bottom", GOOD)
    qb.add_job("Side", GOOD)
    tools = json.load(open(DEMO))["tools"]
    folders = []
    for i, j in enumerate(qb.station.jobs):
        p = qb.station.projects[j["pid"]]
        spec = json.load(open(p.path))
        spec["tools"] = tools
        f = tmp_path / "line" / ("Job %d" % (i + 1))
        if not (missing_last and i == len(qb.station.jobs) - 1):
            f.mkdir(parents=True)
            src = str(f)
        else:
            src = r"Q:\Elsewhere\Job %d" % (i + 1)
        folders.append(f)
        spec["image_source"] = {"mode": "folder", "folder": src, "consume": True, "camera": 0}
        json.dump(spec, open(p.path, "w"))
    app = qb.station.app_folder()
    qb.dirty.clear()
    qb.close()
    vsp = str(tmp_path / "panel.vsp")
    package.export_package(app, vsp)
    return vsp, folders


def settle(host, n=5):
    host.qb.station.wait(60)
    for _ in range(n):
        QApplication.processEvents()


# ---------------------------------------------------------------- the source
def test_a_source_not_on_this_pc_says_the_location_is_not_set(tmp_path):
    class P:
        spec, reference = {}, None
    src = V.ImageSource(P())
    src.use_folder(str(tmp_path / "gone"))
    assert src.location_problem().startswith("the exact job location is not set")
    assert src.grab() is None and "change the source and run again" in src.last_error
    src.use_folder(str(tmp_path))
    assert src.location_problem() == ""
    src.use_files([str(tmp_path / "a.png")])
    assert "a.png is not on this PC" in src.location_problem()
    src.use_reference()
    assert src.location_problem() == "", "Vision Station itself may run on the reference"
    src.reference_ok = False
    assert "no image source" in src.location_problem()


# ---------------------------------------------------------------- the program
def test_a_package_runs_a_board_and_a_job_not_set_says_so(qapp, tmp_path, settings_ini):
    from vision_station.core import barcode
    from vision_station.results_app.app import Host
    vsp, folders = make_package(qapp, tmp_path)
    barcode.save(QSettings(settings_ini, QSettings.IniFormat),
                 dict(barcode.DEFAULTS, enabled=True, prefix="FIC", length=11, auto_run=True,
                      one_job_at_a_time=True))
    host = Host(vsp)
    try:
        st = host.state()
        assert [j["state"] for j in st["jobs"]] == ["waiting", "waiting", "notset"]
        assert "Q:\\Elsewhere\\Job 3" in st["jobs"][2]["problem"]
        assert host.command("scan", CODE)["ok"]
        shutil.copy(GOOD, folders[0] / "a.png")
        host.qb._watch_job_folder()
        settle(host)
        shutil.copy(BAD, folders[1] / "b.png")
        host.qb._watch_job_folder()
        settle(host)
        st = host.state()
        assert [j["state"] for j in st["jobs"]] == ["pass", "fail", "notset"]
        assert st["loop"]["stage"] == "board" and st["loop"]["step"] == 1
        assert st["board"]["taken"] == 2 and st["show"]["tools"], "no checks shown"
        assert st["show"]["image"]["live"]
        assert host.picture(st["show"]["pid"])[:2] == b"\xff\xd8", "not a JPEG"
        # the third job cannot be taken: it is not set, and says so
        host.command("capture", "")
        settle(host)
        assert host.qb.cycle.taken == 2
        # Change source: a folder of this PC; kept in this package's copy
        here = tmp_path / "line" / "Job 3 here"
        here.mkdir()
        pid = st["jobs"][2]["pid"]
        from PySide6.QtWidgets import QMessageBox
        orig = QFileDialog.getExistingDirectory
        orig_q = QMessageBox.question
        QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: str(here))
        # "Should camera 0 save its picture in this folder?" - No: the line
        # puts the pictures there
        QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.No)
        try:
            assert host.command("source_folder", pid)["ok"]
        finally:
            QFileDialog.getExistingDirectory = orig
            QMessageBox.question = orig_q
        assert not host.qb.station.sources[pid].fed_by_camera()
        assert host.state()["jobs"][2]["state"] == "next"
        shutil.copy(GOOD, here / "c.png")
        host.qb._watch_job_folder()
        settle(host)
        st = host.state()
        assert host.qb.cycle is None and st["last_board"]["verdict"] == "FAIL"
        assert st["recent"][0]["code"] == CODE and st["counts"]["total"] == 3
        # the loop: the board done; its code still under the scanner is held
        assert st["loop"]["stage"] == "wait" and st["loop"]["step"] == 0
        host.qb.autoScanner.hold(CODE)
        host.qb._auto_held(CODE)
        st = host.state()
        assert st["loop"]["stage"] == "held" and st["loop"]["can_read_again"]
        assert host.command("rescan", "")["ok"]
        assert host.state()["loop"]["stage"] == "wait"
        # History: as Vision Station's, with each run's barcode
        hist = host.history(24)
        assert hist["total"] == 3 and len(hist["jobs"]) == 3
        assert all(r["barcode"] == CODE for r in hist["runs"]), hist["runs"]
        assert any(p["count"] for p in hist["pareto"]), "the rejecting check not listed"
        assert not list(here.iterdir()), "the picture was not taken from the job folder"
    finally:
        host.close()
    # opened again: the same copy, the source still changed
    host = Host(vsp)
    try:
        assert host.state()["jobs"][2]["problem"] == ""
    finally:
        host.close()


def test_the_hidden_window_never_saves_its_layout_over_vision_stations(
        qapp, tmp_path, settings_ini):
    from vision_station.results_app.app import Host
    vsp, _f = make_package(qapp, tmp_path, missing_last=False)
    QSettings(settings_ini, QSettings.IniFormat).remove("geometry")
    host = Host(vsp)
    host.close()
    assert QSettings(settings_ini, QSettings.IniFormat).value("geometry") is None


def test_without_barcodes_run_once_inspects_every_job(qapp, tmp_path, settings_ini):
    from vision_station.results_app.app import Host
    vsp, folders = make_package(qapp, tmp_path, missing_last=False)
    host = Host(vsp)
    try:
        for f in folders:
            shutil.copy(GOOD, f / "x.png")
        assert host.command("capture", "")["ok"]
        settle(host)
        st = host.state()
        assert all(j["state"] == "pass" for j in st["jobs"]), st["jobs"]
        assert len(st["recent"]) == 3 and st["counts"]["ok"] == 3
    finally:
        host.close()


def test_opening_another_package_switches_in_this_window(qapp, tmp_path, settings_ini):
    """12-11: the program used to start itself again and close -- the window
    closed and opened twice, and the new one could not open COM7 while the
    old one still held it. Now the old package is closed first, then the
    new one opened, in the same process."""
    from vision_station.results_app.app import Host, ResultWindow
    vsp, _f = make_package(qapp, tmp_path)
    closed = []

    class W:
        open_error = ""

        def load(self, path):
            self.host = Host(path)
    w = W()
    w.host = Host(vsp)
    first = w.host
    first.close = (lambda real=first.close: (closed.append(1), real())[1])
    assert ResultWindow.switch_package(w, vsp)
    assert closed == [1], "the old package let go of the devices before the new one opened"
    assert w.host is not first and w.host.qb.station.jobs
    w.host.close()


@pytest.mark.parametrize("dark", [True, False])
def test_the_window_opens_in_its_theme_not_white(qapp, settings_ini, monkeypatch, dark):
    """VisionResult.exe opened as a white window for half a second, then the
    page painted dark: the web view's own white, then the page's light theme
    until its first poll set the dark one."""
    from PySide6.QtCore import QUrlQuery
    from vision_station.ui import theme
    from vision_station.results_app.app import ResultWindow
    monkeypatch.setattr(theme, "is_dark", lambda: dark)
    w = ResultWindow(None)
    try:
        bg = w.view.page().backgroundColor().name().lower()
        from vision_station.ui import design
        assert bg == (design.DARK if dark else design.LIGHT)["bg"].lower(), bg
        q = QUrlQuery(w.view.url())
        assert q.queryItemValue("theme") == ("dark" if dark else "light")
    finally:
        w.close()
        w.deleteLater()
        qapp.processEvents()


def test_the_page_takes_its_theme_before_it_paints():
    """index.html sets data-theme from its address in <head>, before the
    stylesheet paints the body."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    html = open(os.path.join(here, "vision_station", "results_app", "web", "index.html"),
                encoding="utf-8").read()
    head = html[:html.index("</head>")]
    assert "dataset.theme" in head and head.index("dataset.theme") < head.index("app.css")


def test_preview_is_replaced_only_after_the_matching_jpeg_decodes(qapp, settings_ini, tmp_path):
    """Use the real WebChannel and Chromium decoder, including a failed delivery."""
    from vision_station.results_app.app import ResultWindow, Host
    vsp, _folders = make_package(qapp, tmp_path)
    w = ResultWindow(None)
    w.host = h = Host(vsp)
    w.show()

    def wait_for(script, timeout=10):
        end = time.monotonic() + timeout
        answers = []
        while time.monotonic() < end:
            w.view.page().runJavaScript(script, answers.append)
            for _ in range(10):
                qapp.processEvents()
                time.sleep(.005)
            if any(answers):
                return
        pytest.fail("Page did not reach %s (%s)" % (script, answers[-2:]))

    try:
        wait_for("!!shownKey && $('picture').naturalWidth > 0")
        wait_for("window.firstPhoto = $('picture'); window.firstKey = shownKey; true")
        pid = h.qb.station.jobs[1]["pid"]
        real = h.picture
        h.picture = lambda *a, **kw: b"broken"
        h.command("show", pid)
        wait_for("!!pending && pending.tries >= 2")
        wait_for("shownKey === firstKey && $('picture') === firstPhoto && firstPhoto.naturalWidth > 0")
        h.picture = real
        wait_for("shownKey === %s && $('picture') !== firstPhoto && $('picture').naturalWidth > 0"
                 % json.dumps(h.picture_key(pid)))
        assert not w.bridge.picture(pid, "stale-key")
        assert not w.bridge.detail(pid, "stale-key")
    finally:
        w.close()
        w.deleteLater()
        qapp.processEvents()
