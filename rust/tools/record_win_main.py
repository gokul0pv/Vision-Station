"""Records what Vision Station's main window shows, for crates/vs-win-main/tests.

    timeout 300 .check/qt/bin/python tools/record_win_main.py <Python app's folder> <out folder> pictures|cases|bar [seed] [how many]

pictures: the real window, offscreen, as PNGs to look at beside our own.
cases: the Inspect view's words and rows of made-up stations, the places its
QML works out, and every menu and button of the window in several states.
bar: how much of the command bar its window leaves out, by width."""
import json
import os
import random
import re
import shutil
import sys
import tempfile

os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["VS_ENGINE"] = "thread"
os.environ["QT_QUICK_BACKEND"] = "software"
SRC, OUT, PART = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), sys.argv[3]
SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 1223
MANY = int(sys.argv[5]) if len(sys.argv) > 5 else 0
os.environ["VS_INSPECT_QUICK"] = "1" if PART == "pictures" else "0"
sys.path.insert(0, SRC)
sys.dont_write_bytecode = True
os.makedirs(OUT, exist_ok=True)

from PySide6.QtCore import QRectF, QSettings  # noqa: E402
from PySide6.QtGui import QFontDatabase, QImage, QPainter  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QInputDialog, QMenu, QMessageBox  # noqa: E402

import faulthandler  # noqa: E402
faulthandler.dump_traceback_later(240, exit=True)       # never hold a place: say where it stands, and go


class Menu(QMenu):
    """Nobody is here to click: a menu's rows are kept, it does not open."""
    opened = []

    def exec(self, *a):
        Menu.opened.append(self)


def nobody(what):
    def ask(*a, **k):
        raise RuntimeError("%s would wait for a person: %r" % (what, a[1:4]))
    return ask


for cls, names in ((QDialog, ("exec",)), (QMessageBox, ("exec",)), (QInputDialog, ("exec", "getText", "getItem", "getInt", "getDouble")),
                   (QFileDialog, ("exec", "getOpenFileName", "getSaveFileName", "getExistingDirectory", "getOpenFileNames"))):
    for n in names:
        setattr(cls, n, nobody("%s.%s" % (cls.__name__, n)) if n == "exec" else staticmethod(nobody("%s.%s" % (cls.__name__, n))))
for n in ("information", "warning", "critical"):
    setattr(QMessageBox, n, staticmethod(lambda *a, **k: print("[box]", a[1:3]) or QMessageBox.Ok))
app = QApplication([])
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, ".check", "nocamera"))
import nocamera  # noqa: E402,F401  the Mac's own camera stays off
for f in ("Regular", "Medium", "SemiBold", "Bold"):
    QFontDatabase.addApplicationFont(os.path.join(HERE, "crates", "vs-ui", "assets", "fonts", "Inter-%s.ttf" % f))
from vision_station.core import part_library  # noqa: E402
from vision_station.hardware import auto_scanner  # noqa: E402
from vision_station.ui import main_window as V  # noqa: E402

TMP = tempfile.mkdtemp(prefix="win-main-")
part_library.FOLDER = os.path.join(TMP, "parts")
auto_scanner.list_ports = lambda: []                              # a reader that looks and finds none
V.QMenu = Menu
QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)
INI = os.path.join(TMP, "settings.ini")
V.QuickBuild._settings = lambda self: QSettings(INI, QSettings.IniFormat)
DEMO = os.path.join(SRC, "projects", "demo_led_panel")
GOOD, BAD = os.path.join(DEMO, "good.png"), os.path.join(DEMO, "bad.png")


def pump(s=0.3):
    import time
    t0 = time.time()
    while time.time() - t0 < s:
        app.processEvents()
        time.sleep(0.005)


def window(name, demo=True, mode="light"):
    root = os.path.join(TMP, name)
    os.makedirs(root, exist_ok=True)
    if demo:
        shutil.copytree(DEMO, os.path.join(root, "demo_led_panel"), ignore=shutil.ignore_patterns("results", "dataset"))
    if os.path.exists(INI):
        os.remove(INI)
    V.apply_theme(app, mode, QSettings(INI, QSettings.IniFormat))
    w = V.QuickBuild(root)
    w.resize(1400, 880)
    return w


def settle(w):
    w.station.wait(60)
    pump(0.1)


def shot(w, name):
    pump(0.5)
    img = w.grab().toImage().convertToFormat(QImage.Format_RGB32)
    v = getattr(w, "_inspect_view", None)
    if v is not None and w._inspect_container.isVisible():
        p = QPainter(img)
        p.drawImage(w._inspect_container.mapTo(w, w._inspect_container.rect().topLeft()), v.grabWindow())
        p.end()
    img.save(os.path.join(OUT, name + ".png"))


def three(w):
    """Three jobs, the demo's own checks on two of them; the second fails."""
    w.new_application("Board", GOOD)
    w.add_job("Top", GOOD)
    w.add_job("Bottom", GOOD)
    spec = json.load(open(os.path.join(DEMO, "project.json"), encoding="utf-8"))
    for j in w.station.jobs[:2]:
        p = w.station.projects[j["pid"]]
        p.spec["tools"] = spec["tools"]
        p.save(p.spec)
        w.reload_job(j["pid"])
    pids = [j["pid"] for j in w.station.jobs]
    for pid, pic in zip(pids, (GOOD, BAD, GOOD)):
        w.station.sources[pid].use_files([pic])
    return pids


def pictures():
    for mode in ("light", "dark"):
        w = window("empty_" + mode, False, mode)
        w.show()
        w.runStack.setCurrentIndex(0)
        shot(w, "welcome-" + mode)
        w.close()
        w = window("demo_" + mode, True, mode)
        w.show()
        three(w)
        shot(w, "ready-" + mode)
        w.run_once()
        settle(w)
        shot(w, "reject-" + mode)
        w.set_advanced(True)
        shot(w, "advanced-" + mode)
        w.set_advanced(False)
        w.runStack.setCurrentIndex(0)
        shot(w, "tiles-" + mode)
        w.apply_barcode({"enabled": True, "prefix": "FIC", "length": 11, "auto_run": True, "one_job_at_a_time": True})
        w.barcode_scanned("FIC12345678")
        settle(w)
        shot(w, "tiles-board-" + mode)
        w.runStack.setCurrentIndex(1)
        shot(w, "board-" + mode)
        w.resize(1000, 640)
        shot(w, "narrow-" + mode)
        w.resize(1400, 880)
        pump(0.3)
        w.cancel_board(ask=False)
        p = w.jobs_popup()
        pump(0.2)
        p.grab().save(os.path.join(OUT, "jobs-popup-%s.png" % mode))
        p.close()
        h = w.show_history()
        pump(0.2)
        h.grab().save(os.path.join(OUT, "history-%s.png" % mode))
        from vision_station.ui.live_test import LiveTestDialog
        from vision_station.ui.open_project import OpenProjectDialog
        d = OpenProjectDialog(w)
        d.show()
        pump(0.2)
        d.grab().save(os.path.join(OUT, "open-%s.png" % mode))
        d.close()
        d = LiveTestDialog(w, "Top", lambda: None, lambda i: None, V.records_for)
        d.show()
        d.show_result(w.station.last[w.station.jobs[1]["pid"]], 0.7)
        pump(0.3)
        d.grab().save(os.path.join(OUT, "live-%s.png" % mode))
        d._stop.set()
        d.hide()
        w.dirty.clear()
        w.cycle = w.last_cycle = None
        w.close()


# ---------------------------------------------------------------- made-up stations
def box(r):
    return [r.x(), r.y(), r.width(), r.height()] if not r.isEmpty() else None


def made_up(rnd, many):
    """One model through many states of a station, as the window goes through
    them: what it was given and every word and row it then shows."""
    from types import SimpleNamespace as N
    from vision_station.core.board_cycle import BoardCycle
    from vision_station.ui.inspect import models
    kinds = [("led_row", "count_blob"), ("led_colours", "color_classify"), ("match_a", "match"), ("lot_code", "ocv"),
             ("surface_top", "defect_diff"), ("body_width", "measure_length")]
    says = ["score 0.42 below 0.65", "score -0.1 below 0.5", "defects 5 above 2", "width 12.75 above 12.5", "found 3, expected 4", "",
            "no text reader installed - put it in", "read 'AB12', expected 'AB34'", "match 7 below 10 px", "area 0 above 0"]
    out = []
    for _ in range(many):
        n = rnd.choice((0, 1, 1, 2, 2, 3, 5, 14))
        jobs = [{"pid": "p%d" % i, "name": rnd.choice(("Front", "Back", "Side", "Job %d" % (i + 1)))} for i in range(n)]
        projects, results = {}, []
        for j in jobs:
            tools = [{"id": i, "type": t, "params": {}, **({"name": rnd.choice(("Clip left", "code"))} if rnd.random() < .3 else {})}
                     for i, t in rnd.sample(kinds, rnd.randint(0, 5))]
            projects[j["pid"]] = N(spec={"tools": tools}, reference=N(shape=(20, rnd.choice((30, 40)))) if rnd.random() < .9 else None)

        def result(pid):
            tools = []
            for t in projects[pid].spec["tools"] + ([{"id": "gone_tool"}] if rnd.random() < .1 else []):
                status = rnd.choice(("pass", "pass", "pass", "fail", "error"))
                g = [{"status": rnd.choice((None, "pass", "fail")), "points": [[rnd.randint(0, 30), round(rnd.uniform(0, 20), 2)]
                      for _ in range(rnd.randint(0, 4))]} for _ in range(rnd.randint(0, 3))]
                tools.append({"tool_id": t["id"], "status": status, "message": "" if status == "pass" else rnd.choice(says), "graphics": g})
            bad = any(t["status"] != "pass" for t in tools)
            results.append({"id": "r%d" % len(results), "verdict": "FAIL" if bad else "PASS", "tools": tools,
                            "total_ms": rnd.choice((12.0, 49.9, 50.0, 96.4, 1250.0))})
            r = dict(results[-1], input_image=N(shape=(20, 36)))
            r["no"] = len(results) - 1
            return r
        st = N(jobs=jobs, projects=projects, last={}, barcode=N(enabled=rnd.random() < .5), running=False, _outstanding={}, _seq=1, engine_note="",
               result_images=N(cfg={"ok_tags": rnd.random() < .5}))
        one = rnd.random() < .6
        qb = N(station=st, cycle=None, last_cycle=None, _job_errors={}, _cycles_on=lambda: one, _sides_one_by_one=lambda: False,
               device_states=lambda: [])
        m = models.StationModel(qb)
        boards, steps = [], []

        def board(c):
            if c is None:
                return None
            if c not in boards:
                boards.append(c)
            return {"no": boards.index(c) + 1, "label": c.label, "index": c.index, "total": c.total, "taken": c.taken, "done": c.done,
                    "can_undo": c.can_undo(), "capturing": c.capturing, "seconds": c.finished - c.started if c.finished else None,
                    "jobs": [[j["pid"], c.state_of(j["pid"]), (c.results.get(j["pid"]) or {}).get("no")] for j in c.jobs]}

        def step():
            for _ in range(rnd.choice((1, 1, 2))):
                m.refresh()
            v = dict(m._v)
            v["metaText"] = v.get("metaText", "").split("\n")[-1]
            for k in ("devices", "engineNote", "activeVersion", "okColour", "ngColour"):
                v.pop(k)
            steps.append({
                "now": {"cycle": board(qb.cycle), "last": board(qb.last_cycle), "running": st.running,
                        "left": sorted(st._outstanding.get(1, ())), "last_of": {p: r["no"] for p, r in st.last.items()},
                        "errors": dict(qb._job_errors)},
                "v": v,
                "sides": [[r["name"], r["state"], r["sub"], r["pid"], r["photoWidth"], r["isReference"]] for r in m.sides.rows()],
                "faults": [[r["name"], r["where"], r["value"], r["limit"], r["margin"], box(r["box"]), r["pid"]] for r in m.failures.rows()],
                "goods": [[r["name"], box(r["box"]), r["pid"]] for r in m.passes.rows()]})
        step()
        for _ in range(rnd.randint(1, 3) if n else 0):
            if rnd.random() < .1:
                m.reset()
                steps.append({"reset": True})
                step()
            if one:
                c = qb.cycle = BoardCycle(rnd.choice(("FIC1", "A-22", None)), jobs)
                c.started = 1000.0
                while not c.done:
                    step()
                    pid = c.begin()
                    if rnd.random() < .15:                       # no picture: asked for again
                        qb._job_errors[pid] = "The camera did not answer"
                        c.capturing = None
                        step()
                        c.begin()
                    st.running, st._outstanding = True, {1: {pid}}
                    qb._job_errors.pop(pid, None)
                    step()
                    st.last[pid] = result(pid)
                    c.accept(pid, st.last[pid])
                    st.running, st._outstanding = False, {}
                    if c.done:
                        c.finished = 1000.0 + rnd.choice((1.25, 3.4, 61.0))
                    elif rnd.random() < .15:
                        step()
                        c.undo()
                if rnd.random() < .3:
                    step()                                       # finished, not yet put away
                qb.last_cycle, qb.cycle = c, None
                step()
            else:
                st.running, st._outstanding = True, {1: {j["pid"] for j in jobs}}
                step()
                for j in jobs:
                    st.last[j["pid"]] = result(j["pid"])
                    st._outstanding[1].discard(j["pid"])
                    if rnd.random() < .4:
                        step()
                st.running, st._outstanding = False, {}
                step()
        out.append({"jobs": [{**j, "tools": projects[j["pid"]].spec["tools"],
                              "ref": projects[j["pid"]].reference.shape[1] if projects[j["pid"]].reference else None} for j in jobs],
                    "barcode": st.barcode.enabled, "one": one, "ok_tags": st.result_images.cfg["ok_tags"], "results": results, "steps": steps})
    return out


# ---------------------------------------------------------------- the QML's own sums
def places(rnd, many):
    """The functions of the .qml files themselves, run by Qt's JavaScript."""
    from PySide6.QtQml import QJSEngine
    qml = os.path.join(SRC, "vision_station", "ui", "inspect", "qml")
    js = QJSEngine()

    def take(file, name):
        s = open(os.path.join(qml, file), encoding="utf-8").read()
        a = s.index("function %s(" % name)
        i, deep = s.index("{", a), 0
        while True:
            deep += {"{": 1, "}": -1}.get(s[i], 0)
            i += 1
            if not deep:
                return s[a:i]

    def run(fn, scope, call):
        v = js.evaluate("(function(){ var S = %s; with (S) { %s; return JSON.stringify(%s) } })()" % (scope, fn, call))
        assert not v.isError(), v.toString()
        return json.loads(v.toString())
    out = {"columns": [], "track": [], "tags": [], "zoom": []}
    best, follow = take("InspectView.qml", "bestColumns"), take("BoardTrack.qml", "follow")
    tags, zoom = take("Stage.qml", "arrangeOkTags"), take("Stage.qml", "zoomTo")
    for _ in range(many):
        n, w, h = rnd.randint(0, 40), rnd.randint(0, 2500), rnd.randint(0, 1400)
        out["columns"].append([n, w, h, run(best, "{spacing: 3}", "bestColumns(%d, %d, %d, 1.5)" % (n, w, h))])
        n, w, active, x = rnd.randint(1, 40), rnd.randint(300, 2300), rnd.randint(0, 40), rnd.randint(0, 900)
        shown = max(1, min(n, 12))
        seg = max(64, (w - (shown - 1) * 8) // shown)
        out["track"].append([n, w, active, x, seg, run(follow, "{count: %d, width: %d, segW: %d, spacing: 8, contentX: %d, contentWidth: %d, "
                                                             "station: {activeIndex: %d}}" % (n, w, seg, x, n * (seg + 8) - 8, active),
                                                             "(follow(), contentX)")])
        b = [[rnd.choice((30, 60, rnd.randint(0, 400))), rnd.choice((0, 5, 21, 22, rnd.randint(0, 300))), rnd.randint(10, 90), rnd.randint(10, 60), rnd.randint(26, 90)]
             for _ in range(rnd.randint(0, 14))]
        items = ", ".join("{x: %d, y: %d, width: %d, height: %d, tagWidth: %d, tagHeight: 20, visible: true, tagPlace: ''}" % tuple(q) for q in b)
        out["tags"].append([b, run(tags, "{L: [%s], oks: {}}" % items, "(oks.count = L.length, oks.itemAt = function (i) { return L[i] }, "
                                                                       "arrangeOkTags(), L.map(function (b) { return b.tagPlace }))")])
        q, vw, vh = [rnd.randint(0, 600), rnd.randint(0, 400), rnd.randint(10, 500), rnd.randint(10, 400)], rnd.randint(200, 1500), rnd.randint(120, 900)
        out["zoom"].append([q, vw, vh, run(zoom, "{I: {x: %d, y: %d, width: %d, height: %d, visible: true}, faults: {}, zoomer: {scaleK: 1}, focusIndex: -1, "
                                                 "focusItem: null, view: {width: %d, height: %d}, zoomAnim: {restart: function () {}}}" % (*q, vw, vh),
                                                 "(faults.itemAt = function () { return I }, zoomTo(0), [zoomAnim.toScale, zoomAnim.toX, zoomAnim.toY])")])
    return out


# ---------------------------------------------------------------- the real window's commands
def commands():
    from PySide6.QtGui import QAction
    from PySide6.QtWidgets import QToolBar

    def rows(menu, subs):
        out = []
        for a in menu.actions():
            if a.isSeparator():
                out.append("-")
            else:
                sub = next((m for m in subs if m.menuAction() == a), None)
                out.append({"text": a.text(), "on": a.isEnabled(), "checked": a.isChecked() if a.isCheckable() else None,
                            "rows": rows(sub, subs) if sub is not None else None})
        return out

    def state(w):
        bar = w.findChild(QToolBar, "qbToolbar")
        subs = w._menus
        ms = w.modeSwitch.buttons
        return {"title": w.windowTitle(), "menus": [[m.title().replace("&", ""), rows(m, subs)] for m in subs if m.title() not in ("", "Theme")],
                "more": rows(w.moreButton.menu(), subs), "advanced": w.advanced, "menu_bar": not w.menuBar().isHidden(),
                "run": [[a.text(), a.isEnabled(), a.isChecked(), a.toolTip()] for a in (w.aRunNormal, w.aRunTeach)],
                "bar": [[a.text(), a.isEnabled(), a.isChecked(), a.toolTip()] for a in bar.actions()
                        if a.text() and a.isVisible() and not a.isSeparator()],
                "modes": {k: [b.text(), b.isEnabled(), b.toolTip()] for k, b in ms.items()},
                "heading": w._secJobs.text(), "status": w.statusBar().currentMessage()}
    out = {}
    def job_menu(w, row):
        Menu.opened.clear()
        it = w.jobs.topLevelItem(row) if row is not None else None
        w.jobs.itemAt = lambda pos: it
        w._jobs_menu(w.jobs.rect().topLeft())
        return rows(Menu.opened[-1], []) if Menu.opened else None
    w = window("empty", False)
    w.show()
    pump(0.2)
    out["empty"] = state(w)
    out["empty"]["job_menu"] = job_menu(w, None)
    w.close()
    w = window("demo", True)
    w.show()
    pids = three(w)
    w.dirty.clear()
    w._mark_clean() if hasattr(w, "_mark_clean") else None
    out["project"] = state(w)
    out["project"]["job_menu"] = job_menu(w, 0)
    w.set_advanced(True)
    out["advanced"] = state(w)
    w.set_advanced_training(True)
    out["training"] = state(w)
    out["training"]["job_menu"] = job_menu(w, 0)
    w.set_run_mode("teach")
    out["teach"] = state(w)
    w.set_run_mode("normal")
    w.enter_operator_mode("Ada")
    out["operator-advanced"] = state(w)
    out["operator-advanced"]["job_menu"] = job_menu(w, 0)
    w.exit_operator_mode()
    w.set_advanced(False)
    w.enter_operator_mode("")
    out["operator"] = state(w)
    w.exit_operator_mode()
    out["left"] = state(w)
    texts = {}
    QMessageBox.information = staticmethod(lambda p, title, text, *a: texts.__setitem__(title, text))
    w.getting_started()
    w.shortcuts_help()
    out["texts"] = texts
    w.dirty.clear()
    w.close()
    return out


# ---------------------------------------------------------------- a day at the station
def told(t):
    """Times and folders differ from run to run."""
    t = re.sub(r"\b\d\d:\d\d:\d\d\b", "TIME", t.replace(TMP, "TMP"))
    return re.sub(r"\b(\d+ ms|\d+\.\d s)\b", "MS", t)


def shown(w):
    """Everything the window says now."""
    b, bar, p = w.banner, w.barcodeBar, w.boardPanel
    on = lambda x: x.isVisibleTo(w)  # noqa: E731
    tone = lambda x: x.property("tone") or "idle"  # noqa: E731
    heads = [w.queue.horizontalHeaderItem(i).text() for i in range(w.queue.columnCount())]
    f = w.failedPanel
    d = {"title": w.windowTitle(), "heading": w._secJobs.text(),
         "jobs": [[it.text(0), it.text(1), it.toolTip(0)] for it in (w.jobs.topLevelItem(i) for i in range(w.jobs.topLevelItemCount()))],
         "banner": [tone(b), b.word.text(), b.sub.text() if on(b.sub) else "", b.reason.text() if on(b.reason) else "", b.cycleValue.text(), b.clock.text()],
         "counts": [[w.kpi[k].value.text(), tone(w.kpi[k])] for k in ("accept", "reject", "yield")],
         "failed": [[c[0].text(), c[1].text(), c[2].text() if on(c[2]) else "", c[0].toolTip()] for c in f.cells if on(c[0])],
         "failed_title": [f.title.text(), f.more.text() if on(f.more) else "", on(f.empty)],
         "tiles": [[t.name.text(), tone(t), t.badge.text(), t.status.text(), t.edit.isVisibleTo(t)] for t in w._tiles.values()],
         "queue": [w.queueDock.windowTitle(), heads, [[w.queue.item(r, c).text() for c in range(len(heads))] for r in range(w.queue.rowCount())]],
         "chosen": w.queue.currentRow() if w.queue.selectionModel().selectedRows() else -1,
         "bar": [on(bar), bar.field.text(), bar.field.placeholderText(), bar.state.text(), tone(bar.state), bar.field.toolTip(), bar.loop.toolTip(),
                 next((i for i, x in enumerate(bar.loop.text().split("&#8250;")) if "<b" in x), -1),
                 bar.scan.text() if on(bar.scan) else "", on(bar.again)] if on(bar) else None,
         "board": [p.title.text(), p.count.text(), p.next.text(), tone(p), p.progress.value(), p.progress.maximum(),
                   [[c.text(), tone(c), c.toolTip()] for c in p._chips.values()],
                   [[x.text(), x.isEnabled()] for x in (p.captureBtn, p.undoBtn, p.cancelBtn) if on(x)]] if on(p) else None,
         "columns": max(w.gridLayout.itemAtPosition(0, c) is not None and c + 1 for c in range(3)) if w._tiles else 1,
         "chips": [[k, label, state, tip] for k, _i, label, state, tip in w.device_states()]}
    return json.loads(told(json.dumps(d, ensure_ascii=False)))


def session():
    """The same day as tests/window.rs plays: each step and the window after it."""
    out = []
    w = window("session", True)
    w.show()
    w.runStack.setCurrentIndex(0)
    pids = three(w)
    for pid in pids[:2]:                                         # no text networks here
        p = w.station.projects[pid]
        p.spec["tools"] = [t for t in p.spec["tools"] if t["type"] not in ("ocv", "ocr")]
        p.save(p.spec)
        w.reload_job(pid)
    keep = os.path.join(OUT, "station")
    shutil.rmtree(keep, ignore_errors=True)
    shutil.copytree(os.path.join(TMP, "session"), keep, ignore=shutil.ignore_patterns("*.db*", "results", "drafts", "removed", "runs*"))
    for pid, pic in zip(pids, (GOOD, BAD, GOOD)):
        w.station.sources[pid].use_files([pic])

    def step(name, do=None):
        if do is not None:
            do()
        settle(w)
        w._arm_auto_scanner()                                    # its 300 ms timer: the loop's words as they are now
        out.append([name, shown(w)])
    step("start")
    step("run", w.run_once)
    step("failures", lambda: w._set_queue_mode(True))
    step("choose", lambda: w.queue.selectRow(0))
    step("all", lambda: w._set_queue_mode(False))
    step("run again", w.run_once)
    step("advanced", lambda: w.set_advanced(True))
    step("simple", lambda: w.set_advanced(False))
    step("reset", w.reset_counts)
    step("barcode", lambda: w.apply_barcode({"enabled": True, "prefix": "FIC", "length": 11, "auto_run": True, "one_job_at_a_time": True}))
    step("wrong code", lambda: w.barcode_scanned("ABC"))
    step("code", lambda: w.barcode_scanned("FIC12345678"))
    step("capture", w.capture_next)
    step("undo", w.undo_last_job)
    step("capture again", w.capture_next)
    step("last", w.capture_next)
    step("next board", lambda: w.barcode_scanned("FIC12345679"))
    step("cancel", lambda: w.cancel_board(ask=False))
    step("no barcodes", lambda: w.apply_barcode({"enabled": False}))
    step("rename", lambda: w.rename_job(pids[1], "Lid"))
    step("operator", lambda: w.enter_operator_mode("Ada"))
    step("editor", w.exit_operator_mode)
    from PySide6.QtWidgets import QLabel, QPushButton  # noqa: F401
    from vision_station.ui.jobs_popup import JobsPopup
    from vision_station.ui.open_project import OpenProjectDialog, remember

    def popup(cur):
        p = JobsPopup(w, current=cur)
        rows = [[b.text(), b.toolTip(), r.isEnabled(), r.toolTip(), d.isEnabled(), d.toolTip()] for b, r, d in p.buttons.values()]
        return {"heading": p.title.text(), "rows": rows, "add": p.addBtn.isEnabled()}
    extra = {"popup": popup(pids[1])}
    w.operator_mode = True
    extra["popup locked"] = popup(None)
    w.operator_mode = False
    away = os.path.join(TMP, "elsewhere", "Fan")
    shutil.copytree(DEMO, away, ignore=shutil.ignore_patterns("results", "dataset"))
    remember(w._settings(), away)
    remember(w._settings(), os.path.join(TMP, "session", "demo_led_panel"))

    def projects():
        d = OpenProjectDialog(w)
        return {"where": told(d.where.text()), "current": d.list.currentRow(), "open": d.openBtn.isEnabled(),
                "rows": [[told(d.list.item(i).text()), told(d.list.item(i).toolTip()), bool(d.list.item(i).data(V.Qt.UserRole))] for i in range(d.list.count())]}
    extra["projects"] = projects()

    def history():
        h = V.HistoryView(w)
        head = lambda t: [t.horizontalHeaderItem(i).text() for i in range(t.columnCount())]  # noqa: E731
        rows = lambda t: [[told(t.item(r, c).text()) for c in range(t.columnCount())] for r in range(t.rowCount())]  # noqa: E731
        return {"heads": [head(h.jobs), head(h.pareto)], "jobs": rows(h.jobs), "failing": rows(h.pareto)}
    extra["history"] = history()
    w.set_advanced(True)
    extra["history advanced"] = history()
    w.dirty.clear()
    w.close()
    return {"steps": out, "extra": extra}


def cases():
    from vision_station.ui.inspect import view
    rnd = random.Random(SEED)
    many = MANY or 60
    colour = lambda c: list(c.getRgb()) if hasattr(c, "getRgb") else c  # noqa: E731
    data = {"stations.json": made_up(rnd, many), "places.json": places(rnd, many * 3), "commands.json": commands(), "session.json": session(),
            "tokens.json": {m: {k: colour(v) for k, v in view.tokens(m == "dark").items()} for m in ("light", "dark")}}
    for name, d in data.items():
        with open(os.path.join(OUT, name), "w", encoding="utf-8", newline="\n") as f:
            json.dump(d, f, ensure_ascii=False, separators=(",", ":"))
        print(name, os.path.getsize(os.path.join(OUT, name)))


BAR = [("cam0", "image_source", "Camera", "ok", ""), ("light", "light", "Light · 180", "ok", "")]


def bar():
    """[advanced, devices, continuous, [the width at which each step (0 1 3 4 5) begins to fit]]"""
    w = window("bar")
    three(w)
    w.show()
    pump(1.0)
    out = []
    for advanced in (False, True):
        w.set_advanced(advanced)
        pump(0.5)
        for devices in ([], BAR):
            w.device_states = lambda d=devices: d
            w._refresh_devices()
            pump(0.3)
            first = {}
            for width in range(2000, 979, -2):
                w.resize(width, 880)
                w._fit_command_bar()
                level = {2: 1}.get(w._compact, w._compact)
                first[level] = w.width()
            out.append({"advanced": advanced, "devices": [d[2] for d in devices], "from": sorted(first.items()), "needs": w._bar_needs(w.commandBar)})
            print(out[-1])
    with open(os.path.join(OUT, "bar.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, separators=(",", ":"))


{"pictures": pictures, "bar": bar}.get(PART, cases)()
shutil.rmtree(TMP, ignore_errors=True)
sys.stdout.flush()
os._exit(0)
