"""Records what the side panels and the smaller windows show - words, rows,
colours, order, what is enabled - for crates/vs-win-tools/tests.

    .check/qt/bin/python tools/record_win_tools.py <Python app's folder> <out folder> parts|picture|live|find|train|looks [seed]

The real widgets, offscreen. `parts` searches the drawn boards of
.check/parts/looks (tools/record_parts.py) with the network made there.
`looks` (after `find`) saves a picture of every window, light and dark.
`train+`, `live+`, `find+`, `picture+`, `parts+` record what the first cases
left out (found with planted bugs) into <out folder>/more/<name>."""
import json
import os
import random
import re
import shutil
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC, WHAT, MORE = os.path.abspath(sys.argv[1]), sys.argv[3].rstrip("+"), sys.argv[3].endswith("+")
OUT = os.path.join(os.path.abspath(sys.argv[2]), *["more"] * MORE, WHAT)
R = random.Random(int(sys.argv[4]) if len(sys.argv) > 4 else 1223)
SEEDED = os.path.join(HERE, ".check", "parts", "looks")
HOME = os.path.join(OUT, "home")
shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(OUT)
os.environ.update(QT_QPA_PLATFORM="offscreen", VS_ENGINE="thread", VS_CHECK_THREADS="1", VS_DEVICE="CPU", VS_INSPECT_QUICK="0")
if WHAT in ("parts", "looks"):
    shutil.copytree(os.path.join(SEEDED, "home"), HOME, symlinks=True)
    shutil.copytree(os.path.join(HOME, "part_library"), os.path.join(OUT, "library"))      # as it is at the start
    os.environ.update(VS_PART_MODEL=os.path.join(HOME, "models", "parts", "parts_general.onnx"), VS_BACKBONE=os.path.join(HOME, "backbone.onnx"),
                      VS_OCR_MODELS=os.path.join(HERE, "models", "ocr"))
sys.path.insert(0, SRC)
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".check", "nocamera"))
import nocamera  # noqa: F401  no camera by number is ever opened, whatever is run
import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication, QMainWindow

app = QApplication([])
rows = []


def put(kind, **k):
    rows.append(json.dumps(dict(kind=kind, **k), default=lambda v: v.item() if hasattr(v, "item") else str(v)))


def flush():
    with open(os.path.join(OUT, WHAT + ".jsonl"), "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")
    print(WHAT, len(rows))


def spin(until, seconds=60):
    t = time.time()
    while not until():
        assert time.time() - t < seconds, "it takes too long"
        app.processEvents()
        time.sleep(.005)
    app.processEvents()


rgb = lambda c: [c.red(), c.green(), c.blue()]
timeless = lambda t: re.sub(r"in \d+\.\d s", "in # s", t)


# --------------------------------------------------------------- Find parts
class Editor(QMainWindow):
    """What the panel needs of the job editor."""

    def __init__(self, picture):
        super().__init__()
        from vision_station.ui.display import VisionDisplay
        self.display = VisionDisplay(self)
        self.setCentralWidget(self.display)
        self.resize(900, 640)
        self.spec, self.reference, self.edits = {"tools": []}, picture, 0
        if picture is not None:
            self.display.canvas.set_image(picture)

    def project(self):
        return self

    def _tools(self):
        return self.spec["tools"]

    def _edited(self):
        self.edits += 1

    def side_panel_gone(self, _p):
        self.gone = True


def parts():
    from vision_station import paths
    paths.MODELS, paths.APP_DIR = os.path.join(HOME, "models"), HOME      # the program's own library is never touched
    from vision_station.core import part_finder as F, part_library as L
    from vision_station.ui import part_finder_panel as P, theme
    assert L.FOLDER.startswith(HOME) and F.MODEL.startswith(HOME)
    theme.apply(app, "light")
    app.setDoubleClickInterval(500)
    boards = [f[:-4] for f in sorted(os.listdir(SEEDED)) if re.match(r"b[0-9]_640", f)]

    def box(it):
        pen, fill = it.pen(), it.brush().color()
        r, lab = it.rect(), it._label
        shown = lab is not None and lab.isVisible()
        return {"rect": [r.x(), r.y(), r.width(), r.height()], "angle": it.angle, "colour": rgb(pen.color()), "width": pen.widthF(), "dashed": pen.style() == Qt.DashLine,
                "fill": fill.alpha() if it.brush().style() != Qt.NoBrush else 0, "label": [lab.text(), rgb(lab.brush().color())] if shown else None, "tip": it.toolTip(), "z": it.zValue()}

    def state(p):
        t = p.table
        ink = {rgbs: k for k, rgbs in ((k, tuple(rgb(QColor(theme.color(k))))) for k in ("text", "text3"))}
        out = []
        for r in range(t.rowCount()):
            c = [t.item(r, k) for k in range(3)]
            w = t.cellWidget(r, 3) if not p.text_mode else None
            out.append({"words": [x.text() for x in c], "tips": [x.toolTip() for x in c], "kept": c[0].icon().cacheKey() == p._icons[0].cacheKey(),
                        "struck": [x.font().strikeOut() for x in c], "ink": ink[tuple(rgb(c[1].foreground().color()))], "colour": None if p.text_mode else rgb(c[0].foreground().color()),
                        "least": w.value() if w else None, "least_tip": w.toolTip() if w else ""})
        sel = t.selectionModel().selectedRows()
        seen = lambda w: w.isVisibleTo(p)
        return {"title": p.windowTitle(), "modes": [p.modeBox.itemText(i) for i in range(p.modeBox.count())], "mode": p.modeBox.currentIndex(), "area": p.areaLabel.text(),
                "angle": p.areaRotation.value(), "can_turn": p.areaRotation.isEnabled(), "find": p.findBtn.text(), "can_find": p.findBtn.isEnabled(), "can_like": p.likeBtn.isEnabled(),
                "searching": seen(p.progress), "status": timeless(p.status.text()), "sensitivity": p.sens.value(), "sensitivity_text": p.sensValue.text(), "any_angle": p.anyAngle.isChecked(),
                "alike": p.match.value(), "alike_text": p.matchValue.text(), "seated": p.seated.isChecked(), "of_parts": [seen(p.sensRow), seen(p.likeRow), seen(p.seated), not t.isColumnHidden(3)],
                "reads": seen(p.confRow), "confidence": p.textConf.value(), "columns": [t.horizontalHeaderItem(k).text() for k in range(4)], "rows": out,
                "selected": sel[0].row() if sel else None, "add": p.addBtn.text(), "can_add": p.addBtn.isEnabled(), "boxes": [box(i) for i in p.items],
                "area_box": box(p._area_item) if p._area_item is not None else None}

    WORDS = ["inductor", " cap ", "", "R15", "Größe 5", "lot_code", "a b"]
    for s in range(12):
        name = boards[s % len(boards)]
        img = None if s == 11 else cv2.imread(os.path.join(SEEDED, name + ".png"))[20:300, 20:400].copy()      # small: a search takes a second
        name = "%s_%d" % (name, s)
        if img is not None:
            cv2.imwrite(os.path.join(OUT, name + ".png"), img)
        began = time.time()
        ed = Editor(img)
        ed.show()
        kind = "text" if s % 3 == 2 else "parts"
        p = P.PartFinderPanel(ed, kind)
        p.show()
        app.processEvents()
        steps, clicked, searches = [{"op": "open", "kind": kind, "state": state(p)}], set(), 0
        settle = lambda: spin(lambda: p._job is None and not p._refilter.isActive())
        plan = (["any"] if s % 4 else []) + ["find"] + R.choices(["mode", "kind", "area", "turn", "area_moved", "find", "similar", "sens", "click_box", "box_moved", "keep", "row", "twice", "cell", "least", "any",
                                     "alike", "seated", "confidence", "add", "select", "find_then_area", "find_then_mode"],
                                    [2, 1, 3, 2, 2, 2, 2, 3, 5, 3, 2, 6, 2, 5, 2, 1, 1, 1, 1, 2, 3, 1, 1], k=38)
        for op in plan:
            a, extra = {}, {}
            n, rn = len(p.parts), p.table.rowCount()
            if op == "mode":
                a["i"] = R.randrange(2)
                p.modeBox.setCurrentIndex(a["i"])
            elif op == "kind":
                a["kind"] = R.choice(["parts", "text"])
                p.set_kind(a["kind"])
            elif op == "area":
                a["roi"] = R.choice([None, [40, 40, 260, 200], [100, 80, 200, 150], [10, 120, 360, 90], [-20, -30, 300, 200]])
                p.set_area(a["roi"])
            elif op == "turn":
                if p.area is None:
                    continue
                a["v"] = R.choice([20.0, -33.0, 45.0, 6.5, 0.0, -180.0, 180.0])
                p.areaRotation.setValue(a["v"])
            elif op == "area_moved":
                if p._area_item is None:
                    continue
                a["roi"], a["angle"] = [R.randint(5, 120), R.randint(5, 90), R.randint(100, 250), R.randint(80, 180)], R.choice([0.0, 12.34, -90.0, 180.0])
                p._area_moved(a["roi"], a["angle"])
                p._area_item.setRect(*a["roi"])
                p._area_item.angle = a["angle"] % 360
            elif op in ("find", "find_then_area", "find_then_mode"):
                if searches > 3:
                    continue
                searches += 1
                p.find()
                extra["during"] = state(p)
                if op == "find_then_area":
                    p.set_area([60, 50, 250, 180])
                elif op == "find_then_mode":
                    a["i"] = R.randrange(2)
                    p.modeBox.setCurrentIndex(a["i"])
                extra["busy"] = state(p)
                settle()
                clicked = set()
            elif op == "similar":
                if searches > 3 or not n or p.text_mode and s % 2:
                    continue
                searches += 1
                b = R.choice(p.parts)["box"]
                a["roi"] = R.choice([[b[0] - 1, b[1] - 1, b[2] + 2, b[3] + 2], [150, 3, 30, 12]])
                p._draw(p.find_like, "Drag a box round one part")
                ed._draw_hook("rect", {"roi": a["roi"]})
                ed.display._set_mode("select")
                extra["during"] = state(p)
                settle()
                clicked = set()
            elif op == "sens":
                a["v"] = R.choice([0, 20, 35, 50, 65, 80, 100])
                p.sens.setValue(a["v"])
                settle()
                clicked = set()
            elif op == "click_box":
                if not n:
                    continue
                a["i"] = R.randrange(n)
                p.items[a["i"]].on_click()
            elif op == "box_moved":
                if not n:
                    continue
                a["i"], b = R.randrange(n), R.choice(p.parts)["box"]
                a["roi"], a["angle"] = [b[0] + R.randint(-4, 4), b[1] + R.randint(-4, 4), max(8, b[2] + R.randint(-3, 9)), max(8, b[3] + R.randint(-3, 9))], R.choice([0.0, 0.0, 5.25, -90.0])
                it = p.items[a["i"]]
                it.setRect(*a["roi"])
                it.angle = a["angle"] % 360
                it.on_change(a["roi"], a["angle"])
            elif op == "keep":
                a["on"] = R.random() < .6
                (p.allBtn if a["on"] else p.noneBtn).click()
            elif op in ("row", "twice", "cell", "least", "select"):
                if not rn:
                    continue
                a["row"], a["column"] = R.randrange(rn), R.randrange(4)
                r, c = a["row"], a["column"]
                if op == "twice" and r in clicked or op == "least" and p.text_mode:
                    continue
                if op == "row":
                    p.table.selectRow(r)
                    p.table.cellClicked.emit(r, c)
                    clicked.add(r)
                elif op == "twice":
                    p._row_toggles = []
                    p.table.selectRow(r)
                    p.table.cellClicked.emit(r, c)
                    p.table.cellDoubleClicked.emit(r, c)
                    clicked = set()
                    it = p.table.item(r, c)
                    a["may"] = it is not None and bool(it.flags() & Qt.ItemIsEditable)
                    p.table.setFocus()
                elif op == "cell":
                    a["column"] = c = 1 + c % 2 if p.text_mode else 2
                    a["text"] = R.choice(WORDS)
                    p.table.item(r, c).setText(a["text"])
                elif op == "least":
                    a["v"] = R.choice([.05, .3, .71, .99])
                    p.table.cellWidget(r, 3).setValue(a["v"])
                else:
                    p.table.selectRow(r)
            elif op == "any":
                p.anyAngle.click()
                a["on"] = p.anyAngle.isChecked()
            elif op == "alike":
                a["v"] = R.randint(40, 95)
                p.match.setValue(a["v"])
            elif op == "seated":
                p.seated.click()
                a["on"] = p.seated.isChecked()
            elif op == "confidence":
                a["v"] = R.choice([.05, .35, .5, .99])
                p.textConf.setValue(a["v"])
            elif op == "add":
                had = len(ed.spec["tools"])
                a["ids"] = p.add_checks()
                extra["tools"] = json.loads(json.dumps(ed.spec["tools"][had:], default=lambda v: v.item()))
                extra["edits"], extra["said"] = ed.edits, ed.statusBar().currentMessage()
                extra["library"] = [[e["name"], e["w"], e["h"]] for e in L.entries()]
                ed.statusBar().clearMessage()
            app.processEvents()
            steps.append(dict(a, op=op, state=state(p), **extra))
        p.close()
        app.processEvents()
        put("session", picture=None if img is None else name, steps=steps, left=len([i for i in ed.display.canvas.sc.items() if isinstance(i, P.EditableBox)]), gone=getattr(ed, "gone", False))
        ed.close()
        print(s, name, kind, len(steps), "%.1f s" % (time.time() - began), flush=True)


# -------------------------------------------------------- Picture settings
CAMERAS = {"usb": ("dB", 0.0, 36.0), "gige": ("raw", 0, 512), "minimal": (None, None, None)}


def pictures(n, w=160, h=120, shades=((30, 150), (0, 255), (60, 120), (120, 255), (10, 30), (200, 255))):
    """Shaded pictures, the first ones dull, and their files."""
    out = []
    g = np.random.default_rng(5)
    for i in range(n):
        lo, hi = shades[i % 6]
        a = np.linspace(lo, hi, w)[None, :, None] * np.float64([1, .8, .9]) + g.normal(0, 4, (h, w, 3))
        img = np.clip(a, 0, 255).astype(np.uint8)
        name = "%s%d_%d.png" % (WHAT, i, w)
        cv2.imwrite(os.path.join(OUT, name), img)
        out.append((name, img))
    return out


def sum_of(img):
    """One number for a picture; the test reckons the same."""
    if img is None:
        return None
    a = np.ascontiguousarray(img).ravel().astype(np.int64)
    return int((a * (np.arange(a.size) % 65521 + 1)).sum())


def asking(module):
    """Message boxes of a module answer by themselves; what they asked."""
    from PySide6.QtWidgets import QMessageBox as M
    asked, answers = [], []

    def question(_w, title, text, buttons=M.Yes | M.No, default=M.NoButton):
        names = [n for n in ("Save", "Yes", "Discard", "No", "Cancel") if buttons & getattr(M, n)]
        a = answers.pop(0)
        asked.append({"title": title, "text": text, "buttons": names, "default": next((n for n in names if getattr(M, n) == default), None), "answer": a})
        return getattr(M, a)

    def information(_w, title, text, *_):
        asked.append({"title": title, "text": text, "buttons": ["OK"], "default": "OK", "answer": "OK"})
        return M.Ok
    fake = type("Box", (M,), {"question": staticmethod(question), "information": staticmethod(information)})
    for m in module:
        m.QMessageBox = fake
    return asked, answers


class Lamp:
    """The station's light, as far as these windows know it."""

    def __init__(self, on, own):
        self.enabled, self.own, self.sent_level, self.lit, self.is_on, self.error = on, own, None, None, None, ""
        self.cfg, self.holds, self.forgot = {"port": "COM7"}, [], 0

    def level(self):
        return self.own

    def hold(self, n):
        self.holds.append(n)
        self.lit = True

    def release(self, n):
        self.holds.remove(n)

    def send_level(self, v):
        self.sent_level = v

    def set_level(self, v):
        self.own = self.sent_level = v
        return True

    def test(self, on):
        self.lit = on

    def forget_job(self, _pid):
        self.forgot += 1


def picture():
    from types import SimpleNamespace as N
    from PySide6.QtCore import QObject, Signal
    from PySide6.QtWidgets import QWidget
    from vision_station.hardware.camera import CameraSettings
    from vision_station.ui import main_window as V, picture_settings as P, settings_dialog as S
    asked, answers = asking([P, V])
    P._Grabber.run = lambda _s: None                 # the pictures are handed over below
    P.QThread.start = lambda _s: None                # a thread with nothing to do ended Python (signal 11, PySide) in about the 16th session
    pics = pictures(6)

    for s in range(20 if MORE else 60):
        unit = R.choice(list(CAMERAS))
        base = R.choice([None, (20.0, 3.0), (7.77, 0.0), (0.0, 120.0)])
        near = (base and base[0] or 10.0)             # what the camera is set to: a little beside it is a setting of the job's own
        spec = {"id": "a", "name": "a", "tools": [], "image_source": {"mode": "camera", "paths": [], "folder": "", "camera": 0}}
        if R.random() < .5:
            spec["light_level"] = R.choice([0, 60, 255])
        if R.random() < .5:
            spec["camera_exposure_ms"] = R.choice([5.0, 20.0, 33.333, 350.0, .05])
        if R.random() < .5:
            spec["camera_gain"] = R.choice([0, 3.25, 12.5, 100.0])
        if R.random() < .5:
            spec["image_source"]["colour"] = R.choice([{"black": 12, "white": 230, "saturation": 1.35}, {"black": 0, "white": 255, "saturation": 1.0}, {"black": 90, "white": 200, "saturation": 2.5}])
        reference = R.random() < .8
        start, lamp = json.loads(json.dumps(spec)), Lamp(R.random() < .75, R.choice([40, 128, 200]))
        file = os.path.join(OUT, "project.json")
        json.dump(spec, open(file, "w"))

        class Cam:
            backend, last_error, base_settings = "pylon", "", CameraSettings()
            is_alive = lambda _s: True
            call = lambda _s, f: f(N(gain_unit=lambda: CAMERAS[unit]))
            update_settings = lambda _s, _v: None
            stop = lambda _s: None
        V.open_camera = lambda _i: Cam()
        if base:
            b = CameraSettings()
            b.exposure_ms, b.gain_db = base
        S.load_camera_settings = lambda _qs, _i, b=b if base else None: b
        ed = QMainWindow()
        ed.pid = "a"
        ed.p = N(spec=spec, reference=pics[0][1] if reference else None, path=file)
        ed.live, ed.references, ed.takes, ed.said = None, [], True, []
        station = N(sources={"a": V.ImageSource.from_spec(ed.p)}, projects={"a": ed.p}, light=lamp, running=False)
        ed.qb = N(station=station, _settings=lambda: None, job_name=lambda _p: "A", statusBar=lambda: N(showMessage=lambda t, _ms: ed.said.append(t)))
        ed.show_live = lambda _n, img: setattr(ed, "live", img)

        def set_reference(image=None):
            if ed.takes:
                ed.references.append(image)
            return ed.takes
        ed.set_reference = set_reference
        ed._side_panel = p = P.PictureSettingsPanel(ed)
        ed.side_panel_gone = lambda _w: None
        ed.setCentralWidget(p)
        ed.gone = 0

        def gone():
            ed.gone, ed.live = ed.gone + 1, None
        p.closed.connect(gone)
        ed.show()
        app.processEvents()

        def state():
            on = lambda w: w.isEnabledTo(p)
            recipe = lambda d: {k: d.get(k) for k in ("light_level", "camera_exposure_ms", "camera_gain", "image_source")}
            return {"stats": p.stats.text(), "level": p.level.value(), "level_slider": p.levelS.value(), "lit": on(p.level), "why": p.level.parentWidget().toolTip(), "ms": p.ms.value(),
                    "ms_slider": p.msS.value(), "gain": p.gain.value(), "gain_min": p.gain.minimum(), "gain_max": p.gain.maximum(), "gain_decimals": p.gain.decimals(), "gain_unit": p.gain.suffix(),
                    "gain_own": p.gainOwn.isChecked(), "gain_on": on(p.gain), "clear": p.clear.isChecked(), "black": p.black.value(), "white": p.white.value(), "colour": p.sat.value(),
                    "words": [p.blackL.text(), p.whiteL.text(), p.satL.text()], "colour_on": [on(w) for w in (p.black, p.white, p.sat, p.autoColour)], "changed": p.changed(),
                    "live": sum_of(ed.live), "recipe": recipe(spec), "file": recipe(json.load(open(file))), "open": p._open, "gone": ed.gone, "held": len(lamp.holds)}
        steps = [{"op": "open", "state": state()}]
        for _ in range(26):
            a = {}
            op = R.choice(["frame"] * 5 + ["level", "level", "ms", "ms", "slide_ms", "gain", "gain", "gain_own", "clear", "clear", "black", "white", "colour", "auto", "auto", "failed", "run",
                           "reference", "save", "save", "ask_close", "ai", "ai"] + ["close"] * 3 * (_ > 15))
            if _ == 0:
                op = "frame"
            del asked[:]
            if op == "frame":
                a["picture"], img = R.choice(pics)
                p._got(img)
            elif op == "failed":
                a["text"] = R.choice(["the camera gave no picture", "Grab timed out"])
                p._grabber.failed.emit(a["text"])
                app.processEvents()
            elif op == "level":
                a["v"] = R.choice([0, 17, 128, 255])
                (p.level if R.random() < .5 else p.levelS).setValue(a["v"])
                spin(lambda: not p._lightTimer.isActive())
            elif op in ("ms", "slide_ms"):
                a["v"] = R.choice([near + .01, near - .01, near + .5, near - .9, near] if MORE else [.1, 5.55, 20.0, 7.77, 199.99, 200.0]) if op == "ms" else R.randint(1, 2000)
                (p.ms if op == "ms" else p.msS).setValue(a["v"])
            elif op == "gain":
                a["v"] = R.choice([0.0, 3.0, 3.2, 12.5, 47.9])
                p.gain.setValue(a["v"])
            elif op == "gain_own":
                p.gainOwn.toggle()
                a["on"] = p.gainOwn.isChecked()
            elif op == "clear":
                p.clear.toggle()
                a["on"] = p.clear.isChecked()
            elif op in ("black", "white", "colour"):
                w = {"black": p.black, "white": p.white, "colour": p.sat}[op]
                a["v"] = R.randint(w.minimum(), w.maximum())
                w.setValue(a["v"])
            elif op == "auto":
                if not p.clear.isChecked():
                    continue
                p.autoColour.click()
            elif op == "run":
                lamp.sent_level = 1
                p.resume()
            elif op == "reference":
                a["takes"] = ed.takes = R.random() < .5
                p.refBtn.click()
            elif op in ("save", "ask_close"):
                a["takes"] = ed.takes = R.random() < .7
                answers[:] = [R.choice(["Yes", "No", "Cancel", "Cancel"] if op == "save" else ["Save", "Discard", "Cancel", "Cancel"])]
                if op == "save":
                    p.saveBtn.click()
                else:
                    a["let_go"] = V.JobEditor.close_side_panel(ed)
            elif op == "ai":
                new = None
                if R.random() < .7:
                    new = {"light_level": R.choice([None, 77, 255]), "camera_exposure_ms": R.choice([None, 12.5, 40.0]), "camera_gain": R.choice([None, 6.0]),
                           "colour": R.choice([None, {"black": 7, "white": 201, "saturation": 1.2}])}

                def teach(new=new):
                    if new is None:
                        return None
                    for k, v in new.items():
                        if k == "colour":
                            p.src.colour = v
                            spec["image_source"] = p.src.to_spec()
                        elif v is None:
                            spec.pop(k, None)
                        else:
                            spec[k] = v
                    V.write_recipe_keys(file, dict({k: v for k, v in new.items() if k != "colour"}, image_source=spec["image_source"]))
                    return pics[1][1]
                ed.teach_with_best_light = teach
                a["new"] = new
                p.aiBtn.click()
            else:
                p.close_panel()
            app.processEvents()
            want = p._grabber.want if p._grabber else None
            steps.append(dict(a, op=op, state=state(), asked=list(asked), want=want, sent=lamp.sent_level if lamp.enabled else None, references=[sum_of(r) for r in ed.references], said=ed.said[:],
                              forgot=lamp.forgot))
            if not p._open:
                break
        if p._open:
            p.close_panel()
        put("session", camera=unit, base=base, spec=start, reference=pics[0][0] if reference else None, light=[lamp.enabled, lamp.own], steps=steps)
        ed.close()


# ------------------------------------------------------------- Live Camera
def live():
    from types import SimpleNamespace as N
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QGraphicsEllipseItem, QGraphicsLineItem, QWidget
    from vision_station.core import imio
    from vision_station.hardware.camera import CameraSettings
    from vision_station.ui import live_view as W
    pics = pictures(6, shades=((15, 40), (20, 50), (25, 55), (30, 58), (30, 62), (40, 70))) if MORE else pictures(6) + pictures(2, 200, 160) + pictures(2, 90, 200)
    LIMITS = {"usb": (20.0, 1e6), "gige": (35.0, 999999.0), "minimal": (None, None)}
    NAMES = {"usb": ("a2A1920-51gcPRO", "USB0001"), "gige": ("acA5472-5gc", "GIGE0001"), "minimal": ("acA640-90um", "MIN0001"), "opencv": ("", "")}
    for i, (name, img) in enumerate(pics):
        put("numbers", picture=name, focus=W.focus_score(img), brightness=list(W.brightness(img)))
    for s in range(12 if MORE else 40):
        family = R.choice(list(NAMES))
        cs = CameraSettings()
        cs.exposure_ms, cs.gain_db, cs.auto_exposure = R.choice([20.0, .5, 3000.0, .02]), R.choice([0.0, 3.3, 24.0, 300.0]), R.random() < .3
        first = cs.copy()
        own = R.choice([40, 128])
        lamp = Lamp(R.random() < .7, own)
        opened = []

        class Cam:
            def __init__(self, i):
                self.index, self.settings, self.last_error, self.alive, self.frame, self.stopped = i, cs.copy(), "", True, None, False
                self.backend = "opencv" if family == "opencv" else "pylon"
                self.info = dict(zip(("model", "serial"), NAMES[family]))
                self._pylon_cam = None if family == "opencv" else N(exposure_range_us=lambda: LIMITS[family], gain_unit=lambda: CAMERAS[family])
                opened.append(self)
            is_alive = lambda c: c.alive
            get_frame = lambda c: c.frame
            update_settings = lambda c, v: setattr(c, "settings", v)
            stop = lambda c: setattr(c, "stopped", True)
        parent = QWidget()
        parent.station = N(light=lamp)
        parent.asked = []
        parent.show_settings = lambda page: parent.asked.append(page) or N(cameraPage=N(slot=N(setValue=lambda v: parent.asked.append(v))))
        file = os.path.join(OUT, "live.ini")
        if os.path.exists(file):
            os.remove(file)
        qs = QSettings(file, QSettings.IniFormat)
        lamp.hold("live")
        index = R.choice([0, 0, 3])
        w = W.LiveCameraWindow(Cam, qs, index, parent)
        w.show()
        w.timer.stop()
        w._fps_t = time.time() + 1e9
        imio.light_info = lambda: {"light_level": lamp.sent_level if lamp.sent_level is not None else lamp.own} if lamp.enabled and lamp.lit else None      # as light.level_now: only while it is on

        def state():
            on = lambda x: x.isEnabledTo(w)
            c = opened[-1]
            lines = sorted([[i.line().x1(), i.line().y1(), i.line().x2(), i.line().y2()] for i in w._overlay_items if isinstance(i, QGraphicsLineItem)])
            ring = [[i.rect().x(), i.rect().y(), i.rect().width(), i.rect().height()] for i in w._overlay_items if isinstance(i, QGraphicsEllipseItem)]
            kept = {k: qs.value("camera%d/%s" % (w.index.value(), k)) for k in ("exposure_ms", "gain", "auto_exposure")}
            return {"index": w.index.value(), "name": w.camName.text(), "rate": w.fpsChip.text(), "status": w.status.text(), "exposure": w.exposure.value(), "exposure_min": w.exposure.minimum(),
                    "exposure_max": w.exposure.maximum(), "exposure_slider": w.expSlider.value(), "exposure_tip": w.exposure.toolTip(), "can_expose": [on(w.exposure), on(w.expSlider)],
                    "gain": w.gain.value(), "gain_min": w.gain.minimum(), "gain_max": w.gain.maximum(), "gain_decimals": w.gain.decimals(), "gain_slider": w.gainSlider.value(),
                    "gain_label": w.gainLabel.text(), "can_set": [on(w.gain), on(w.gainSlider), on(w.autoExp)], "auto": w.autoExp.isChecked(), "overlay": w.overlay.currentIndex(),
                    "paused": w.pauseBtn.isChecked(), "light": [on(x) for x in (w.lightSlider, w.lightLevel, w.lightSwitch)], "lit": w.lightSwitch.isChecked() if lamp.enabled else None,
                    "light_state": w.lightState.text(), "light_note": w.lightNote.text(), "level": w.lightLevel.value() if lamp.enabled else None, "lines": lines, "ring": ring,
                    "placeholder": w.display.canvas.placeholder, "picture": sum_of(w._frame), "runs": [c.settings.exposure_ms, c.settings.gain_db, bool(c.settings.auto_exposure)],
                    "kept": [float(kept["exposure_ms"]), float(kept["gain"]), str(kept["auto_exposure"]).lower() == "true"] if kept["gain"] is not None else None}
        steps = [{"op": "open", "state": state()}]
        for k in range(18):
            a, c = {}, opened[-1]
            # a camera just opened is asked for its settings 60 ms later: nobody is quicker than that
            op = "frame" if steps[-1]["op"] in ("open", "index") else R.choice(["frame", "frame", "exposure", "exposure", "slide_exposure", "gain", "gain", "slide_gain", "auto", "overlay", "overlay", "pause", "level", "switch", "save",
                                                   "index", "settings"] + ["gone"] * (k > 14) + ["level_switch"] * 8 * MORE)
            if op == "frame":
                a["picture"], c.frame = R.choice(pics)
                c.last_error = a["error"] = R.choice(["", "", "", "1 frame lost"]) if family != "opencv" else ""
                w._poll()
                w.timer.stop()
            elif op == "exposure":
                a["v"] = R.choice([.05, .013, 12.345, 20.0, 999.0, 5000.0, 9000.0])
                w.exposure.setValue(a["v"])
            elif op == "slide_exposure":
                a["v"] = R.randint(0, 1000)
                w.expSlider.setValue(a["v"])
            elif op == "gain":
                a["v"] = R.choice([0.0, 2.25, 12.5, 36.0, 500.0])
                w.gain.setValue(a["v"])
            elif op == "slide_gain":
                a["v"] = R.randint(0, 1000)
                w.gainSlider.setValue(a["v"])
            elif op == "auto":
                w.autoExp.setChecked(not w.autoExp.isChecked())
                a["on"] = w.autoExp.isChecked()
            elif op == "overlay":
                a["i"] = R.randrange(4)
                w.overlay.setCurrentIndex(a["i"])
            elif op == "pause":
                w.pauseBtn.click()
                a["on"] = w.pauseBtn.isChecked()
            elif op == "level":
                if not lamp.enabled:
                    continue
                a["v"] = R.randrange(256)
                w.lightSlider.setValue(a["v"])
                spin(lambda: not w._lightTimer.isActive())
            elif op == "level_switch":              # the switch while the level still waits for its 120 ms
                if not lamp.enabled:
                    continue
                a["v"] = R.randrange(256)
                w.lightSlider.setValue(a["v"])
                w.lightSwitch.setChecked(not w.lightSwitch.isChecked())
                a["on"] = w.lightSwitch.isChecked()
                spin(lambda: not w._lightTimer.isActive())
            elif op == "switch":
                if not lamp.enabled:
                    continue
                w.lightSwitch.setChecked(not w.lightSwitch.isChecked())
                a["on"] = w.lightSwitch.isChecked()
            elif op == "save":
                if w._frame is None:
                    continue
                a["file"] = R.choice(["shot.png", "none/shot.png"])
                path = os.path.join(OUT, a["file"])
                w.save_image(path)
                w.status.setText(w.status.text().replace(OUT, "#"))
                a["saved"] = sum_of(cv2.imread(path))
                if os.path.exists(path):
                    os.remove(path)
            elif op == "index":
                a["v"] = R.choice([0, 1, 16])
                if a["v"] == w.index.value():
                    continue
                w.index.setValue(a["v"])
                w.timer.stop()
            elif op == "settings":
                w.settingsBtn.click()
                a["asked"] = parent.asked[:]
                parent.asked.clear()
            else:
                c.alive, c.last_error = False, R.choice(["", "The camera was unplugged"])
                a["error"] = c.last_error
                w._poll()
            app.processEvents()
            steps.append(dict(a, op=op, state=state()))
            if op == "gone":
                break
        put("session", family=family, settings=[first.exposure_ms, first.gain_db, first.auto_exposure], index=index, light=lamp.enabled, own=own, steps=steps)
        w.close()


# ------------------------------------------------------------- Find picture
def find():
    from vision_station.core.picture_index import PictureIndex
    from vision_station.ui import finder_dialog as D, theme
    theme.apply(app, "light")
    root, other = os.path.join(OUT, "results"), os.path.join(OUT, "more results")
    img = np.zeros((40, 60, 3), np.uint8)
    img[:, 30:] = (30, 160, 90)
    n = 0
    for day in ("2026-12-20", "2026-12-22", "2026-12-23"):
        for job in ("Side A", "Side B", "Größe"):
            for code in ("SN1001", "SN1002", "LOT-77_4", ""):
                for v in ("ACCEPT", "REJECT"):
                    if R.random() < .45:
                        continue
                    n += 1
                    at = "%02d%02d%02d" % (8 + n % 10, n % 60, (7 * n) % 60)
                    folder = os.path.join(root if n % 5 else other, day, *([code] if code else []))
                    os.makedirs(folder, exist_ok=True)
                    stem = "_".join(x for x in (code, job, day.replace("-", ""), at, v) if x)
                    for tail in ("", "_original") if n % 4 == 0 else ("",):
                        f = os.path.join(folder, stem + tail + ".png")
                        cv2.imwrite(f, img) if n % 9 else open(f, "w").write("no picture")
                        t = 1.79e9 + 60 * n
                        os.utime(f, (t, t))
    opened = []
    D.open_in_explorer = lambda p: opened.append(["folder", os.path.relpath(p, OUT)])
    os.startfile = lambda p: opened.append(["picture", os.path.relpath(p, OUT)])
    dark = {"pass": theme.tone_text("pass"), "fail": theme.tone_text("fail")}
    tones = {QColor(c).name(): k for k, c in dark.items()}
    for s in range(3 if MORE else 14):
        folders = [[root], [root, other], []][s % 7 if s % 7 < 3 else 1]
        index = PictureIndex()
        d = D.FinderDialog(None, index, lambda: folders)
        d.show()
        loads = []
        came, load = [None], d.loader.load               # the picture read last: the one before stays up until then

        def reads(path, load=load, came=came, loads=loads):
            came[0] = None
            loads.append(path)
            load(path)
        d.loader.load = reads
        d.loader.loaded.connect(lambda path, _q, came=came: came.__setitem__(0, path))

        def settle():
            spin(lambda: not index.scanning)
            d._poll()
            d._status()
            spin(lambda: not d._load_timer.isActive())
            if d._shown_path:
                spin(lambda: came[0] == d._shown_path)
            app.processEvents()

        def state():
            m = d.model
            cell = lambda r, c, role=Qt.DisplayRole: m.data(m.index(r, c), role)
            tone = lambda r: tones[QColor(cell(r, 4, Qt.ForegroundRole)).name()] if cell(r, 4, Qt.ForegroundRole) is not None else ""
            cur = d.table.currentIndex()
            return {"rows": [[cell(r, c) for c in range(5)] for r in range(m.rowCount())], "tones": [tone(r) for r in range(m.rowCount())],
                    "tips": [os.path.relpath(cell(r, 0, Qt.ToolTipRole), OUT) for r in range(m.rowCount())], "current": cur.row() if cur.isValid() and d._shown_path else None,
                    "picture": d._pixmap is not None, "words": d.preview.text() if d._pixmap is None else "", "where": d.where.text(),
                    "path": os.path.relpath(d.where.toolTip(), OUT) if d._shown_path else "", "status": d.status.text().replace(OUT, "#"), "can": [d.openPic.isEnabled(), d.showFolder.isEnabled()]}
        settle()
        steps = [{"op": "open", "state": state()}]
        # the same picture chosen again, and Enter after the same code written another way
        plan = [("type", "SN1001"), ("enter", 0), ("type", "sn1001"), ("enter", 0), ("enter", 0), ("select", 0), ("select", 0), ("select", 1), ("select", 1), ("type", "SN1001"), ("enter", 0), ("select", 1), ("enter", 0),
                ("enter", 0), ("down", 0), ("down", 0), ("which", 1), ("enter", 0), ("which", 0), ("enter", 0), ("enter", 0), ("originals", 0), ("enter", 0), ("type", "nothing"), ("enter", 0), ("type", "SN1001"), ("enter", 0)] if MORE else []
        for k in range(len(plan) or 22):
            a, op = {}, plan[k][0] if MORE else R.choice(["type"] * 6 + ["which", "which", "originals", "enter", "enter", "down", "select", "select", "open", "folder"])
            del opened[:]
            if op == "type":
                a["text"] = plan[k][1] if MORE else R.choice(["", "SN1001", "sn100", "lot", "2026-12-22", "Side A", "gr", "nothing", " SN1002 ", "SN1001 side"])
                if a["text"] == d.query.text():
                    continue
                d.query.setText(a["text"])
            elif op == "which":
                a["i"] = plan[k][1] if MORE else R.randrange(3)
                d.which.setCurrentIndex(a["i"])
            elif op == "originals":
                d.originals.click()
                a["on"] = d.originals.isChecked()
            elif op == "enter":
                d.query.returnPressed.emit()
            elif op == "down":
                d._down()
            elif op == "select":
                if not d.model.rows:
                    continue
                a["row"] = min(plan[k][1], len(d.model.rows) - 1) if MORE else R.randrange(len(d.model.rows))
                d.table.selectRow(a["row"])
            elif op == "open":
                d._open_picture()
            else:
                d._show_in_folder()
            settle()
            steps.append(dict(a, op=op, opened=opened[:], state=state(), **{"loads": len(loads)} if MORE else {}))
        put("session", folders=[os.path.relpath(f, OUT) for f in folders], steps=steps)
        d.close()


# -------------------------------------------------------- advanced training
def train():
    from vision_station.ui import advanced_training as A
    asked, answers = asking([A])
    shots = [os.path.join(OUT, n) for n, _ in pictures(3, 640, 480)] + [os.path.join(OUT, "nowhere.png")]
    for v in [None, 0, .4, .5, 1.5, 59.5, 60, 61.49, 3599.6, 3600, 7322.2, 90000, -4]:
        put("time", v=v, out=A.fmt_time(v))
    for v in R.sample(range(3600, 200000), 150) if MORE else []:
        put("time", v=v, out=A.fmt_time(v))
    for v in [None, 0, .5, .12345, .9995, 1]:
        put("pct", v=v, out=A.pct(v))

    class Session:
        def __init__(self, rounds):
            self.rounds = self.live_test = rounds
            self.state, self.calls, self.yes, self.want_live_test = {}, [], True, False

        def snapshot(self):
            return dict(self.state, started=time.time() - 75)

        def take_round(self):
            self.calls.append(["take"])
            return self.yes

        def finish_capture(self, keep_earlier=None):
            self.calls.append(["train", keep_earlier])
            return self.yes

        def cancel(self):
            self.calls.append(["cancel"])
            return self.yes

    for s in range(60 if MORE else 200):
        se = Session(R.random() < .6)
        name = R.choice(["", "Side A"])
        base = {"done": False, "ok": False, "cancelled": False, "progress": 0.0, "stage": "capture", "message": "Starting", "detail": "", "eta_s": None, "waiting": False, "taken": 0, "earlier": 0,
                "last_picture": None, "can_cancel": True, "error": None, "result": None}
        se.state = dict(base)
        d = A.AdvancedTrainingDialog(None, se, name)
        d.setWindowModality(Qt.NonModal)
        d.show()
        d.timer.stop()
        app.processEvents()

        def state():
            seen = lambda w: w.isVisibleTo(d)
            grid = [[d.grid.itemAtPosition(r, c).widget() for c in (0, 1)] for r in range(d.grid.rowCount()) if d.grid.itemAtPosition(r, 0)]
            pm = d.thumb.pixmap()
            return {"title": d.title.text(), "job": d.job.text(), "stage": d.stage.text(), "progress": d.bar.value() / 1000, "percent": d.bar.format(), "elapsed": d.elapsed.text(), "left": d.left.text(),
                    "detail": d.detail.text(), "note": seen(d.note) and d.note.text() or None, "rounds": seen(d.roundBox) and d.roundHelp.text() or None,
                    "thumb": [pm.width(), pm.height()] if pm and not pm.isNull() else None, "earlier": d.keepEarlier.text(), "keep": d.keepEarlier.isChecked(),
                    "can_keep": d.keepEarlier.isEnabledTo(d.roundBox) if d.keepEarlier.text() else None, "train": d.trainBtn.text(), "can_train": d.trainBtn.isEnabledTo(d.roundBox),
                    "take": d.takeBtn.text(), "can_take": d.takeBtn.isEnabledTo(d.roundBox), "results": [[a.text(), b.text(), a.toolTip()] for a, b in grid],
                    "extra": d.extra.text() if seen(d.extra) else "", "cancel": seen(d.cancelBtn), "can_cancel": d.cancelBtn.isEnabledTo(d), "test": seen(d.testBtn), "ok": d.okBtn.text() if seen(d.okBtn) else "",
                    "open": d.isVisible(), "outcome": d.outcome, "live": se.want_live_test}
        steps = [{"op": "open", "state": state()}]
        for _ in range(14):
            a, op = {}, R.choice(["poll"] * 7 + ["take", "take", "train", "keep", "keep", "ask"] + ["cancel", "escape"] * (_ > 6) + ["end"] * (_ > 4) + (["ok", "test"] * 3 if d.outcome else []))
            se.calls, se.yes = [], R.random() < .75
            a["yes"] = se.yes
            del asked[:]
            answers[:] = [R.choice(["Yes", "No"])]
            if op == "poll" and not se.state["done"]:
                se.state = dict(base, progress=R.choice([0.0, .0004, .123, .5, .999, 1.0]), stage=R.choice(["capture", "capture", "train", "check"]), message=R.choice(["Taking pictures", "Teaching - round 3 of 40", ""]),
                                detail=R.choice(["", "4 of 12 pictures"]), eta_s=R.choice([None, 0, 95, 4000.4]), waiting=R.random() < .6, taken=R.choice([0, 6, 12]), earlier=R.choice([0, 0, 1, 30]),
                                last_picture=R.choice([None] + shots), can_cancel=R.random() < .8)
            elif op == "end":
                if se.state["done"]:
                    continue
                how = R.choice(["ok", "ok", "ok", "failed", "cancelled"])
                res = {"metrics": R.choice([{}, {"precision": .987, "recall": 1.0, "map50": .9949}]), "validation": R.choice([{}, {"found_share": .75, "missing_tried": 12, "missing_caught": 11}, {"found_share": 1.0, "missing_tried": 0}]),
                       "learned": R.choice([0, 7]), "checks": R.choice([0, 9]), "pictures": R.choice([0, 18]), "seconds": R.choice([None, 312.7, 4000]),
                       "skipped": R.choice([{}, {"b_1": "too small"}, {k: "too small" for k in "zyxwvu"}] if not MORE else [{k: "too small" for k in "zyxwvuts"[:n]} for n in (3, 4, 5, 6)]), "not_learned": R.choice([[], ["a_1"], ["b_1", "c"]]),
                       "failing": R.choice([{}, {"text_1": "NG"}, {k: 1 for k in "hgfedcba"}])}
                se.state = dict(base, done=True, ok=how == "ok", cancelled=how == "cancelled", progress=R.choice([.4, 1.0]), result=res if how == "ok" else None, error=R.choice(["The camera gave no picture", ""]) if how == "failed" else None)
            if op in ("poll", "end"):
                a["session"] = se.state
                if d.outcome is None:
                    d.poll()
                d.timer.stop()
            elif op == "take":
                if not d.takeBtn.isVisible() or not d.takeBtn.isEnabled():
                    continue
                d.takeBtn.click()
            elif op == "train":
                if not d.trainBtn.isVisible() or not d.trainBtn.isEnabled():
                    continue
                d.trainBtn.click()
            elif op == "keep":
                if not d.keepEarlier.isVisible() or not d.keepEarlier.isEnabled():
                    continue
                d.keepEarlier.click()
                a["on"] = d.keepEarlier.isChecked()
            elif op == "cancel":
                if d.outcome is not None or se.state["done"]:
                    continue
                a["said"] = d.cancel_now()
            elif op in ("ask", "escape"):
                if op == "ask" and not (d.cancelBtn.isVisible() and d.cancelBtn.isEnabled()):
                    continue
                d.cancelBtn.click() if op == "ask" else d.reject()
            elif op == "ok":
                d.okBtn.click()
            else:
                if not d.testBtn.isVisible():
                    continue
                d.testBtn.click()
            d.timer.stop()
            app.processEvents()
            steps.append(dict(a, op=op, asked=list(asked), calls=se.calls, state=state()))
            if not d.isVisible():
                break
        put("session", rounds=se.rounds, name=name, steps=steps)
        d.outcome = d.outcome or "failed"
        d.close()


# ------------------------------------------- pictures of every window
def looks():
    from types import SimpleNamespace as N
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QHBoxLayout, QWidget
    from vision_station import paths
    paths.MODELS, paths.APP_DIR = os.path.join(HOME, "models"), HOME
    from vision_station.core import imio
    from vision_station.core.picture_index import PictureIndex
    from vision_station.hardware.camera import CameraSettings
    from vision_station.ui import advanced_training as A, finder_dialog as D, live_view as W, main_window as V, part_finder_panel as P, picture_settings as S, settings_dialog, theme
    from vision_station.ui.display import VisionDisplay
    board = cv2.imread(os.path.join(SEEDED, "b1_640_0.png"))[20:300, 20:400].copy()
    found = os.path.join(os.path.dirname(OUT), "find", "results")
    assert os.path.isdir(found), "record find first"
    S.QThread.start = lambda _s: None
    settings_dialog.load_camera_settings = lambda *_: None

    class Cam:
        backend, last_error, settings, base_settings, info = "pylon", "", CameraSettings(), CameraSettings(), {"model": "a2A1920-51gcPRO", "serial": "USB0001"}
        _pylon_cam = N(exposure_range_us=lambda: (20.0, 1e6), gain_unit=lambda: CAMERAS["usb"])
        __init__ = lambda _s, *_: None
        is_alive = lambda _s: True
        get_frame = lambda _s: board
        call = lambda _s, f: f(N(gain_unit=lambda: CAMERAS["usb"]))
        update_settings = stop = lambda _s, *_: None
    V.open_camera = Cam
    keep = []

    def docked(panel, display, ed, name, wide=460):
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(display, 1)
        lay.addWidget(panel)
        panel.setFixedWidth(wide)
        w.setFixedSize(1100, 720)
        keep.append((w, ed, panel))
        shot(w, name)

    def shot(w, name):
        w.show()
        for _ in range(30):
            app.processEvents()
            time.sleep(.01)
        w.grab().save(os.path.join(OUT, "%s-%s.png" % (name, mode)))

    for mode in ("light", "dark"):
        theme.apply(app, mode)
        for kind in ("parts", "text"):
            ed = Editor(board)
            p = P.PartFinderPanel(ed, kind)
            docked(p, ed.display, ed, kind + "-empty")
            p.find()
            spin(lambda: p._job is None and not p._refilter.isActive())
            if p.table.rowCount() > 1:
                p.table.selectRow(1)
            if p.table.rowCount() > 2:
                p.table.cellClicked.emit(2, 0)
            shot(keep[-1][0], kind)
            keep[-1][0].hide()

        lamp = Lamp(True, 128)
        ed = QMainWindow()
        ed.pid, ed.display = "a", VisionDisplay(ed)
        ed.p = N(spec={"id": "a", "tools": [], "light_level": 128, "camera_exposure_ms": 20.0}, reference=board, path="")
        src = N(camera_index=0, colour={"black": 12, "white": 230, "saturation": 1.35}, uses_camera=lambda: True)
        ed.qb = N(station=N(sources={"a": src}, projects={"a": ed.p}, light=lamp, running=False), _settings=lambda: None)
        ed.show_live = lambda _n, img: ed.display.canvas.set_image(img)
        p = S.PictureSettingsPanel(ed)
        app.processEvents()
        app.processEvents()
        p._got(board)
        docked(p, ed.display, ed, "picture")
        keep[-1][0].hide()

        parent = QWidget()
        parent.station = N(light=lamp)
        lamp.hold("live")
        lamp.is_on = True
        w = W.LiveCameraWindow(Cam, QSettings(os.path.join(OUT, "live.ini"), QSettings.IniFormat), 0, parent)
        w.show()
        w._poll()
        w.timer.stop()
        keep.append((parent, w))
        shot(w, "live")
        w.hide()

        index = PictureIndex()
        d = D.FinderDialog(None, index, lambda: [found])
        d.show()
        spin(lambda: not index.scanning)
        d._poll()
        spin(lambda: not d._load_timer.isActive() and d.model.rowCount() > 0)
        d.table.selectRow(1)
        spin(lambda: not d._load_timer.isActive() and d._pixmap is not None)
        keep.append(d)
        shot(d, "find")
        d.hide()

        cv2.imwrite(os.path.join(OUT, "board.png"), board)
        base = {"done": False, "ok": False, "cancelled": False, "progress": 0.0, "stage": "capture", "message": "Taking pictures", "detail": "4 of 12 pictures", "eta_s": None, "waiting": True, "taken": 6,
                "earlier": 30, "last_picture": os.path.join(OUT, "board.png"), "can_cancel": True, "error": None, "result": None}
        done = dict(base, done=True, ok=True, progress=1.0, stage="check", waiting=False,
                    result={"metrics": {"precision": .987, "recall": 1.0, "map50": .9949}, "validation": {"found_share": .75, "missing_tried": 12, "missing_caught": 11}, "learned": 7, "checks": 9,
                            "pictures": 18, "seconds": 312.7, "skipped": {"b_1": "too small"}, "not_learned": ["a_1"], "failing": {"text_1": "NG"}})
        for name, rounds, now in (("train-pictures", True, base), ("train-teaching", False, dict(base, waiting=False, stage="train", progress=.5, message="Teaching - round 3 of 40", eta_s=95)), ("train-done", True, done)):
            d = A.AdvancedTrainingDialog(None, N(rounds=rounds, live_test=rounds, snapshot=lambda now=now: dict(now, started=time.time() - 75), cancel=lambda: True), "Side A")
            d.setWindowModality(Qt.NonModal)
            d.show()
            d.timer.stop()
            d.poll()
            d.timer.stop()
            keep.append(d)
            shot(d, name)
            d.hide()
    print("looks", len(os.listdir(OUT)))
    os._exit(0)


{"parts": parts, "picture": picture, "live": live, "find": find, "train": train, "looks": looks}[WHAT]()
flush()
os._exit(0)
