"""Draws the Python app's controls, one by one, in every state, light and dark,
for crates/vs-ui to be compared with (tests/controls.rs has the same names).

    QT_QPA_PLATFORM=offscreen .check/qt/bin/python tools/record_controls.py <Python app's folder> <vs-ui folder> [picture folder]

Writes <vs-ui>/tests/cases/controls.json -- for each control and state the box
of what is drawn, and the colours at a few points of it -- and, when asked,
the pictures. Then <vs-ui>/tests/cases/keys.json: what random keys do to them."""
import json
import os
import random
import sys

os.environ["QT_QPA_PLATFORM"] = "offscreen"
# On a Mac Qt takes 72 dots an inch as normal and draws the style's own sizes
# (icons, spacings) 4/3 as large as Windows does. So: 72, with all point sizes
# made 4/3 as large, gives Windows' sizes and the same letters.
os.environ["QT_FONT_DPI"] = "72" if sys.platform == "darwin" else "96"
SRC, OUT = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
PICS = os.path.abspath(sys.argv[3]) if len(sys.argv) > 3 else None
sys.path.insert(0, SRC)
sys.dont_write_bytecode = True
from PySide6.QtCore import QPoint, QPointF, QSize, Qt
from PySide6.QtGui import QImage, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFrame, QHBoxLayout, QLabel, QLineEdit,
                               QListWidget, QListWidgetItem, QMenu, QMenuBar, QProgressBar, QPushButton, QRadioButton, QSlider,
                               QSpinBox, QTabBar, QTableWidgetItem, QToolButton, QTreeWidget, QTreeWidgetItem, QWidget)

app = QApplication([])
app.setCursorFlashTime(0)
from vision_station.ui import design, icons, simple_view, theme
from vision_station.ui.widgets import EmptyStateTable, read_only_table

design.load_fonts()
if sys.platform == "darwin":
    import re
    design.STYLESHEET = re.sub(r"(\d+)pt;", lambda m: "%gpt;" % (int(m[1]) * 4 / 3), design.STYLESHEET)
    design.TYPE.update({k: v * 4 / 3 for k, v in design.TYPE.items()})
    design.BASE_PT *= 4 / 3
CW, CH = 260, 60                    # a cell; the control stands at 10, 10
ALL = ("rest", "hover", "pressed", "focus", "disabled")
CELLS = []


def cell(name, states=("rest",), size=None, at=(CW, CH), points=((9, 4),)):
    """points: where colours are read, from the drawn box's corner; below 0
    from its far side; None: the middle."""
    def add(make):
        CELLS.append((name, make, states, size, at, points))
        return make
    return add


def named(w, name, **props):
    w.setObjectName(name)
    for k, v in props.items():
        w.setProperty(k, v)
    return w


def button(text="Secondary", icon=None, flat=False, checked=False, name="", **props):
    b = named(QPushButton(text), name, **props)
    b.setFlat(flat)
    if flat:
        b.setProperty("flat", True)
    if icon:
        b.setIcon(icons.icon(icon))
    if checked:
        b.setCheckable(True)
        b.setChecked(True)
    return b


def bar_tool(icon):
    f = named(QFrame(), "floatBar")
    f.setStyleSheet("QFrame#floatBar { background: transparent; border: 0; }")
    h = QHBoxLayout(f)
    h.setContentsMargins(0, 0, 0, 0)
    b = tool("", icon)
    h.addWidget(b)
    f.hovered = b
    return f


def tool(text="", icon=None, name="", size=18, checked=False, menu=False, **props):
    b = named(QToolButton(), name, **props)
    if menu:
        b.setPopupMode(QToolButton.MenuButtonPopup)
        b.setMenu(QMenu(b))
    if icon:
        b.setIcon(icons.icon(icon))
        b.setIconSize(QSize(size, size))
    if text:
        b.setText(text)
        b.setToolButtonStyle(Qt.ToolButtonTextBesideIcon if icon else Qt.ToolButtonTextOnly)
    if checked:
        b.setCheckable(True)
        b.setChecked(True)
    return b


FILL, EDGE = ((9, 4),), ((9, 4), (None, 0))   # inside; and on its border, where that has a colour
cell("button", ("rest", "hover", "pressed", "disabled"))(lambda: button())
cell("button", ("focus",), points=EDGE)(lambda: button())
cell("primary", ("rest", "hover", "pressed", "focus"), points=EDGE)(lambda: button("Primary", name="primaryButton"))
cell("primary", ("disabled",))(lambda: button("Primary", name="primaryButton"))
cell("flat", ("rest", "hover", "disabled"), points=())(lambda: button("Flat", flat=True))
cell("button-checked", points=EDGE)(lambda: button("Checked", checked=True))
cell("button-icon")(lambda: button("Save", "save"))
cell("link", ("rest",), points=())(lambda: button("Open in Tool Editor", name="linkButton"))
cell("choice-big", ("rest", "hover"), size=(240, 70), at=(CW, 90), points=EDGE)(
    lambda: button("Open a project\nOne already set up", "open", name="bigChoice"))
cell("tool-text", ("rest", "hover", "pressed", "disabled"), points=())(lambda: tool("Continuous", "run_continuous"))
cell("tool-icon", ("hover", "pressed"))(lambda: tool("", "grid"))
cell("tool-checked")(lambda: tool("", "grid", checked=True))
cell("tool-tile", ("rest", "hover"))(lambda: tool("", "open", name="toolbarIcon"))
cell("run", ("rest", "hover", "pressed", "disabled"))(lambda: tool("Run", "run", name="accentButton"))
cell("run-menu")(lambda: tool("Run", "run", name="accentButton", menu=True))
cell("tool-words", ("hover",))(lambda: tool("Fit"))
cell("tool-bar", ("hover",))(lambda: bar_tool("fit"))
cell("running", points=((9, 4), (26, 17)))(lambda: tool("Stop", "stop", name="runningButton", checked=True))

W = 180


@cell("field", ("rest", "hover"), (W, 0))
@cell("field", ("focus", "disabled"), (W, 0), points=EDGE)
def _():
    return QLineEdit("LED panel rev C")


@cell("field-empty", ("rest",), (W, 0))
def _():
    e = QLineEdit()
    e.setPlaceholderText("192.168.0.10")
    return e


@cell("field-invalid", ("rest",), (W, 0), points=EDGE)
def _():
    return named(QLineEdit("not good"), "", invalid=True)


@cell("number", ("rest", "hover"), (110, 0))
@cell("number", ("focus", "disabled"), (110, 0), points=EDGE)
def _():
    s = QSpinBox()
    s.setRange(0, 255)
    s.setValue(150)
    return s


@cell("number-unit", ("rest",), (120, 0))
def _():
    s = QDoubleSpinBox()
    s.setRange(0, 1000)
    s.setValue(1.5)
    s.setSuffix(" ms")
    return s


@cell("number-special", ("rest",), (120, 0))
def _():
    s = QDoubleSpinBox()
    s.setRange(0, 1000)
    s.setSpecialValueText("Maximum")
    s.setSuffix(" fps")
    return s


@cell("list-drop", ("rest", "hover"), (160, 0))
@cell("list-drop", ("focus", "disabled"), (160, 0), points=EDGE)
def _():
    c = QComboBox()
    c.addItems(["hsv_v", "grey", "red"])
    return c


def ticks(kind, text, on):
    c = kind(text)
    if on is None:
        c.setTristate(True)
        c.setCheckState(Qt.PartiallyChecked)
    else:
        c.setChecked(on)
    return c


cell("check-on", ("rest", "disabled"), points=((4, 4),))(lambda: ticks(QCheckBox, "Ticked", True))
cell("check-off", ("rest",), points=((9, 9), (1, 9), (2, 9), (9, 1)))(lambda: ticks(QCheckBox, "Empty", False))
cell("check-some", points=((4, 4),))(lambda: ticks(QCheckBox, "Some", None))
cell("radio-on", ("rest", "disabled"), points=((9, 9),))(lambda: ticks(QRadioButton, "Free run", True))
cell("radio-off", points=((9, 9), (1, 9), (3, 9)))(lambda: ticks(QRadioButton, "Trigger", False))
cell("switch-on", ("rest", "focus", "disabled"), points=((8, 11), (-10, 11)))(lambda: design.make_switch(True))
cell("switch-on", ("rest",), points=((8, 11), (-10, 11), (-2, 10), (-4, 10), (-18, 10), (-21, 10)))(lambda: design.make_switch(True))
cell("switch-off", ("rest", "disabled"), points=((9, 11), (-8, 11), (1, 10), (3, 10), (17, 10), (20, 10)))(lambda: design.make_switch(False))


@cell("slider", ("rest", "disabled"), (W, 24), points=((4, None), (-4, None)))
def _():
    s = QSlider(Qt.Horizontal)
    s.setRange(0, 100)
    s.setValue(40)
    return s


@cell("progress", ("rest",), (W, 6), points=((8, 3), (-8, 3)))
def _():
    p = QProgressBar()
    p.setValue(60)
    p.setTextVisible(False)
    return p


@cell("modes", ("rest",), None, (360, 70), points=((4, 12), (12, 8)))
def _():
    return simple_view.ModeSwitch()


def label(text, name="", **props):
    return named(QLabel(text), name, **props)


for n, w in (("words-body", lambda: label("Body text, 9.75 points")), ("words-title", lambda: label("Settings page", "prefTitle")),
             ("words-page", lambda: label("Page title", "pageTitle")), ("words-section", lambda: label("Buttons", "sectionTitle")),
             ("words-caption", lambda: label("Caption", "caption")), ("words-hint", lambda: label("A hint", "hint")),
             ("words-status", lambda: label("Connected", "statusLine", tone="pass"))):
    cell(n, points=())(w)
for tone in ("pass", "fail", "warn", "idle"):
    cell("badge-" + tone, points=((None, 1), (0, 0), (-1, -1)))(lambda tone=tone: label("ACCEPT", badge="true", tone=tone))
    cell("pill-" + tone, points=((None, 1),))(lambda tone=tone: label("ACCEPT", pill="true", tone=tone))


@cell("kpi")
def _():
    from vision_station.ui.main_window import KpiCard
    f = KpiCard("Yield")
    f.set("98.6%", "pass")
    return f


@cell("tabs", points=((9, 4),))
def _():
    t = QTabBar()
    for s in ("Settings", "Region"):
        t.addTab(s)
    return t


@cell("menu-bar", ("rest",), (CW - 20, 31), points=((-4, 4), (-4, -1)))
def _():
    m = QMenuBar()
    m.setNativeMenuBar(False)
    for s in ("File", "Run", "Help"):
        m.addMenu(s)
    return m


@cell("menu", ("rest",), at=(CW, 200), points=((None, 0), (9, 4)))
def _():
    m = QMenu()
    for s, i in (("Open...", "open"), ("Save", "save")):
        m.addAction(icons.icon(i), s)
    m.addSeparator()
    m.addAction("Exit").setEnabled(False)
    m.setWindowFlags(Qt.Widget)
    return m


@cell("rows", ("rest",), (240, 110), (CW, 130), points=((15, 19), (28, 19), (9, 4), (None, 0), (9, 40), (3, 50), (-6, 36), (-6, 38), (-6, 71), (-6, 74)))
def _():
    w = QListWidget()
    for s in ("Fan front", "LED panel rev C", "Not trained"):
        w.addItem(QListWidgetItem(icons.icon("job"), s))
    w.setCurrentRow(1)
    return w


@cell("tree", ("rest",), (240, 130), (CW, 150), points=((9, 4), (3, 50), (-6, 36), (-6, 38), (-6, 71), (-6, 74)))
def _():
    w = QTreeWidget()
    w.setHeaderHidden(True)
    w.setIconSize(QSize(16, 16))
    a = QTreeWidgetItem(["locate_part"])
    w.addTopLevelItem(a)
    for s in ("scale", "led_row"):
        a.addChild(QTreeWidgetItem([s]))
    for i in (a, a.child(0), a.child(1)):
        i.setIcon(0, icons.icon("job"))
    a.setExpanded(True)
    w.setCurrentItem(a.child(0))
    return w


@cell("sidebar", ("rest",), (240, 110), (CW, 130), points=())
def _():
    w = named(QListWidget(), "sidebarList")
    w.setIconSize(QSize(18, 18))
    for s in ("Run View", "Production History", "LED panel rev C"):
        w.addItem(QListWidgetItem(icons.icon("job"), s))
    w.setCurrentRow(1)
    return w


@cell("table", ("rest",), (240, 130), (CW, 150), points=((9, 4), (None, 0), (-6, 30), (-6, 31), (-6, 32), (-6, 61), (-6, 62), (-6, 91), (-6, 92)))
def _():
    t = read_only_table(EmptyStateTable(2, 2, ""))
    t.setHorizontalHeaderLabels(["Value", "Reading"])
    for r, (a, b) in enumerate((("count", "4"), ("threshold", "128"))):
        t.setItem(r, 0, QTableWidgetItem(a))
        t.setItem(r, 1, QTableWidgetItem(b))
    return t


@cell("form", ("rest",), (380, 0), (400, 230), points=((9, 40), (None, 18), (None, 19), (None, 67), (None, 108), (None, 109)))
def _():
    g = design.FormGroup("Connection", footer="An IP address always works.")
    e = QLineEdit("192.168.0.10")
    e.setFixedWidth(180)
    g.add_row("Address", e, help="The camera's IP address")
    g.add_row("Trigger from the line", design.make_switch(True))
    return g.widget


# what stands inside these (icon and words): left, top, right, bottom left out of the control's box (frame, arrows)
INSIDE = {"choice-big": (4, 4, 4, 4), "button-icon": (4, 4, 4, 4), "run": (4, 4, 4, 4), "number-unit": (4, 4, 28, 4), "number-special": (4, 4, 28, 4)}


def inside(img, box, cut):
    x0, y0, x1, y1 = box[0] + cut[0], box[1] + cut[1], box[0] + box[2] - cut[2], box[1] + box[3] - cut[3]
    rgb = lambda x, y: (lambda c: (c.red(), c.green(), c.blue()))(img.pixelColor(x, y))
    fill = rgb(x0, y0)
    hit = [(x, y) for y in range(y0, y1) for x in range(x0, x1) if max(abs(a - b) for a, b in zip(rgb(x, y), fill)) > 60]
    xs, ys = [h[0] for h in hit], [h[1] for h in hit]
    return [min(xs) - box[0], min(ys) - box[1], max(xs) - min(xs) + 1, max(ys) - min(ys) + 1]


def drawn(img, page):
    """Left, top, width, height of what differs from the page."""
    w, h, d = img.width(), img.height(), bytes(img.constBits())
    xs, ys = [], []
    for y in range(h):
        row = d[y * img.bytesPerLine():y * img.bytesPerLine() + 4 * w]
        hit = [x for x in range(w) if max(abs(row[4 * x + k] - page[k]) for k in range(3)) > 3]
        if hit:
            ys.append(y)
            xs += [hit[0], hit[-1]]
    return [min(xs), min(ys), max(xs) - min(xs) + 1, max(ys) - min(ys) + 1] if xs else [0, 0, 0, 0]


out = {}
for mode in ("light", "dark"):
    theme.apply(app, mode)
    t = theme._state["tokens"]
    for name, make, states, size, at, points in CELLS:
        for state in states:
            page = QWidget()
            page.setObjectName("prefContent")
            page.setAttribute(Qt.WA_StyledBackground, True)
            page.setFocusPolicy(Qt.StrongFocus)
            page.setFixedSize(*at)
            w = make()
            w.setParent(page)
            w.adjustSize()
            hint = w.sizeHint()
            sz = size or (0, 0)
            w.resize(sz[0] or w.width(), sz[1] or (w.heightForWidth(sz[0]) if w.hasHeightForWidth() and sz[0] else hint.height()))
            w.move(10, 10)
            w.setEnabled(state != "disabled")
            page.show()
            w.show()
            if isinstance(w, (QListWidget, QTreeWidget)):   # its rows were laid out before the style reached them
                w.doItemsLayout()
            page.activateWindow()
            (w if state == "focus" else page).setFocus(Qt.TabFocusReason)
            if state in ("hover", "pressed"):
                over = getattr(w, "hovered", w)
                over.setMouseTracking(True)            # a Mac's push button wants to feel it move
                for d in (3, 2):
                    QTest.mouseMove(over, QPoint(over.width() // 2, over.height() // d))
            else:                       # the pointer stayed where the last one had it
                QTest.mouseMove(page, QPoint(at[0] - 2, at[1] - 2))
            if state == "pressed" and hasattr(w, "setDown"):
                w.setDown(True)
            for _i in range(3):
                app.processEvents()
            if state in ("hover", "pressed"):
                getattr(w, "hovered", w).setAttribute(Qt.WA_UnderMouse, True)
                w.update()
            img = page.grab().toImage().convertToFormat(QImage.Format_RGB32)
            corner = img.pixelColor(1, 1)
            box = drawn(img, (corner.blue(), corner.green(), corner.red()))
            read = []
            for px, py in points:
                x = box[0] + (box[2] // 2 if px is None else px if px >= 0 else box[2] + px)
                y = box[1] + (box[3] // 2 if py is None else py if py >= 0 else box[3] + py)
                c = img.pixelColor(x, y)
                read.append([px, py, [c.red(), c.green(), c.blue()]])
            out["%s/%s/%s" % (mode, name, state)] = {"box": box, "size": [w.width(), w.height()], "cell": list(at), "colours": read}
            if name in INSIDE:
                out["%s/%s/%s" % (mode, name, state)]["inside"] = list(INSIDE[name]) + inside(img, box, INSIDE[name])
            if PICS:
                d = os.path.join(PICS, mode)
                os.makedirs(d, exist_ok=True)
                img.save(os.path.join(d, "%s-%s.py.png" % (name, state)))
            page.hide()
            page.deleteLater()
with open(os.path.join(OUT, "tests", "cases", "controls.json"), "w") as f:
    f.write("{\n" + ",\n".join("%s:%s" % (json.dumps(k), json.dumps(v, separators=(",", ":"))) for k, v in out.items()) + "\n}\n")

# ------------------------------------------------------------------ keys
# each control under a random hand: its value after every key
R = random.Random(1223)
KEYS = {"Up": Qt.Key_Up, "Down": Qt.Key_Down, "PageUp": Qt.Key_PageUp, "PageDown": Qt.Key_PageDown, "Home": Qt.Key_Home,
        "End": Qt.Key_End, "Left": Qt.Key_Left, "Right": Qt.Key_Right, "Enter": Qt.Key_Return, "Back": Qt.Key_Backspace, "Space": Qt.Key_Space}


def spin(lo, hi, step, decimals, start):
    s = QDoubleSpinBox() if decimals else QSpinBox()
    if decimals:
        s.setDecimals(decimals)
    s.setRange(lo, hi)
    s.setSingleStep(step)
    s.setValue(start)
    return s, s.value


def bar(lo, hi, step, start):
    s = QSlider(Qt.Horizontal)
    s.setRange(lo, hi)
    s.setSingleStep(step)
    s.setPageStep(10 * step)
    s.setValue(start)
    return s, s.value


def drop(n, start):
    c = QComboBox()
    c.addItems(["choice %d" % i for i in range(n)])
    c.setCurrentIndex(start)
    return c, c.currentIndex


def rows(n, off):
    w = QListWidget()
    w.addItems(["row %d" % i for i in range(n)])
    for i in off:
        w.item(i).setFlags(Qt.NoItemFlags)
    w.setCurrentRow(0)
    return w, w.currentRow


STEPS = ["Up", "Down", "PageUp", "PageDown"]
TYPED = STEPS + ["Enter", "Back", "Back", ".", "-"] + list("0123456789") * 2
plays = []
for kind, make, args, keys in (
        ("number", spin, (0, 255, 1, 0, 150), TYPED), ("number", spin, (-180, 180, 1, 2, 0), TYPED), ("number", spin, (10, 50, 5, 0, 20), TYPED),
        ("number", spin, (0, 1, 0.05, 2, 0.7), TYPED), ("slider", bar, (0, 100, 1, 40), STEPS + ["Left", "Right", "Home", "End"]),
        ("slider", bar, (-30, 30, 5, 0), STEPS + ["Left", "Right", "Home", "End"]), ("choice", drop, (4, 0), STEPS + ["Home", "End"]),
        ("choice", drop, (30, 12), STEPS + ["Home", "End"]), ("rows", rows, (12, (3, 4, 11)), ["Up", "Down", "Down", "Home", "End"]),
        ("tick", lambda: (lambda c: (c, lambda: int(c.isChecked())))(QCheckBox("Tick")), (), ["Space", "Enter"]),
        ("switch", lambda: (lambda c: (c, lambda: int(c.isChecked())))(design.make_switch(False)), (), ["Space", "Enter"])):
    for _i in range(25 if kind == "number" else 8):
        page = QWidget()
        page.setFixedSize(400, 300)
        w, value = make(*args)
        w.setParent(page)
        w.resize(200, 280 if kind == "rows" else 30)
        page.show()
        page.activateWindow()
        page.setFocus()
        app.processEvents()                     # active first: only then the focus comes as by Tab
        w.setFocus(Qt.TabFocusReason)
        app.processEvents()
        seen = []
        for _k in range(14):
            k = R.choice(keys)
            QTest.keyClick(w, KEYS[k]) if k in KEYS else QTest.keyClicks(w, k)
            seen.append([k, value()])
        plays.append([kind, args, seen])
        page.hide()
        page.deleteLater()
# the slider under a random mouse: clicks beside the knob, drags from it, the wheel
for lo, hi, start in ((0, 100, 40), (0, 255, 128), (-180, 180, 0)):
    for _i in range(12):
        page = QWidget()
        page.setFixedSize(400, 300)
        w, value = bar(lo, hi, 1, start)
        w.setParent(page)
        w.resize(200, 24)
        page.show()
        app.processEvents()
        seen = []
        for _k in range(8):
            what, x = R.choice(["click", "drag", "wheel"]), R.randint(0, 199)
            knob = (2 * (w.value() - lo) * 182 + hi - lo) // (2 * (hi - lo))
            if what == "click":
                QTest.mouseClick(w, Qt.LeftButton, Qt.NoModifier, QPoint(x, 12))
                seen.append([[what, x], value()])
            elif what == "drag":
                at = knob + R.randint(1, 16)
                QTest.mousePress(w, Qt.LeftButton, Qt.NoModifier, QPoint(at, 12))
                QTest.mouseMove(w, QPoint(x, 12))
                QTest.mouseRelease(w, Qt.LeftButton, Qt.NoModifier, QPoint(x, 12))
                seen.append([[what, at, x], value()])
            else:
                up = R.choice([1, -1])
                p = QPointF(100, 12)
                QApplication.sendEvent(w, QWheelEvent(p, QPointF(w.mapToGlobal(p.toPoint())), QPoint(), QPoint(0, 120 * up), Qt.NoButton,
                                                      Qt.NoModifier, Qt.NoScrollPhase, False))
                seen.append([[what, up], value()])
        plays.append(["slider", [lo, hi, 1, start], seen])
        page.hide()
        page.deleteLater()
with open(os.path.join(OUT, "tests", "cases", "keys.json"), "w") as f:
    f.write("[\n" + ",\n".join(json.dumps(p, separators=(",", ":")) for p in plays) + "\n]\n")
print(sum(len(p[2]) for p in plays), "keys and mouse moves")
print(len(out), "pictures of", len(CELLS), "controls")
