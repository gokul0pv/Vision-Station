"""Pictures of the real VisionDisplay in the states crates/vs-canvas/tests/look.rs
saves its own of, to lay beside them (python-*.png), and of the bare ImageCanvas
(pixels-*.png), which look.rs compares pixel by pixel.

    .check/qt/bin/python tools/look_canvas.py <vision-station> <folder> [scale]
"""
import os
import sys

os.environ["QT_QPA_PLATFORM"] = "offscreen"
if len(sys.argv) > 3:
    os.environ["QT_SCALE_FACTOR"] = sys.argv[3]
src, out = os.path.abspath(sys.argv[1]), sys.argv[2]
sys.dont_write_bytecode = True
sys.path.insert(0, src)

import numpy as np                                                     # noqa: E402
from PySide6.QtCore import QEvent, QPointF, Qt                         # noqa: E402
from PySide6.QtGui import QFont, QMouseEvent                                  # noqa: E402
from PySide6.QtWidgets import QApplication                             # noqa: E402

app = QApplication([])
from vision_station.ui import canvas, design, theme                    # noqa: E402
from vision_station.ui.canvas import ImageCanvas                       # noqa: E402
from vision_station.ui.display import VisionDisplay                    # noqa: E402

design.load_fonts()


class Font(QFont):
    """The name tags ask for Segoe UI, which only Windows has; Rust draws them in Inter."""

    def __init__(self, *a):
        super().__init__(*["Inter" if v == "Segoe UI" else v for v in a])


canvas.QFont = Font


def board(w, h):
    y, x = np.mgrid[0:h, 0:w]
    part = ((x // 160 + y // 160) % 3 != 0) & (x % 160 > 30) & (y % 160 > 50)
    n = (x * 7 + y * 13) % 17
    a, b = np.stack([150 + n, 160 + n, 165 + n], -1), np.stack([40 + n, 90 + n, 30 + n], -1)
    return np.where(part[..., None], a, b).astype(np.uint8)


def tool(i, **q):
    return {"id": i, "params": q}


def box(x, y, w, h, st):
    return {"kind": "poly", "points": [[x, y], [x + w, y], [x + w, y + h], [x, y + h]], "status": st, "role": "region"}


# the same as examples/window/ui.rs
TOOLS = [tool("Connector", roi=[180, 200, 300, 220]), tool("Screw", roi=[620, 180, 200, 200], shape="ellipse"),
         tool("Label", roi=[900, 480, 360, 160], angle=20),
         tool("Cable", roi=[200, 620, 340, 260], shape="polygon", points=[[200, 700], [380, 620], [540, 760], [420, 880], [230, 850]]),
         tool("Pad", roi=[700, 700, 120, 90], locked=True), tool("Off", roi=[1100, 120, 160, 120], enabled=False)]
RESULTS = [
    {"tool_id": "Connector", "status": "pass", "graphics": [box(180, 200, 300, 220, "pass")], "caption": ["OK"]},
    {"tool_id": "Screw", "status": "fail", "graphics": [{"kind": "circle", "points": [[720, 280], [790, 280]], "status": "fail"},
                                                       {"kind": "circle", "points": [[720, 280], [820, 280]], "status": "search"}],
     "caption": ["NG  Ø 3.25 mm", "expected: 4.00"]},
    {"tool_id": "Label", "status": "warn", "graphics": [{"kind": "rect", "points": [[700, 860], [900, 1040]], "status": "warn"}],
     "caption": ["NG  read: AB12"]},
    {"tool_id": "Cable", "status": "pass", "graphics": [{"kind": "line", "points": [[230, 700], [500, 800]], "status": "pass"}],
     "caption": ["OK  12.5 mm"]},
    {"tool_id": "Other", "status": "error", "graphics": [box(1000, 760, 200, 140, "error")], "caption": ["ERROR"]}]

for look in ("light", "dark"):
    theme.apply(app, look)
    d = VisionDisplay()
    img = board(1440, 1080)
    d.enable_drawing(True)
    d.set_records({"Reference": (img, []), "LastRun.InputImage": (img, RESULTS)}, "LastRun.InputImage")
    d.canvas.sync_regions(TOOLS, {"tools": RESULTS})
    d.resize(747, 624)
    d.show()

    def shot(name):
        app.processEvents()
        d.grab().save(os.path.join(out, "python-%s-%s.png" % (name, look)))

    def mouse(kind, x, y, held, button=Qt.NoButton):
        v = d.canvas.viewport()
        p = QPointF(d.canvas.mapFromScene(QPointF(x, y)))
        app.sendEvent(v, QMouseEvent(kind, p, QPointF(v.mapToGlobal(p.toPoint())), button, held, Qt.NoModifier))

    shot("plain")
    d.canvas.select_ids(["Connector"])
    shot("selected")
    d.canvas.select_ids(["Label"])
    shot("turned")
    d.canvas.select_ids(["Cable"])
    shot("polygon")
    d.canvas.select_ids(["Pad"])
    shot("locked")
    d.canvas.select_ids([t["id"] for t in TOOLS])
    shot("several")
    d.canvas.select_ids([])
    d.set_note("Showing the last inspection.", ("Show Teach picture", lambda: None))
    d._set_mode("draw_rect")
    mouse(QEvent.MouseButtonPress, 600, 450, Qt.LeftButton, Qt.LeftButton)
    mouse(QEvent.MouseMove, 725, 550, Qt.LeftButton)
    mouse(QEvent.MouseMove, 850, 650, Qt.LeftButton)
    shot("drawing")
    mouse(QEvent.MouseButtonRelease, 850, 650, Qt.NoButton, Qt.LeftButton)
    d.set_note(None)
    d._set_mode("draw_polygon")
    for x, y in ((600, 450), (850, 480), (800, 650)):
        mouse(QEvent.MouseButtonPress, x, y, Qt.LeftButton, Qt.LeftButton)
        mouse(QEvent.MouseButtonRelease, x, y, Qt.NoButton, Qt.LeftButton)
    mouse(QEvent.MouseMove, 640, 640, Qt.NoButton)
    shot("tracing")
    d._set_mode("select")
    d.canvas.show_grid = True
    d.canvas.select_ids(["Screw"])
    d.canvas.zoom_100()
    for _ in range(11):
        d.canvas.zoom(1.25)
    shot("grid")
    d.hide()

# ---- the bare canvas
theme.apply(app, "light")
c = ImageCanvas()
c._corners.hide()
img = board(1440, 1080)
c.resize(720, 540)
c.show()
c.set_image(img, False)
c.sync_regions(TOOLS, {"tools": RESULTS})
c.draw_results(RESULTS)


def pixels(name):
    app.processEvents()
    if getattr(c, "_ants", None):
        c._ants.stop()
    c.viewport().grab().save(os.path.join(out, "pixels-%s.png" % name))


def point(kind, x, y, held, button=Qt.NoButton, mods=Qt.NoModifier):
    v = c.viewport()
    p = QPointF(c.mapFromScene(QPointF(x, y)))
    app.sendEvent(v, QMouseEvent(kind, p, QPointF(v.mapToGlobal(p.toPoint())), button, held, mods))


pixels("plain")
for t in TOOLS:
    c.select_ids([t["id"]])
    pixels(t["id"].lower())
c.select_ids([t["id"] for t in TOOLS])
pixels("several")
c.select_ids([])
point(QEvent.MouseButtonPress, 330, 300, Qt.LeftButton, Qt.LeftButton)
point(QEvent.MouseMove, 380, 330, Qt.LeftButton)
point(QEvent.MouseMove, 402, 402, Qt.LeftButton)
pixels("moving")
point(QEvent.MouseButtonRelease, 402, 402, Qt.NoButton, Qt.LeftButton)
c.sync_regions(TOOLS, {"tools": RESULTS})
c.select_ids([])
c.show_search = False
c.label_policy = "none"
c.draw_results(RESULTS)
pixels("bare")
c.show_search, c.label_policy = True, "smart"
c.draw_results(RESULTS)
c.set_mode("draw_ellipse")
point(QEvent.MouseButtonPress, 600, 450, Qt.LeftButton, Qt.LeftButton)
point(QEvent.MouseMove, 850, 650, Qt.LeftButton)
pixels("ellipse")
point(QEvent.MouseButtonRelease, 850, 650, Qt.NoButton, Qt.LeftButton)
c.set_mode("draw_polygon")
for x, y in ((600, 450), (850, 480), (800, 650)):
    point(QEvent.MouseButtonPress, x, y, Qt.LeftButton, Qt.LeftButton)
    point(QEvent.MouseButtonRelease, x, y, Qt.NoButton, Qt.LeftButton)
pixels("tracing")
c.set_mode("select")
c.show_grid = True
c.select_ids(["Screw"])
c.zoom_to_selection()
pixels("near")
for _ in range(8):
    c.zoom(1.25)
pixels("grid")
