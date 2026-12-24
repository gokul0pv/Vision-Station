"""Drives the real ImageCanvas (offscreen) with made-up mouse, wheel and key
events and writes what it did, for crates/vs-canvas/tests/python.rs.

    QT_QPA_PLATFORM=offscreen .check/qt/bin/python tools/record_canvas.py <vision-station> <out.json> [cases] [seed]
"""
import json
import math
import os
import random
import sys

os.environ["QT_QPA_PLATFORM"] = "offscreen"
src, out = os.path.abspath(sys.argv[1]), sys.argv[2]
CASES = int(sys.argv[3]) if len(sys.argv) > 3 else 300
SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 23
sys.dont_write_bytecode = True
sys.path.insert(0, src)

import numpy as np                                                     # noqa: E402
from PySide6 import QtWidgets                                          # noqa: E402
from PySide6.QtCore import QEvent, QPointF, Qt                         # noqa: E402
from PySide6.QtGui import (QFont, QFontDatabase, QIcon, QKeyEvent,     # noqa: E402
                           QMouseEvent, QWheelEvent)
from PySide6.QtCore import QPoint, QRectF                                      # noqa: E402

app = QtWidgets.QApplication([])
for w in ("Regular", "Medium", "SemiBold", "Bold"):
    QFontDatabase.addApplicationFont(os.path.join(src, "assets/fonts/Inter-%s.ttf" % w))
app.setFont(QFont("Inter"))

from vision_station.ui import canvas as cv, icons                      # noqa: E402
from vision_station.ui.part_finder_panel import EditableBox            # noqa: E402

icons.icon = lambda *a, **k: QIcon()
cv.SYNC_PIXELS = 10 ** 12          # always reduced at once: no result hangs on a thread
HELD = [Qt.NoModifier]
cv.QApplication_mods = lambda: HELD[0]
MENU = {}


class Menu(QtWidgets.QMenu):
    """Notes its lines instead of opening, and chooses one."""

    def exec(self, *_a):
        def lines(m):
            return [["-"] if a.isSeparator() else
                    [a.text(), a.isEnabled(), lines(a.menu()) if a.menu() else None] for a in m.actions()]
        MENU["lines"] = lines(self)
        flat = [a for a in self.actions() if not a.isSeparator() and not a.menu()]
        subs = [a for m in self.actions() if m.menu() for a in m.menu().actions() if not a.isSeparator()]
        i = MENU["pick"]
        if i is not None:
            a = next(a for a in flat + subs if a.text() == i) if isinstance(i, str) else (flat + subs)[i % len(flat + subs)]
            if a.isEnabled():
                MENU["picked"] = a.text()
                a.trigger()


QtWidgets.QMenu = Menu
MODS = {"s": Qt.ShiftModifier, "c": Qt.ControlModifier, "a": Qt.AltModifier}
BUTTONS = {"l": Qt.LeftButton, "r": Qt.RightButton, "m": Qt.MiddleButton}
KEYS = {"space": Qt.Key_Space, "left": Qt.Key_Left, "right": Qt.Key_Right, "up": Qt.Key_Up,
        "down": Qt.Key_Down, "pageup": Qt.Key_PageUp, "pagedown": Qt.Key_PageDown,
        "return": Qt.Key_Return, "escape": Qt.Key_Escape, "delete": Qt.Key_Delete,
        "backspace": Qt.Key_Backspace, "[": Qt.Key_BracketLeft, "]": Qt.Key_BracketRight,
        "=": Qt.Key_Equal, "+": Qt.Key_Plus, "-": Qt.Key_Minus}
KEYS.update({c: getattr(Qt, "Key_" + c) for c in "ADVHREPZ012X"})
CURSORS = {Qt.ArrowCursor: "Arrow", Qt.CrossCursor: "Cross", Qt.OpenHandCursor: "OpenHand",
           Qt.ClosedHandCursor: "ClosedHand", Qt.SizeAllCursor: "SizeAll", Qt.SizeHorCursor: "SizeHor",
           Qt.SizeVerCursor: "SizeVer", Qt.SizeFDiagCursor: "SizeFDiag", Qt.SizeBDiagCursor: "SizeBDiag",
           Qt.BitmapCursor: "Rotate"}


def mods(s):
    m = Qt.NoModifier
    for ch in s:
        m |= MODS[ch]
    return m


def picture(w, h, grey, k):
    y, x = np.mgrid[0:h, 0:w]
    g = ((x * 7 + y * 13 + k) % 256).astype(np.uint8)
    return g if grey else np.stack([g, ((x + y * 3 + k) % 256).astype(np.uint8), ((x * 5 + y) % 251).astype(np.uint8)], -1)


class Case:
    def __init__(self, rng):
        self.r, self.steps = rng, []
        self.c = c = cv.ImageCanvas()
        self.log = []
        for name in ("geometryCommitted", "liveGeometry", "selectionChanged", "duplicateRequested",
                     "deleteRequested", "angleChanged", "polygonCommitted", "shapeDrawn", "zoomChanged",
                     "pixelInfo", "editBegan", "labelAdded", "labelsEdited", "statusText", "lockChanged",
                     "modeChanged", "escaped", "deleteNothing", "arranged"):
            getattr(c, name).connect(lambda *a, n=name: self.log.append([n, *json.loads(json.dumps(a))]))
        self.extras, self.down, self.at, self.tools = [], "", (5.0, 5.0), []
        self.n = self.unsure = 0

    # -- what is recorded after every step
    def state(self):
        c = self.c

        def item(it):
            sel = it.isSelected()
            if isinstance(it, cv.PolygonItem):
                return [it.tool_id, "polygon", it.points(), sel]
            r = it.rect()
            return [it.tool_id, it.region_shape, [it.x(), it.y(), r.width(), r.height(), it.angle], sel]
        L = c._picture_long()
        tags = []
        for tid, it in c.regions.items():
            if getattr(it, "caption", None):
                r = cv.result_tag_rect(it.local_rect(), it.caption, it._cap_long, getattr(it, "_cap_floor", 0.0))[0]
                tags.append([tid, r.x() + it.x(), r.y() - getattr(it, "_cap_lift", 0.0) + it.y(), r.width(), r.height()])
        for tid, t in getattr(c, "_tags", {}).items():
            if t.isVisible():
                r = cv.result_tag_rect(t._rect, t._lines, L, t._floor)[0]
                tags.append([tid, r.x(), r.y() - t._lift, r.width(), r.height()])
        d = c._draft
        draft = None
        if d is not None:
            draft = [d.line().x1(), d.line().y1(), d.line().x2(), d.line().y2()] if hasattr(d, "line") else \
                [d.rect().x(), d.rect().y(), d.rect().width(), d.rect().height()]
        hud = None
        if c._hud is not None and c._hud[0].isVisible():
            hud = [c._hud[1].text(), c._hud[0].x(), c._hud[0].y()]
        g = [[ln.line().x1(), ln.line().y1()] for ln in c.guides]
        band = c.rubberBandRect()
        return {
            "k": c.transform().m11(), "o": [c.mapToScene(QPoint(0, 0)).x(), c.mapToScene(QPoint(0, 0)).y()],
            "regions": [item(i) for i in c.regions.values()], "labels": [item(i) for i in c.labels],
            "boxes": [[b.rect().x(), b.rect().y(), b.rect().width(), b.rect().height(), b.angle] for b in self.extras],
            "cursor": CURSORS.get(c.viewport().cursor().shape(), "?"), "mode": c.mode, "fit": c.fit_mode,
            "tags": tags, "draft": draft, "pending": [list(v) for v in c._poly_pending], "hud": hud, "guides": g,
            "line": c._line_label.text() if c._line_label is not None else "",
            "band": None if band.isNull() else [band.x(), band.y(), band.width(), band.height()],
            "named": [i.tool_id for i in list(c.regions.values()) + c.labels if i.isVisible() and cv.show_label(i)],
        }

    def step(self, op, *a, extra=None):
        app.processEvents()
        # Ctrl-drag of an area that was not selected: it joins the others on the
        # way, and which of them snaps first is the order of a set of pointers,
        # another one at every start. The case ends before that.
        c = self.c
        if c._moving and len(c._move_start) == 1 and len(c.sc.selectedItems()) > 1 and not self.unsure:
            self.unsure = len(self.steps)
        got = {"op": [op, *a], "log": self.log[:], "state": self.state()}
        if extra is not None:
            got["extra"] = extra
        self.log.clear()
        self.steps.append(got)

    # -- events
    def mouse(self, kind, b, m, at=None):
        self.at = at = at or self.at
        HELD[0] = mods(m)
        c = self.c
        if kind in ("press", "double") and b not in self.down:
            self.down += b
        if kind == "release":
            self.down = self.down.replace(b, "")
        held = Qt.NoButton
        for x in self.down:
            held |= BUTTONS[x]
        t = {"press": QEvent.MouseButtonPress, "double": QEvent.MouseButtonDblClick,
             "release": QEvent.MouseButtonRelease, "move": QEvent.MouseMove}[kind]
        p = QPointF(*at)
        e = QMouseEvent(t, p, c.viewport().mapToGlobal(p), Qt.NoButton if kind == "move" else BUTTONS[b],
                        held, mods(m))
        app.sendEvent(c.viewport(), e)
        self.step(kind, b, self.down, m, *at)

    def wheel(self, d, m=""):
        HELD[0] = mods(m)
        p = QPointF(*self.at)
        e = QWheelEvent(p, self.c.viewport().mapToGlobal(p), QPoint(0, 0), QPoint(0, d), Qt.NoButton, mods(m),
                        Qt.NoScrollPhase, False)
        app.sendEvent(self.c.viewport(), e)
        self.step("wheel", d, m, *self.at)

    def key(self, k, m="", up=False):
        HELD[0] = mods(m)
        e = QKeyEvent(QEvent.KeyRelease if up else QEvent.KeyPress, KEYS[k], mods(m), "")
        if up:
            self.c.keyReleaseEvent(e)
        else:
            self.c.keyPressEvent(e)
        self.step("keyup" if up else "key", k, m)

    # -- places
    def vp(self, x, y):
        c = self.c
        o = c.mapToScene(QPoint(0, 0))
        k = c.transform().m11()
        q = ((x - o.x()) * k, (y - o.y()) * k)
        q = tuple(float(round(v)) for v in q) if self.r.random() < .85 else tuple(round(v, 2) for v in q)
        return tuple(min(max(v, 0.0), 4000.0) for v in q)

    def anywhere(self):
        c = self.c
        return (float(self.r.randrange(0, max(1, c.viewport().width()))),
                float(self.r.randrange(0, max(1, c.viewport().height()))))

    def on_item(self):
        """A place on an area: inside it, on a handle, by a corner."""
        r, c = self.r, self.c
        pool = list(c.regions.values()) if c.layer == "tools" else list(c.labels)
        pool += self.extras
        sel = [i for i in pool if not isinstance(i, EditableBox) and i.isSelected()]
        if sel and r.random() < .6:
            pool = sel
        if not pool:
            return self.anywhere()
        it = r.choice(pool)
        b = it.rect() if isinstance(it, EditableBox) else it.local_rect()
        k = max(.02, c.transform().m11())
        u = r.random()
        if u < .45:
            q = (b.x() + b.width() * r.uniform(.1, .9), b.y() + b.height() * r.uniform(.1, .9))
        elif u < .8:
            q = (b.x() + b.width() * r.choice((0, .5, 1)) + r.uniform(-4, 4) / k,
                 b.y() + b.height() * r.choice((0, .5, 1)) + r.uniform(-4, 4) / k)
        elif u < .9:
            q = (b.center().x() + r.uniform(-3, 3) / k, b.y() - (24 + r.uniform(-4, 4)) / k)
        else:
            q = (b.x() + b.width() * r.choice((0, 1)) + r.uniform(-18, 18) / k,
                 b.y() + b.height() * r.choice((0, 1)) + r.uniform(-18, 18) / k)
        if isinstance(it, cv.PolygonItem) and r.random() < .5:
            v = r.choice(list(it.polygon()))
            q = (v.x(), v.y())
        s = it.mapToScene(QPointF(*q))
        return self.vp(s.x(), s.y())

    # -- what is on the canvas
    def tool(self, i, w, h):
        r = self.r
        q = {"roi": [r.randrange(0, max(1, w - 30)), r.randrange(0, max(1, h - 30)),
                     r.randrange(4, max(8, w // 3)), r.randrange(4, max(8, h // 3))]}
        u = r.random()
        if u < .2:
            q["shape"] = "ellipse"
        elif u < .38:
            x, y, a, b = q["roi"]
            q["shape"] = "polygon"
            q["points"] = [[x + a * (1 + math.cos(t)) / 2, y + b * (1 + math.sin(t)) / 2]
                           for t in sorted(r.uniform(0, 6.28) for _ in range(r.randrange(3, 8)))]
        if q.get("shape") != "polygon" and r.random() < .35:
            q["angle"] = r.choice([90, 180, 45, 270, round(r.uniform(-180, 180), 1), round(r.uniform(0, 360), 3)])
        if r.random() < .12:
            q["locked"] = True
        if r.random() < .12:
            q["enabled"] = False
        return {"id": "t%d" % i, "params": q}

    def results(self, w, h):
        r, res = self.r, []
        ids = [t["id"] for t in self.tools] + ["free%d" % i for i in range(r.randrange(0, 4))]
        spot = (r.randrange(0, w), r.randrange(0, h))
        for tid in ids:
            if r.random() < .2:
                continue
            st = r.choice(["pass", "pass", "fail", "warn", "error"])
            x, y = spot if r.random() < .4 else (r.randrange(0, w), r.randrange(0, h))
            a, b = r.randrange(4, max(5, w // 4)), r.randrange(4, max(5, h // 4))
            g = []
            if r.random() < .8:
                g.append({"kind": "poly", "points": [[x, y], [x + a, y], [x + a, y + b], [x, y + b]],
                          "status": st, "role": "region"})
            if r.random() < .6:
                g.append({"kind": r.choice(["circle", "line", "rect", "point"]),
                          "points": [[x + 3, y + 4], [x + a, y + b]], "status": r.choice([st, "search"])})
            cap = r.choice([[], ["OK"], ["NG  read: AB12", "expected: AB-12"], ["OK  12.5 mm"], ["Ø 3.25 mm × 4"]])
            res.append({"tool_id": tid, "status": st, "graphics": g, "caption": cap})
        return res

    def sync(self, w, h, results=None):
        self.c.sync_regions(self.tools, {"tools": results} if results is not None else None)
        self.step("sync", json.loads(json.dumps(self.tools)), results)

    def run(self, n):
        r, c = self.r, self.c
        W, H = r.randrange(260, 1500), r.randrange(220, 1000)
        c.resize(W, H)
        c.show()
        self.step("resize", W, H)
        w, h = r.choice([(640, 480), (1600, 1200), (2048, 1536), (200, 150), (3000, 500), (97, 1303)])
        grey = r.random() < .2
        c.set_image(picture(w, h, grey, 0), keep_view=False)
        self.step("image", w, h, grey, 0, False)
        self.tools = [self.tool(i, w, h) for i in range(r.randrange(1, 8))]
        self.sync(w, h)
        c.draw_keys = r.random() < .5
        self.step("draw_keys", c.draw_keys)
        labels = r.random() < .15
        if labels:
            boxes = [{"cls": r.randrange(3), "x": r.randrange(w), "y": r.randrange(h), "w": r.randrange(3, 80),
                      "h": r.randrange(3, 80)} for _ in range(r.randrange(1, 6))]
            c.sync_labels(boxes)
            self.step("labels", [[b["cls"], [b["x"], b["y"], b["w"], b["h"]]] for b in boxes])
            c.set_layer("labels")
            self.step("layer", "labels")
        if r.random() < .25:
            for _ in range(r.randrange(1, 4)):
                roi = [r.randrange(w), r.randrange(h), r.randrange(8, 120), r.randrange(8, 120)]
                a = r.choice([0, 0, 30, 90, -75.5])
                i = len(self.extras)
                b = EditableBox(roi, on_click=lambda i=i: self.log.append(["extraClicked", i]),
                                on_change=lambda q, t, i=i: self.log.append(["extraChanged", i, q, t]), angle=a)
                c.sc.addItem(b)
                self.extras.append(b)
                self.step("box", roi, a)
        while len(self.steps) < n and not self.unsure:
            self.act(w, h)
        return self.steps[:self.unsure or n + 100]

    def act(self, w, h):
        r, c = self.r, self.c
        u = r.random()
        m = r.choice(["", "", "", "", "s", "s", "c", "a", "sa", "sc"])
        near = (lambda: self.on_item() if r.random() < .75 else self.anywhere())
        if u < .42:                                     # a drag, or a click
            b = r.choice("lllllllrm")
            self.mouse("move", "", m if r.random() < .5 else "", near())
            self.mouse("press", b, m)
            x, y = self.at
            for _ in range(r.choice([0, 0, 1, 2, 4])):
                far = r.choice([2, 12, 60, 200])
                x, y = min(max(0., x + r.randrange(-far, far + 1)), 4000.), min(max(0., y + r.randrange(-far, far + 1)), 4000.)
                if r.random() < .3:
                    m = r.choice(["", "s", "c", m])
                self.mouse("move", "", m, (x, y))
                if r.random() < .04:
                    self.wheel(r.choice([120, -120]))
            self.mouse("release", b, m)
        elif u < .47:                                   # a double click
            self.mouse("move", "", "", near())
            for k in ("press", "release", "double", "release"):
                self.mouse(k, "l", "")
        elif u < .52:
            self.mouse("move", "", "", near())
        elif u < .60:
            self.mouse("move", "", "", near())
            for _ in range(r.randrange(1, 5)):
                self.wheel(r.choice([120, 120, -120, 240, -360, 17, -1200]))
        elif u < .74:
            k = r.choice(["left", "right", "up", "down", "[", "]", "delete", "escape", "return", "V", "H", "R", "E",
                          "P", "X", "pageup", "pagedown", "backspace"])
            self.key(k, r.choice(["", "", "s"]))
        elif u < .80:
            self.key(r.choice("AAAD012=+-Z"), "c")
        elif u < .82:                                   # Space held: the hand
            self.key("space")
            self.mouse("press", "l", "", near())
            self.mouse("move", "", "", (self.at[0] + r.randrange(-60, 60), self.at[1] + r.randrange(-60, 60)))
            self.mouse("release", "l", "")
            self.key("space", up=True)
        elif u < .87:                                   # the right-click menu
            at = near()
            MENU.clear()
            MENU["pick"] = r.choice([None, r.randrange(40), r.randrange(40)])
            from PySide6.QtGui import QContextMenuEvent
            p = QPoint(round(at[0]), round(at[1]))
            e = QContextMenuEvent(QContextMenuEvent.Mouse, p, c.viewport().mapToGlobal(p))
            HELD[0] = Qt.NoModifier
            c.contextMenuEvent(e) if c.layer == "tools" and not c.mode.startswith("draw_") else None
            self.step("menu", p.x(), p.y(), MENU.get("picked"), extra=MENU.get("lines"))
        elif u < .90:
            mode = r.choice(["draw_rect", "draw_ellipse", "draw_polygon", "draw_line", "select", "select", "hand"])
            c.set_mode(mode)
            self.step("mode", mode)
            if mode == "draw_polygon":
                for _ in range(r.randrange(0, 6)):
                    self.mouse("press", "l", "", self.anywhere())
                    self.mouse("release", "l", "")
                if r.random() < .3:
                    self.key("Z", "c")
                if r.random() < .8:
                    self.key("return") if r.random() < .5 else self.mouse("press", "r", "")
        elif u < .93:
            if c.layer == "labels" and r.random() < .7:
                return
            res = self.results(w, h)
            only = r.random() < .2
            c.tags_only_failures = only
            c.draw_results(res)
            self.step("results", res, only)
            if r.random() < .6:
                self.sync(w, h, res)
        elif u < .95:
            if r.random() < .5:
                self.tools = [t for t in self.tools if r.random() < .8]
            for i, t in enumerate(self.tools):
                if r.random() < .3:
                    self.tools[i] = self.tool(int(t["id"][1:]), w, h)
            if r.random() < .5:
                self.tools.append(self.tool(20 + len(self.steps), w, h))
            self.sync(w, h)
        elif u < .965:
            W, H = r.randrange(260, 1500), r.randrange(220, 1000)
            c.resize(W, H)
            self.step("resize", W, H)
        elif u < .975:
            g = [r.randrange(0, 60) for _ in range(4)]
            c.set_chrome_margins(*g)
            self.step("margins", *g)
        elif u < .985:
            self.n += 1
            keep = r.random() < .8
            c.set_image(picture(w, h, False, self.n), keep_view=keep)
            self.step("image", w, h, False, self.n, keep)
        elif u < .99:
            ids = [t["id"] for t in self.tools if r.random() < .5]
            c.select_ids(ids)
            self.step("select", ids)
        elif u < .995:
            p = r.choice(["smart", "all", "none"])
            c.label_policy = p
            self.step("policy", p)
        else:
            app.sendEvent(c.viewport(), QEvent(QEvent.Leave))
            self.step("leave")


class Framed(Case):
    """What the windows do to a canvas themselves: the tool editor's frame_tool, areas made fast on a run's
    picture, Find parts' ensureVisible, the job's lock."""

    def act(self, w, h):
        r, c = self.r, self.c
        u = r.random()
        q = [r.uniform(-20, w * .9), r.uniform(-20, h * .9), r.uniform(2, w), r.uniform(2, h) * r.choice([1, .1])]
        rect = QRectF(*q)
        if u < .10:                                     # tool_editor.frame_tool from fitInView on
            c.fitInView(rect, Qt.KeepAspectRatio)
            c._pad_scene()
            c.centerOn(rect.center())
            lo, hi = c.scale_limits()
            k = c.transform().m11()
            if k > hi or k < lo:
                c.zoom(max(lo, min(hi, k)) / k)
            c.fitted = c.fit_mode = False
            c._refresh_items()
            c.refresh_detail()
            self.step("frame", q)
        elif u < .20:
            m = r.choice([40, 40, 0, 7])
            c.ensureVisible(rect, m, m)
            self.step("ensure", q, m)
        elif u < .27:
            on = r.random() < .6
            for it in c.regions.values():
                it.setFlag(it.GraphicsItemFlag.ItemIsMovable, on)
                it.setFlag(it.GraphicsItemFlag.ItemIsSelectable, on)
            self.step("free", on)
        elif u < .35:
            ids, on = [t["id"] for t in self.tools if r.random() < .5], r.random() < .5
            c.set_locked(ids, on)
            self.step("locked", ids, on)
        else:
            super().act(w, h)


class Unended(Case):
    """A press on an area that may not be moved begins a drag no release ends: every place given to an area after it
    is held or snapped as a dragged one."""

    def act(self, w, h):
        r, c = self.r, self.c
        u = r.random()
        if u < .3:
            for on in (False, True):
                for it in c.regions.values():
                    it.setFlag(it.GraphicsItemFlag.ItemIsMovable, on)
                    it.setFlag(it.GraphicsItemFlag.ItemIsSelectable, on)
                self.step("free", on)
                if not on:
                    self.mouse("move", "", "", self.on_item())
                    self.mouse("press", "l", r.choice(["", "", "s", "c"]))
                    self.mouse("release", "l", "")
        elif u < .55:
            for t in self.tools:
                q = t["params"]
                if q.get("roi") and q.get("shape") != "polygon":
                    x, y, rw, rh = q["roi"]
                    d = r.choice([0, 0, 1, 5, 40])
                    q["roi"] = [x + r.randrange(-d, d + 1), y + r.randrange(-d, d + 1), max(2, rw + r.randrange(-9, 10)),
                                max(2, rh + r.randrange(-9, 10))]
            self.sync(w, h)
        elif u < .85 and c.layer == "tools" and sum(isinstance(i, cv.RegionItem) for i in c.regions.values()) > 1:
            # two: of more, which is resized and snapped first is the order of a set of pointers (see step)
            two = r.sample([k for k, i in c.regions.items() if isinstance(i, cv.RegionItem)], 2)
            c.select_ids(two)
            self.step("select", two)
            from PySide6.QtGui import QContextMenuEvent
            at = self.on_item()
            p = QPoint(round(at[0]), round(at[1]))
            MENU.clear()
            HELD[0] = Qt.NoModifier
            e = QContextMenuEvent(QContextMenuEvent.Mouse, p, c.viewport().mapToGlobal(p))
            MENU["pick"] = None
            c.contextMenuEvent(e)
            has = [s[0] for m in MENU.get("lines", []) if len(m) > 2 and m[2] for s in m[2]]
            self.step("menu", p.x(), p.y(), None, extra=MENU.get("lines"))
            line = r.choice(["Make the same width", "Make the same height"])
            if line in has:
                MENU.clear()
                MENU["pick"] = line
                c.contextMenuEvent(e)
                self.step("menu", p.x(), p.y(), MENU.get("picked"), extra=MENU.get("lines"))
        else:
            super().act(w, h)


cases = []
for i in range(CASES + CASES // 4 + CASES // 8):
    cs = (Case if i < CASES else Framed if i < CASES + CASES // 4 else Unended)(random.Random(SEED * 100003 + i))
    cases.append(cs.run(70))
    cs.c.hide()
    cs.c.deleteLater()
    app.processEvents()
tags = []
rng = random.Random(SEED)
for _ in range(400):
    bh, long_ = rng.uniform(1, 900), rng.uniform(80, 6000)
    fl = rng.choice([0.0, (rng.uniform(.3, 40), rng.uniform(1, 90))])
    ln = [rng.choice(["OK", "NG  read: AV To 7.25", "Ø 12.5 mm", "expected: LOT-77", "ΔE 3.1", "ERROR"])
          for _ in range(rng.randrange(1, 3))]
    q, f, th, pad = cv.result_tag_rect(QRectF(10, 20, 50, bh), ln, long_, fl)
    tags.append([bh, long_, list(fl) if fl else [0, 0], ln, [q.x(), q.y(), q.width(), q.height()], f.pixelSize(), th, pad])
inks = [[h, cv.ink_on(cv.QColor(h)).name()] for h in
        ["#%06x" % rng.randrange(1 << 24) for _ in range(300)] + ["#7C5CFF", "#1F6FFF", "#FF2A2A", "#FF9F0A", "#9AA7B4"]]


# ---------------------------------------------------------------- the display
from vision_station.ui import display as dp                            # noqa: E402

NAMES = ["Reference", "Current.InputImage", "LastRun.InputImage", "Blob1.OutputImage"]


class Bars:
    """VisionDisplay with its bars: buttons, records, spaces, numbers."""

    def __init__(self, rng):
        self.r, self.steps, self.log = rng, [], []
        self.opts = [rng.random() < .7, rng.random() < .8]
        self.d = d = dp.VisionDisplay(records=self.opts[0], toolbar=self.opts[1])
        d.before_draw = lambda: self.log.append(["beforeDraw"])
        d.recordChanged.connect(lambda n: self.log.append(["recordChanged", n]))
        d.modeSet.connect(lambda m: self.log.append(["modeSet", m]))
        for name in ("shapeDrawn", "geometryCommitted", "angleChanged", "lockChanged", "arranged", "editBegan"):
            getattr(d.canvas, name).connect(lambda *a, n=name: self.log.append([n, *json.loads(json.dumps(a))]))
        self.case = Case.__new__(Case)          # its pictures' tools and results
        self.case.r, self.case.tools = rng, []
        self.k = 0

    def size(self, w):
        return [w.sizeHint().width(), w.sizeHint().height()]

    def state(self):
        d, c = self.d, self.d.canvas
        m, t = c.viewportMargins(), d.transformBar
        on = {d.aPointer: "select", d.aRect: "draw_rect", d.aEllipse: "draw_ellipse", d.aPolygon: "draw_polygon"}
        o = c.mapToScene(QPoint(0, 0))
        n = len(c.selected_ids())
        return {
            "record": d.current_record(), "records": [d.record.itemData(i) for i in range(d.record.count())],
            "labels": [d.record.model().index(i, 0).data() for i in range(d.record.count())],
            "tool": on[d._mode_group.checkedAction()], "drawing": d.aRect.isVisible(),
            "on": [d.aGrid.isChecked(), d.aGraphics.isChecked(), d.aSearch.isChecked(), c.show_grid, getattr(c, "show_search", True)],
            "note": None if d.noteBar.isHidden() else [d.noteText.text(), None if d.noteBtn.isHidden() else d.noteBtn.text()],
            "space": d.sSpace.currentText(), "spaces": [d.sSpace.itemText(i) for i in range(d.sSpace.count())],
            "read": [d.sPos.text(), d.sValue.text(), d.sZoom.text()], "mode": c.mode, "k": c.transform().m11(),
            "o": [o.x(), o.y()], "margins": [m.left(), m.top(), m.bottom()], "graphics": len(c.overlay), "selected": n,
            "sizes": [self.size(b) for b in (d.rail, d.recordBar, d.statusRow, d.zoomBar)],
        }

    def step(self, op, *a, extra=None):
        app.processEvents()
        got = {"op": [op, *a], "log": self.log[:], "state": self.state()}
        if extra is not None:
            got["extra"] = extra
        self.log.clear()
        self.steps.append(got)

    def bar(self):
        """The transform bar as it is after _sync_transform."""
        d = self.d
        d._sync_transform()
        t = d.transformBar
        wanted = d._single_wanted
        many = not d._multi.isHidden()
        if not self.opts[1] or not [i for i in d._selected_regions() if i.flags() & i.GraphicsItemFlag.ItemIsMovable]:
            return self.step("bar", None, extra=[not t.isHidden()])
        widths = []
        rots = d._rot_buttons + [d._rot_sep]
        t.show()
        for single, rot in ((wanted, True), (False, True), (False, False)):
            d._single.setVisible(single)
            for w in rots:
                w.setVisible(rot)
            t.adjustSize()
            widths.append(t.width())
        d._sync_transform()
        extra = [not t.isHidden(), [t.x(), t.y(), t.width()], wanted, many, d._lock.isChecked(), d._rot_buttons[0].isEnabled(),
                 [b.isEnabled() for b in d._arrange_buttons.values()],
                 [d._fields[k].value() for k in ("X", "Y", "W", "H", "∠")] if wanted else None]
        self.step("bar", widths, extra=extra)

    def places(self):
        d = self.d
        n = d.noteBar
        self.step("places", n.width(), extra=[[b.x(), b.y()] for b in (d.rail, d.recordBar, d.statusRow, d.zoomBar)]
                  + [None if n.isHidden() else [n.x(), n.y()]])

    def run(self, n):
        r, d = self.r, self.d
        self.w, self.h = r.choice([(640, 480), (1600, 1200), (300, 900)])
        d.show()
        self.resize()
        on = r.random() < .7
        d.enable_drawing(on)
        self.step("drawing", on)
        self.records()
        while len(self.steps) < n:
            self.act()
        return self.opts, self.steps

    def resize(self):
        W, H = self.r.randrange(200, 1300), self.r.randrange(200, 900)
        self.d.resize(W, H)
        self.step("size", W, H)

    def records(self):
        r = self.r
        recs, said = {}, []
        for name in NAMES:
            if r.random() < .65:
                self.k += 1
                img = r.random() < .9
                res = self.case.results(self.w, self.h) if r.random() < .6 else []
                recs[name] = (picture(self.w, self.h, False, self.k) if img else None, res)
                said.append([name, [self.w, self.h, self.k] if img else None, res])
        prefer = r.choice([None, None, *NAMES])
        self.d.set_records(recs, prefer)
        self.step("records", said, prefer)
        if r.random() < .8:
            self.case.tools = [self.case.tool(i, self.w, self.h) for i in range(r.randrange(1, 6))]
            self.d.canvas.sync_regions(self.case.tools, None)
            self.step("sync", json.loads(json.dumps(self.case.tools)))

    def act(self):
        r, d, c = self.r, self.d, self.d.canvas
        u = r.random()
        if u < .12:
            self.records()
        elif u < .18:
            self.resize()
        elif u < .25:
            name = r.choice(NAMES)
            d.record.setCurrentText(name)
            self.step("choose", name)
        elif u < .40:
            ids = [t["id"] for t in self.case.tools if r.random() < .45]
            c.select_ids(ids)
            self.step("select", ids)
        elif u < .50:
            self.bar()
        elif u < .55:
            self.places()
        elif u < .62:
            a, name = r.choice([(d.aPointer, "select"), (d.aRect, "draw_rect"), (d.aEllipse, "draw_ellipse"), (d.aPolygon, "draw_polygon")])
            if a.isVisible():
                a.trigger()
                self.step("tool", name)
        elif u < .66:
            k = r.choice("VHREP")
            c.keyPressEvent(QKeyEvent(QEvent.KeyPress, KEYS[k], Qt.NoModifier, ""))
            self.step("key", k)
        elif u < .70:
            i = r.randrange(3)
            (d.aGrid, d.aGraphics, d.aSearch)[i].trigger()
            self.step("toggle", ["grid", "graphics", "search"][i])
        elif u < .74:
            t, a = r.choice([("Showing the last inspection.", "Show Teach picture"), ("Drag on the picture where the check goes", None), (None, None)])
            d.set_note(t, (a, lambda: None) if a else None)
            self.step("note", t, a)
        elif u < .79:
            sp = {n: [[math.cos(q), -math.sin(q), r.uniform(-50, 50)], [math.sin(q), math.cos(q), r.uniform(-50, 50)]]
                  for n in ("Fixture1", "Fixture2") if r.random() < .7 for q in (r.uniform(-1, 1),)}
            d.set_spaces(sp)
            self.step("spaces", [[k, v] for k, v in sp.items()])
        elif u < .84:
            name = r.choice([d.sSpace.itemText(i) for i in range(d.sSpace.count())])
            d.sSpace.setCurrentText(name)
            q = [r.uniform(0, 600), r.uniform(0, 400)]
            self.step("space", name, q, extra=list(d.to_space(*q)))
        elif u < .90 and not c.mode.startswith("draw"):
            p = QPointF(r.randrange(0, max(1, c.viewport().width())), r.randrange(0, max(1, c.viewport().height())))
            app.sendEvent(c.viewport(), QMouseEvent(QEvent.MouseMove, p, c.viewport().mapToGlobal(p), Qt.NoButton, Qt.NoButton, Qt.NoModifier))
            self.step("move", p.x(), p.y())
        elif u < .94:
            if not d._selected_regions() or not self.opts[1]:
                return
            now = [d._fields[k].value() for k in ("X", "Y", "W", "H", "∠")]
            for i in range(5):
                if r.random() < .4:
                    now[i] = round(r.uniform(-180, 180), 1) if i == 4 else r.randrange(2, 300)
            for k, v in zip(("X", "Y", "W", "H", "∠"), now):
                d._fields[k].setValue(v)
            d._fields_edited()
            self.step("numbers", now)
        elif u < .97:
            if not self.opts[1] or d.transformBar.isHidden():
                return
            name, b = r.choice([("rotate_ccw", d._rot_buttons[0]), ("rotate_cw", d._rot_buttons[1]), ("rotate_zero", d._rot_buttons[2]),
                                ("lock", d._lock), ("lock", d._lock), *d._arrange_buttons.items()])
            if b.isEnabled():
                b.click()
                self.step("button", name)
        elif c.mode in ("draw_rect", "draw_ellipse"):
            a, b = [QPointF(r.randrange(0, 150), r.randrange(0, 100)) for _ in "ab"]
            for t, p, bt, held in ((QEvent.MouseButtonPress, a, Qt.LeftButton, Qt.LeftButton), (QEvent.MouseMove, b, Qt.NoButton, Qt.LeftButton),
                                   (QEvent.MouseButtonRelease, b, Qt.LeftButton, Qt.NoButton)):
                app.sendEvent(c.viewport(), QMouseEvent(t, p, c.viewport().mapToGlobal(p), bt, held, Qt.NoModifier))
            self.step("draw", a.x(), a.y(), b.x(), b.y())


displays = []
HELD[0] = Qt.NoModifier
for i in range(max(1, CASES // 3)):
    b = Bars(random.Random(SEED * 7919 + i))
    displays.append(b.run(60))
    b.d.hide()
    b.d.deleteLater()
    app.processEvents()

# --------------------------------------------------------------- the previews
import time                                                            # noqa: E402
import cv2                                                             # noqa: E402
from PySide6.QtCore import QSize                                       # noqa: E402
from vision_station.ui import previews as pv                           # noqa: E402

folder = os.path.abspath(out) + ".files"
os.makedirs(folder, exist_ok=True)
cv2.imwrite(os.path.join(folder, "a.png"), picture(321, 207, False, 5))
cv2.imwrite(os.path.join(folder, "b.png"), picture(90, 400, True, 9))
shots = []
pc = pv.PreviewCache(2)
landed = []
pc.ready.connect(lambda k, q: landed.append([k, q]))
pc.decoded.connect(lambda k, a: landed.append([k, a]))


def summed(q):
    """Size, device pixels per pixel and a sum over the pixels, R G B."""
    if q is None:
        return None
    if isinstance(q, np.ndarray):
        a, dpr = q[..., ::-1].astype(np.int64), 1.0
    elif q.isNull():
        return [0, 0, 1.0, 0, 0]
    else:
        q2, dpr = q.convertToFormat(pv.QImage.Format_RGB888), q.devicePixelRatio()
        a = np.frombuffer(q2.constBits(), np.uint8).reshape(q2.height(), q2.bytesPerLine())[:, :q2.width() * 3]
        a = a.reshape(q2.height(), q2.width(), 3).astype(np.int64)
    n = np.arange(1, a.size + 1, dtype=np.int64).reshape(a.shape) % 9973
    return [a.shape[1], a.shape[0], dpr, int(a.sum()), int((a * n).sum())]


pics = {}
for i in range(260):
    u, dpr, key = rng.random(), rng.choice([1.0, 1.0, 1.25, 1.5, 2.0]), "p%d" % rng.randrange(12)
    size = (rng.randrange(8, 500), rng.randrange(8, 400)) if rng.random() < .6 else (120, 90)
    pic = (rng.choice([640, 97, 1201]), rng.choice([480, 303, 60]), rng.random() < .3, rng.randrange(4))
    if pic not in pics:
        pics[pic] = picture(*pic)
    img = pics[pic]
    landed.clear()
    if u < .4:
        op = ["request", key, list(pic), size, dpr]
        now = pc.request(key, img, QSize(*size), dpr)
    elif u < .75:
        bx = [rng.uniform(-20, pic[0]), rng.uniform(-20, pic[1]), rng.uniform(1, 200), rng.uniform(1, 200)]
        pad = rng.choice([0.35, 0.35, 0.0, 1.2])
        op = ["crop", key, list(pic), bx, size, pad, dpr]
        now = pc.crop(key, img, bx, QSize(*size), pad, dpr)
    elif u < .85:
        name = rng.choice(["a.png", "b.png", "none.png"])
        op = ["file", key, name, size, dpr]
        now = pc.request_file(key, os.path.join(folder, name), QSize(*size), dpr)
    elif u < .93:
        full = rng.choice([None, [640, 480], [100, 77]])
        op = ["decode", key, rng.choice(["a.png", "b.png"]), full]
        now = None
        pc.decode(key, open(os.path.join(folder, op[2]), "rb").read(), full)
    else:
        op, now = ["forget", "p1"], None
        pc.forget("p1")
    if now is None and op[0] != "forget":
        for _ in range(2000):
            app.processEvents()
            if landed:
                break
            time.sleep(.002)
    shots.append([op, summed(now), [[k, summed(q)] for k, q in landed], len(pc._cache)])

with open(out, "w") as f:
    json.dump({"cases": cases, "tags": tags, "inks": inks, "displays": displays, "previews": shots}, f)
print("%d cases, %d steps; %d displays, %d steps; %d previews" % (len(cases), sum(len(c) for c in cases), len(displays),
                                                                  sum(len(d[1]) for d in displays), len(shots)))
