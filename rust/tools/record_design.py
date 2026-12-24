"""Records the Python app's look for crates/vs-ui: every colour, size and rule
of ui/design.py, theme.py, glass.py, motion.py, accent_picker.py, hints.py,
and the icons as outlines.

    QT_QPA_PLATFORM=offscreen .check/qt/bin/python tools/record_design.py <Python app's folder> <vs-ui folder>

Writes <vs-ui>/tests/cases/design.json (what tests/design.rs compares with)
<vs-ui>/assets/icons.tsv (what the app draws its icons from), and
<vs-ui>/tests/cases/icons.json (how Python draws them, for tests/icons.rs)."""
import json
import os
import random
import re
import sys

os.environ["QT_QPA_PLATFORM"] = "offscreen"
SRC, OUT = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
sys.path.insert(0, SRC)
sys.dont_write_bytecode = True
from PySide6.QtCore import QPointF
from PySide6.QtGui import QColor, QFont, QPainterPath, QRawFont, QTransform
from PySide6.QtWidgets import QApplication

app = QApplication([])
from vision_station.core.annotate import solid_hex
from vision_station.ui import accent_picker, design, glass, hints, icons, motion, theme

R = random.Random(1223)


def argb(text):
    """A stylesheet colour as Qt paints it: [r, g, b, a]."""
    c = glass.css_color(text)
    return [c.red(), c.green(), c.blue(), c.alpha()]


# ------------------------------------------------------------------ icons
MOVE, LINE, CURVE = QPainterPath.MoveToElement, QPainterPath.LineToElement, QPainterPath.CurveToElement


def num(v):
    s = ("%.2f" % v).rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def commands(path):
    out, i = [], 0
    while i < path.elementCount():
        e = path.elementAt(i)
        if e.type == CURVE:
            p0, p1, p2, p3 = (path.elementAt(i + k) for k in range(-1, 3))
            # a TrueType curve is a quadratic one Qt has raised to a cubic
            q = [((3 * getattr(p1, k) - getattr(p0, k)) / 2, (3 * getattr(p2, k) - getattr(p3, k)) / 2) for k in "xy"]
            if all(abs(a - b) < 0.02 for a, b in q):
                pts = [QPointF(*(sum(v) / 2 for v in q)), p3]
                xy = [(pts[0].x(), pts[0].y()), (p3.x, p3.y)]
            else:
                xy = [(p.x, p.y) for p in (p1, p2, p3)]
            out.append("QC"[len(xy) - 2] + " ".join("%s %s" % (num(x), num(y)) for x, y in xy))
            i += 3
            continue
        if e.type == MOVE and out:
            out.append("Z")
        out.append("%s%s %s" % ("M" if e.type == MOVE else "L", num(e.x), num(e.y)))
        i += 1
    return "".join(out) + ("Z" if out else "")


qta = icons._phosphor()
assert qta, "qtawesome is missing: the icons would be the drawn ones"
fonts = os.path.join(os.path.dirname(qta.__file__), "fonts")
raw = QRawFont(os.path.join(fonts, "phosphor-1.3.0.ttf"), 210.0, QFont.PreferNoHinting)
charmap = json.load(open(os.path.join(fonts, "phosphor-charmap-1.3.0.json")))


def phosphor(name):
    """The glyph as QtAwesome places it in a 24 x 24 icon: 0.875 of the box
    high, centred by the font's own ascent and descent."""
    if name not in charmap:
        return None
    k = 0.1                                          # 210 -> 21 units per em
    g = raw.glyphIndexesForString(chr(int(charmap[name], 16)))[0]
    adv = raw.advancesForGlyphIndexes([g])[0].x() * k
    top = (24 - (raw.ascent() + raw.descent()) * k) / 2 + raw.ascent() * k
    return commands(QTransform(k, 0, 0, k, (24 - adv) / 2, top).map(raw.pathForGlyph(g)))


def drawn(body):
    """A drawn icon as {ink|accent: {stroke|fill: path}}: circles and
    rectangles written as paths."""
    layers = {}
    for tag, attrs in re.findall(r"<(\w+)\s+([^>]*?)/?>", body):
        a = dict(re.findall(r'([\w-]+)="([^"]*)"', attrs))
        f = lambda n: float(a.get(n, 0))
        if tag == "path":
            d = a["d"]
        elif tag in ("circle", "ellipse"):
            rx, ry = (f("r"), f("r")) if tag == "circle" else (f("rx"), f("ry"))
            d = "M%s %sa%s %s 0 1 0 %s 0a%s %s 0 1 0 %s 0Z" % tuple(num(v) for v in (
                f("cx") - rx, f("cy"), rx, ry, 2 * rx, rx, ry, -2 * rx))
        else:
            x, y, w, h, r = f("x"), f("y"), f("width"), f("height"), f("rx")
            d = "M%s %sh%sa%s %s 0 0 1 %s %sv%sa%s %s 0 0 1 %s %sh%sa%s %s 0 0 1 %s %sv%sa%s %s 0 0 1 %s %sZ" % tuple(
                num(v) for v in (x + r, y, w - 2 * r, r, r, r, r, h - 2 * r, r, r, -r, r, 2 * r - w, r, r, -r, -r,
                                 2 * r - h, r, r, r, -r))
        for kind in ("stroke", "fill"):
            who = {"{c}": "ink", "{a}": "accent"}.get(a.get(kind))
            if who:
                layers.setdefault((who, kind), []).append(d)
    return {k: "".join(v) for k, v in layers.items()}


# name, whose colour ("ink", "accent" or #RRGGBB), then the paths: filled in
# that colour, stroked in the ink, stroked in the accent, filled in the accent;
# then how wide its lines are, when not the set's own 1.7, and "ink on top" of
# the accent, when it is the other way round
rows, spec = [], {}
own = {"run": icons.ACCENTS["run"], "run_continuous": icons.ACCENTS["run"], "stop": icons.ACCENTS["stop"],
       "electric": icons.ACCENTS["warn"]}
for name in list(dict.fromkeys(list(icons.ACTIONS) + list(icons.PHOSPHOR))):
    ph, accented = icons.PHOSPHOR.get(name, (None, False))
    art = phosphor(ph) if ph else None
    if art:
        colour = own.get(name, "accent") if accented else "ink"
        rows.append([name, colour, art, "", "", ""])
        spec[name] = [colour, "phosphor", ph]
    elif name in icons.ACTIONS:
        d = drawn(icons.ACTIONS[name])
        rows.append([name, "ink", d.get(("ink", "fill"), ""), d.get(("ink", "stroke"), ""),
                     d.get(("accent", "stroke"), ""), d.get(("accent", "fill"), "")])
        wide = set(re.findall(r'stroke-width="([\d.]+)"', icons.ACTIONS[name])) - {"1.7"}
        assert len(wide) < 2, name
        body = icons.ACTIONS[name]              # which of the two colours lies on top
        rows[-1] += (list(wide) or [""]) + (["ink on top"] if body.index("{a}") < body.index("{c}") else []) if "{a}" in body else wide
        spec[name] = ["ink", "drawn", ph or ""]
for ty, (family, body) in icons.TOOLS.items():
    ph = icons.PHOSPHOR_TOOLS.get(ty)
    art = phosphor(ph) if ph else None
    assert art, ty
    rows.append(["tool:" + ty, icons.ACCENTS[family], art, "", "", ""])
    spec["tool:" + ty] = [icons.ACCENTS[family], "phosphor", ph]
rows.append(["tool:", icons.ACCENTS["logic"], "", "", drawn('<rect x="5" y="5" width="14" height="14" rx="3" stroke="{a}"/>')[("accent", "stroke")], ""])
# not in Python's list: the message boxes' own, which Qt draws there
rows.append(["info", "ink", phosphor("info"), "", "", ""])
# the Run page's Inspect view (vs-win-main), named as in its QML
for name in ("check-circle-fill", "x-circle-fill", "arrows-clockwise", "hourglass-medium", "crosshair", "spinner-gap", "camera", "arrow-counter-clockwise", "play"):
    rows.append([name.replace("-", "_"), "ink", phosphor(name), "", "", ""])
os.makedirs(os.path.join(OUT, "assets"), exist_ok=True)
with open(os.path.join(OUT, "assets", "icons.tsv"), "w") as f:
    f.writelines("\t".join(r) + "\n" for r in rows)
print("icons:", len(rows), "drawn:", [k for k, v in spec.items() if v[1] == "drawn"])

# ------------------------------------------------------------------ rules
keys = ["(F5)", "(Ctrl+1)", " (Shift+F5)", "(Alt+Left)", "(Ctrl+Shift+S)", "(F123)", "(ctrl+1)", "(Ctrl+)", "(x)", "  (F1)",
        "(Ctrl+abcdefghijklmnopq)", "(Ctrl+a(b))"]
words = ["Press Run", "Open", "the job", "", "again", "- now", "µm", "(all)"]
kb = []
for _ in range(400):
    s = " ".join(R.choice(words if R.random() < 0.6 else keys) for _ in range(R.randint(0, 5)))
    hints.set_enabled(False)
    off = hints.kb(s)
    hints.set_enabled(True)
    kb.append([s, off, hints.kb(s)])
hexes = []
for _ in range(300):
    s = "".join(R.choice("0123456789abcdefABCDEF" if R.random() < 0.97 else "g x") for _ in range(R.choice([3, 6, 6, 6, 8, 4, 0])))
    s = R.choice(["", "#", "#", " #", "##"]) + s + R.choice(["", "", " "])
    hexes.append([s, solid_hex(s)])
pairs = []
for _ in range(200):
    a, b = ("#%06X" % R.randrange(1 << 24) for _ in range(2))
    pairs.append([a, b, design.contrast(a, b)])

# two interlocked pickers under a random hand: colours, recent rows, what is taken
picks = []
for _ in range(60):
    some = R.sample(accent_picker.WINDOWS_COLOURS, 8) + ["#123456", "nonsense"]
    ca, cb = R.sample(some[:8], 2)
    defaults = [R.sample(some, 2), R.sample(some, 1)]
    a = accent_picker.AccentPicker(ca, defaults[0], "OK")
    b = accent_picker.AccentPicker(cb, defaults[1], "NG")
    accent_picker.interlock(a, b)
    state = lambda: [[p.colour(), list(p._recent), p._blocked, p._blocked_by] for p in (a, b)]
    steps, start = [], state()
    for _ in range(12):
        who, c = R.randrange(2), R.choice(some)
        what = R.choice(["pick", "pick", "set", "pair"])
        if what == "pick":
            (a, b)[who]._pick(c)
            extra = None
        elif what == "set":
            extra = (a, b)[who].set_colour(c)
        else:
            extra = R.choice(some)
            c2 = R.choice(some)
            accent_picker.set_pair(a, b, c, c2, extra)
            c = [c, c2]
        steps.append([what, who, c, extra, state()])
    picks.append({"colours": [ca, cb], "defaults": defaults, "start": start, "steps": steps})

out = {
    "light": {k: argb(v) for k, v in design.LIGHT.items() if k != "strip"},
    "dark": {k: argb(v) for k, v in design.DARK.items() if k != "strip"},
    "strip": design.LIGHT["strip"],
    "status": {k: argb(v) for k, v in design.STATUS.items()},
    "type_pt": design.TYPE, "base_pt": design.BASE_PT, "metrics": design.METRICS,
    "fonts": design.FONTS, "mono": design.MONO_FONTS,
    "glass_light": {k: argb(v) for k, v in glass.tokens(design.LIGHT, False).items() if k != "strip"},
    "glass_dark": {k: argb(v) for k, v in glass.tokens(design.DARK, True).items() if k != "strip"},
    "edge_low": [argb(glass.FLUENT[k]["edge_low"]) for k in ("light", "dark")],
    "tint_alpha": glass.TINT_ALPHA,
    "web_light": design.web_tokens(False), "web_dark": design.web_tokens(True),
    "windows_colours": accent_picker.WINDOWS_COLOURS,
    "picker": [accent_picker.COLUMNS, accent_picker.SWATCH, accent_picker.RECENT_MAX],
    "ink_on": [[c, accent_picker._ink(c).name()] for c in accent_picker.WINDOWS_COLOURS + tuple(p[0] for p in pairs)],
    "icon_accents": icons.ACCENTS, "icons": spec,
    "motion_ms": [motion.FADE_MS, motion.WINDOW_MS, motion.GLIDE_MS, motion.SWITCH_MS],
    "tones": {m: {t: argb(dict(light=design.LIGHT, dark=design.DARK)[m][k]) for t, k in
                  (("pass", "success_text"), ("fail", "critical_text"), ("warn", "caution_text"), ("idle", "text2"))}
              for m in ("light", "dark")},
    "kb": kb, "solid_hex": hexes, "contrast": pairs, "picks": picks,
}
os.makedirs(os.path.join(OUT, "tests", "cases"), exist_ok=True)
with open(os.path.join(OUT, "tests", "cases", "design.json"), "w") as f:
    json.dump(out, f, ensure_ascii=False, separators=(",", ":"))
print("design.json written")

# ------------------------------------------------------------------ icons, drawn
# each on the page's colour, on and switched off, light and dark, as 8 x 8
# fields: their mean colours in hex. Four times as large as tests/icons.rs draws
# them: a Mac thickens a letter's lines (most icons are letters) by a part of a
# pixel. The few drawn ones as they are: Python has them up to 48 only
from PySide6.QtCore import QRect
from PySide6.QtGui import QIcon, QImage, QPainter

FIELDS = 8
drawn_icons = {}
for mode in ("light", "dark"):
    theme.apply(app, mode)
    page = QColor(theme.color("bg"))
    for name in spec:
        ic = icons.tool_icon(name[5:]) if name.startswith("tool:") else icons.icon(name)
        SIDE = 48 if spec[name][1] == "drawn" else 192
        for state in ("on", "off"):
            img = QImage(SIDE, SIDE, QImage.Format_RGB32)
            img.fill(page)
            p = QPainter(img)
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            p.drawPixmap(QRect(0, 0, SIDE, SIDE), ic.pixmap(SIDE, SIDE, QIcon.Normal if state == "on" else QIcon.Disabled))
            p.end()
            b, k = bytes(img.constBits()), SIDE // FIELDS
            text = ""
            for fy in range(FIELDS):
                for fx in range(FIELDS):
                    at = [(y * SIDE + x) * 4 for y in range(fy * k, fy * k + k) for x in range(fx * k, fx * k + k)]
                    text += "".join("%02x" % round(sum(b[i + c] for i in at) / len(at)) for c in (2, 1, 0))
            drawn_icons["%s/%s/%s" % (mode, name, state)] = text
with open(os.path.join(OUT, "tests", "cases", "icons.json"), "w") as f:
    f.write("{\n" + ",\n".join("%s:%s" % (json.dumps(k), json.dumps(v)) for k, v in drawn_icons.items()) + "\n}\n")
print(len(drawn_icons), "drawn icons")
