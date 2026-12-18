"""The Qt Quick Inspect view: its window, colours, icons and pictures.

make_view(qb, model) -> QQuickView with InspectView.qml loaded and these
context properties:

    station   the StationModel (ui/inspect/models.py)
    T         colours and sizes (tokens(dark)), the design's only colours
    ico       Phosphor icon glyphs by name, drawn in the "Phosphor" font

Pictures come from image://station/... (ui/inspect/images.py).
"""
import json
import os

from PySide6.QtCore import QUrl
from PySide6.QtGui import QFontDatabase
from PySide6.QtQuick import QQuickView

QML_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qml")

# Colour means state only: pass, fail, act now, action/busy. Every colour
# comes from ui/design.py (the "Line console" palettes), so the Run View
# matches the rest of the application; only tints are mixed here.


def _mix(a, b, t):
    """'#RRGGBB' a blended toward b by t (0..1)."""
    ca = [int(a[i:i + 2], 16) for i in (1, 3, 5)]
    cb = [int(b[i:i + 2], 16) for i in (1, 3, 5)]
    return "#%02X%02X%02X" % tuple(round(x + (y - x) * t) for x, y in zip(ca, cb))


GLYPHS = ("check-circle-fill", "x-circle-fill", "arrows-clockwise", "barcode", "camera",
          "hourglass-medium", "arrow-counter-clockwise", "x", "flag", "warning-circle-fill",
          "crosshair", "spinner-gap", "circle-fill", "play", "magnifying-glass-plus",
          "frame-corners", "stack", "keyboard", "warning")

_font_family = None


def _a(colour, alpha):
    """'#RRGGBB' at an alpha, as QML's '#AARRGGBB'."""
    return "#%02X%s" % (round(alpha * 255), colour[1:])


def tokens(dark=True):
    from vision_station.ui import design
    P = design.DARK if dark else design.LIGHT
    st = design.STATUS
    try:
        from PySide6.QtGui import QGuiApplication
        family = design.family() if QGuiApplication.instance() is not None else ""
    except Exception:
        family = ""
    family = family or design.FONTS[0]
    tint = 0.18 if dark else 0.12
    return {
        "bg": P["bg"], "s1": P["layer"],
        # raised surfaces that stand off the white column in light mode too
        "s2": P["flyout"] if dark else P["layer_alt"], "s3": P["divider"],
        "line": P["stroke"], "line2": P["stroke_strong"],
        "text": P["text"], "text2": P["text2"], "muted": P["text3"],
        "passInk": P["success_text"], "failInk": P["critical_text"],
        "warnInk": P["caution_text"], "accentInk": P["accent_text"],
        "stage": P["canvas"],
        "pass": st["pass"], "fail": st["fail"], "warn": st["warn"], "accent": P["accent"],
        "onAccent": P["on_accent"], "onState": design.DARK["on_accent"],    # dark ink on the bright pass/fail/warn fills
        "onWarn": design.DARK["on_accent"],
        # "inspecting" and "turn the board": the accent's and the caution's tints
        "busyBg": _mix(P["layer"], P["accent"], tint), "busyLine": _mix(P["layer"], P["accent"], 0.35),
        "busyText": _mix(P["text"], P["accent_text"], 0.35), "busyInk": P["accent_text"],
        "turnBg": _mix(P["layer"], st["warn"], tint), "turnLine": _mix(P["layer"], st["warn"], 0.35),
        "turnInk": P["caution_text"], "turnText": _mix(P["text"], P["caution_text"], 0.3) if dark else P["text2"],
        # tints and veils over the picture and the state fills
        "passBg": _mix(P["layer"], st["pass"], tint), "failBg": _mix(P["layer"], st["fail"], tint),
        "failSoft": _a(st["fail"], 0.08), "failEdge": _a(st["fail"], 0.55),
        "failEdgeSoft": _a(st["fail"], 0.25), "nowSoft": _a(P["accent"], 0.09),
        "turnSoft": _a(st["warn"], 0.10), "onStateSoft": _a(design.DARK["on_accent"], 0.80),
        "track": _a("#FFFFFF", 0.12) if dark else _a(P["text"], 0.10),
        "keyBg": _a(P["on_accent"], 0.18),
        "veil": _a(P["bg"], 0.92) if dark else _a("#FFFFFF", 0.94),
        "veilSoft": _a(P["bg"], 0.85) if dark else _a("#FFFFFF", 0.90),
        "sweep0": _a(P["accent"], 0.0), "sweep1": _a(P["accent"], 0.20),
        "sweep2": _a(P["accent_text"], 0.85),
        "radius": design.METRICS["r_card"], "radiusSmall": design.METRICS["r_control"],
        "strip": int(str(P["strip"]).rstrip("px")),
        "font": family, "fontDisplay": family, "mono": design.MONO_FONTS[1],
        "dark": bool(dark),
    }


def icon_font():
    """The Phosphor font's family, loaded once (the same font qtawesome
    gives the widgets)."""
    global _font_family
    if _font_family is None:
        import qtawesome
        path = os.path.join(os.path.dirname(qtawesome.__file__), "fonts", "phosphor-1.3.0.ttf")
        fid = QFontDatabase.addApplicationFont(path)
        fams = QFontDatabase.applicationFontFamilies(fid) if fid >= 0 else []
        _font_family = fams[0] if fams else ""
    return _font_family


def glyphs():
    import qtawesome
    path = os.path.join(os.path.dirname(qtawesome.__file__), "fonts", "phosphor-charmap-1.3.0.json")
    with open(path, encoding="utf-8") as f:
        cmap = json.load(f)
    out = {}
    for name in GLYPHS:
        code = cmap.get(name)
        if code is not None:
            out[name.replace("-", "_")] = chr(int(code, 16) if isinstance(code, str) else code)
    out["family"] = icon_font()
    return out


class InspectView(QQuickView):
    """The Quick view, with the board's keys (F5 capture, F6 scan, Ctrl+Z
    undo, Esc cancel) handled here; the window's other shortcuts get the
    keys the view does not take."""

    def __init__(self, qb=None):
        super().__init__()
        self.qb = qb

    def board_key(self, seq):
        """The board's own keys: True when handled."""
        qb = self.qb
        c = getattr(qb, "cycle", None)
        if seq == "F5":
            if c is not None and not c.done:
                qb.capture_next()
            else:
                qb.key_run_once()
        elif seq == "F6":
            qb.scan_now()
        elif seq == "Ctrl+Z":
            qb.undo_last_job()
        elif seq == "Esc":
            qb.cancel_board()
        else:
            return False
        return True

    def keyPressEvent(self, e):
        # the board's keys first; any other key Qt passes on to the
        # window's shortcuts when nothing in the view takes it (Ctrl+1/2/3)
        from PySide6.QtGui import QKeySequence
        if self.qb is not None and self.board_key(QKeySequence(e.keyCombination()).toString()):
            e.accept()
            return
        super().keyPressEvent(e)


def make_view(qb, model, dark=None):
    """The Inspect view for this window; images and context set, QML loaded."""
    from vision_station.ui.inspect.images import StationImages
    if dark is None:
        try:
            from vision_station.ui import theme
            dark = theme.is_dark()
        except Exception:
            dark = True
    view = InspectView(qb)
    view.setResizeMode(QQuickView.SizeRootObjectToView)
    provider = StationImages(qb, model)
    provider.dpr = view.devicePixelRatio() or 1.0
    view.engine().addImageProvider("station", provider)
    ctx = view.rootContext()
    ctx.setContextProperty("station", model)
    ctx.setContextProperty("T", tokens(dark))
    ctx.setContextProperty("ico", glyphs())
    view._provider = provider                 # kept alive with the view
    view._model = model
    view.setSource(QUrl.fromLocalFile(os.path.join(QML_DIR, "InspectView.qml")))
    return view


def set_dark(view, dark):
    view.rootContext().setContextProperty("T", tokens(dark))
