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

# Colour means state only: pass, fail, act now, action/busy. Surfaces are
# graphite (dark) or paper (light); the state colours are the same in both.
_STATE = {"pass": "#1FA35B", "fail": "#E5484D", "warn": "#F0A33A", "accent": "#3D8BFD"}
_DARK = {"bg": "#111316", "s1": "#181B1F", "s2": "#1E2227", "s3": "#262B31",
         "line": "#2B3037", "line2": "#353B43", "text": "#ECEFF3", "text2": "#B4BBC5",
         "muted": "#7E8794", "passInk": "#5BDB93", "failInk": "#FF8A8D", "warnInk": "#FFC56E",
         "accentInk": "#8DBBFF", "stage": "#07080A", "busyBg": "#1A2A44", "busyLine": "#27416B",
         "busyText": "#DCE8FF", "turnBg": "#3A2A10", "turnLine": "#5C4218", "onState": "#FFFFFF"}
_LIGHT = {"bg": "#EEF1F5", "s1": "#FFFFFF", "s2": "#F6F7F9", "s3": "#E6E9EE",
          "line": "#D9DEE6", "line2": "#C9D0DA", "text": "#18202A", "text2": "#4A5563",
          "muted": "#6B7584", "passInk": "#15803D", "failInk": "#C62828", "warnInk": "#9A5800",
          "accentInk": "#1F5BD0", "stage": "#1A1D21", "busyBg": "#E6EEFC", "busyLine": "#C5D6F6",
          "busyText": "#1F3A66", "turnBg": "#FFF3E0", "turnLine": "#F3D3A0", "onState": "#FFFFFF"}

GLYPHS = ("check-circle-fill", "x-circle-fill", "arrows-clockwise", "barcode", "camera",
          "hourglass-medium", "arrow-counter-clockwise", "x", "flag", "warning-circle-fill",
          "crosshair", "spinner-gap", "circle-fill", "play", "magnifying-glass-plus",
          "frame-corners", "stack", "keyboard", "warning")

_font_family = None


def tokens(dark=True):
    t = dict(_DARK if dark else _LIGHT)
    t.update(_STATE)
    t.update(font="Segoe UI Variable Text", fontDisplay="Segoe UI Variable Display",
             mono="Cascadia Mono", dark=bool(dark))
    return t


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
