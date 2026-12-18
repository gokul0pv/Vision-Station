"""Glass: Windows 11's native frosted glass.

Settings > General > Glass effect switches it on and off. When it is on:

    the window       LIVE glass: whatever is behind the window -- the desktop,
                     other programs, video -- shows through it, blurred as it
                     moves: Windows 11's own Acrylic backdrop, drawn by the
                     system compositor on the graphics card at no cost to the
                     application. The title bar is glass too.
    panels           cards, the toolbar's tiles, the Settings groups, the
                     run page's strips: translucent, with a bright top edge
                     where light catches the glass
    controls         buttons, fields, lists, tabs, switches, sliders, check
                     boxes, progress bars: glass of their own, a sheen on top
    popups           menus, drop-down lists, tooltips, message boxes: live
                     glass too

The macOS library pyqt-liquidglass uses Apple's NSGlassEffectView and does
nothing on Windows; this is the Windows 11 equivalent.

A window can only be see-through if it was made with an alpha channel --
one switched see-through afterwards leaves old pixels behind (text drawn
over its previous text). So: the main window is made see-through before it
first appears and made again when glass is switched on while it is open;
every dialog and message box the application creates is made see-through
as it is constructed. Anything else -- and Windows before 11 22H2 -- gets
the glass panels over the theme's plain colour instead of the live blur.

It is cheap on purpose: the blur is the compositor's, not ours, and there
are no off-screen opacity effects. Picture views stay solid -- inspection
never pays for it.
"""
import ctypes
import sys

from PySide6.QtCore import QEvent, QObject, Qt, QTimer
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (QApplication, QDialog, QDockWidget, QMainWindow, QMdiSubWindow,
                               QMenu, QMessageBox, QWidget)

_state = {"on": False, "filter": None, "live": None, "hooked": False}


def enabled():
    return _state["on"]


# ---------------------------------------------------------------- live glass
DWMWA_USE_IMMERSIVE_DARK_MODE = 20
DWMWA_WINDOW_CORNER_PREFERENCE = 33
DWMWA_BORDER_COLOR = 34
DWMWA_CAPTION_COLOR = 35
DWMWA_SYSTEMBACKDROP_TYPE = 38
BACKDROP_NONE, BACKDROP_ACRYLIC = 1, 3
COLOR_DEFAULT = 0xFFFFFFFF


class _MARGINS(ctypes.Structure):
    _fields_ = [("l", ctypes.c_int), ("r", ctypes.c_int), ("t", ctypes.c_int),
                ("b", ctypes.c_int)]


def live_supported():
    """Windows 11 22H2 (build 22621) or later: the system draws Acrylic
    behind a window that asks for it. Never under the offscreen platform
    (tests): there is no compositor there."""
    if _state["live"] is None:
        ok = False
        if sys.platform == "win32" and QApplication.platformName() == "windows":
            try:
                ok = sys.getwindowsversion().build >= 22621
            except Exception:
                ok = False
        _state["live"] = ok
    return _state["live"]


def live():
    """Live glass is in use now."""
    return _state["on"] and live_supported()


def _dwm_set(hwnd, attr, value):
    v = ctypes.c_uint(value & 0xFFFFFFFF)
    return ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(v), 4)


# Kinds of top-level window that get the glass: main windows, dialogs, tool
# windows and any plain widget opened as a window (Live Camera). Only
# QMainWindow and QDialog did, so every other window stayed solid.
_WINDOW_TYPES = (Qt.Window, Qt.Dialog, Qt.Tool)


def _is_window(w):
    """A window of the application -- not a popup, menu, tooltip or a
    floating dock (it docks back into its main window)."""
    try:
        if not isinstance(w, QWidget) or not w.isWindow():
            return False
        if isinstance(w, (QMenu, QDockWidget)) or _cls(w) in ("QComboBoxPrivateContainer",
                                                              "QTipLabel"):
            return False
        return w.windowType() in _WINDOW_TYPES
    except RuntimeError:                       # deleted
        return False


def _is_popup(w):
    return isinstance(w, QMenu) or _cls(w) in ("QComboBoxPrivateContainer", "QTipLabel")


def _cls(w):
    """Qt's class name: a drop-down list's popup is a QComboBoxPrivateContainer
    to Qt and a plain QFrame to Python."""
    try:
        return w.metaObject().className()
    except Exception:
        return type(w).__name__


def has_alpha(w):
    """Made with an alpha channel: it can be see-through without ghosts."""
    wh = w.windowHandle()
    return wh is not None and wh.format().alphaBufferSize() >= 8


def prepare(w):
    """Before w is first shown: made with an alpha channel when glass is on.
    Its native window may exist already -- anything asking for its handle (a
    dialog it owns, winId()) makes one -- and that one has no alpha: the main
    window then had no glass at all. Not shown yet, so it is let go and made
    anew, with alpha, when it is shown."""
    if not live():
        return
    if not w.testAttribute(Qt.WA_TranslucentBackground):
        w.setAttribute(Qt.WA_TranslucentBackground, True)
    if w.windowHandle() is not None and not has_alpha(w) and not w.isVisible():
        w.destroy()


def apply_live(w, on):
    """The system's live blur behind window w (on), or not (off)."""
    if sys.platform != "win32":
        return False
    try:
        hwnd = int(w.winId())
        from vision_station.ui import theme
        m = -1 if on else 0
        ctypes.windll.dwmapi.DwmExtendFrameIntoClientArea(hwnd, ctypes.byref(_MARGINS(m, m, m, m)))
        _dwm_set(hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE, 1 if theme.is_dark() else 0)
        _dwm_set(hwnd, DWMWA_SYSTEMBACKDROP_TYPE, BACKDROP_ACRYLIC if on else BACKDROP_NONE)
        if on:
            _dwm_set(hwnd, DWMWA_CAPTION_COLOR, COLOR_DEFAULT)    # the title bar is glass too
            _dwm_set(hwnd, DWMWA_BORDER_COLOR, COLOR_DEFAULT)
            tip = _cls(w) == "QTipLabel"
            _dwm_set(hwnd, DWMWA_WINDOW_CORNER_PREFERENCE, 3 if tip else 2)
        w.setProperty("_vsLive", bool(on))
        w.update()
        return True
    except Exception as e:
        print("[glass] live backdrop not applied: %s" % e)
        return False


def remake(w):
    """The main window made again with an alpha channel (glass switched on
    while it is open). Qt makes a window anew when its flags are set."""
    if has_alpha(w):
        return
    state, geo = w.windowState(), w.geometry()
    w.setAttribute(Qt.WA_TranslucentBackground, True)
    if not isinstance(w, QDialog):
        w.setWindowFlags(w.windowFlags())
        w.setGeometry(geo)
        w.setWindowState(state)
        w.show()
    if isinstance(w, QDialog) or not has_alpha(w):
        # a dialog or tool window with an owner is not made again by setting
        # its flags: its native window is let go and made anew as it is shown
        w.hide()
        w.destroy()
        w.setGeometry(geo)
        w.show()
        w.raise_()
        w.activateWindow()


# The tint over the system's frost, as Windows' own frosted surfaces lay it:
# the theme's base colour (#202020 dark, #F3F3F3 light, as Mica and Acrylic
# use) at five-sixths: the blur still shows, the theme keeps its colour. Without it the frost took the colour of whatever was
# behind -- a dark theme went mid-grey over a light desktop, and the colours
# matched neither light nor dark.
TINT_ALPHA = 215          # the palette's page colour over the frost (design.py)


def tint():
    """The theme's page colour (design.py bg) at TINT_ALPHA: the frost takes
    the Line console's slate, not a neutral grey."""
    from vision_station.ui import theme
    c = QColor(theme.color("bg"))
    c.setAlpha(TINT_ALPHA)
    return c


def _veil():
    return tint()


def css_color(text):
    """A stylesheet colour ('#RRGGBB', 'rgba(r,g,b,a)', 'transparent') as a
    QColor."""
    text = (text or "").strip()
    if text.startswith("rgba"):
        r, g, b, a = [x.strip() for x in text[text.index("(") + 1:text.rindex(")")].split(",")]
        c = QColor(int(r), int(g), int(b))
        c.setAlphaF(float(a))
        return c
    if text == "transparent":
        return QColor(0, 0, 0, 0)
    return QColor(text)


def under(key):
    """The colours that make up surface `key` under glass, back to front:
    the window's tint, then the surface's own fill. For a painter that must
    repaint exactly what is behind it (the picture's rounded corners)."""
    from vision_station.ui import theme
    dark = theme.is_dark()
    base = _veil() if live() else _plain()
    own = tokens(theme._state["tokens"], dark).get(key, "transparent")
    return [base, css_color(own)]


def _plain():
    from vision_station.ui import theme
    return QColor(theme.color("bg"))


class _Painter(QObject):
    """Live glass for each window as it appears; under it, the veil -- or
    the theme's plain colour where the window cannot be see-through."""

    def eventFilter(self, obj, ev):
        et = ev.type()
        if not _state["on"]:
            # glass off: a window made see-through for it is painted solid --
            # its background stayed see-through, with no frost behind it
            if et == QEvent.Paint and isinstance(obj, QWidget) and _is_window(obj) \
                    and obj.testAttribute(Qt.WA_TranslucentBackground):
                if obj.property("_vsLive"):
                    apply_live(obj, False)
                p = QPainter(obj)
                p.setClipRegion(ev.region())
                p.setCompositionMode(QPainter.CompositionMode_Source)
                p.fillRect(obj.rect(), _plain())
                p.end()
            return False
        if et == QEvent.Show and isinstance(obj, QWidget) and obj.isWindow() and live() \
                and _is_window(obj) and not has_alpha(obj):
            # made without an alpha channel (before glass was on, or a kind of
            # window nothing prepared): made again once it is up -- not in
            # this event, destroying a window inside its Show hangs
            _remake_later(obj)
        elif et == QEvent.Show and isinstance(obj, QWidget) and obj.isWindow() and live() \
                and not obj.property("_vsLive") and (_is_window(obj) or _is_popup(obj)) \
                and obj.testAttribute(Qt.WA_TranslucentBackground) and has_alpha(obj):
            apply_live(obj, True)
        elif et == QEvent.Polish and isinstance(obj, QWidget) and obj.isWindow() \
                and _cls(obj) in ("QComboBoxPrivateContainer", "QTipLabel") \
                and not obj.testAttribute(Qt.WA_TranslucentBackground):
            obj.setAttribute(Qt.WA_TranslucentBackground, True)
        elif et == QEvent.Paint and isinstance(obj, QWidget) and _is_window(obj):
            p = QPainter(obj)
            p.setClipRegion(ev.region())
            if obj.property("_vsLive"):
                # replace, not blend: what was drawn here before is gone
                p.setCompositionMode(QPainter.CompositionMode_Source)
                p.fillRect(obj.rect(), _veil())
            else:
                p.fillRect(obj.rect(), _plain())
            p.end()
        elif et == QEvent.Paint and isinstance(obj, QMdiSubWindow):
            # documents lie on top of each other: the one in front replaces
            # what the ones behind drew
            win = obj.window()
            p = QPainter(obj)
            p.setClipRegion(ev.region())
            if win.property("_vsLive"):
                p.setCompositionMode(QPainter.CompositionMode_Source)
                p.fillRect(obj.rect(), _veil())
            else:
                p.fillRect(obj.rect(), _plain())
            p.end()
        return False


def _remake_later(w):
    """w made again with an alpha channel, after the event that showed it.
    A modal dialog is left solid: hiding it would end its exec() as if
    cancelled. Dialogs are made see-through as they are built, so only one
    built before glass was switched on can be in that state."""
    if w.property("_vsRemaking") or (isinstance(w, QDialog) and w.isModal()):
        return
    w.setProperty("_vsRemaking", True)

    def go():
        try:
            w.setProperty("_vsRemaking", False)
            if live() and w.isVisible() and not has_alpha(w):
                remake(w)
                if has_alpha(w):
                    apply_live(w, True)
        except RuntimeError:                   # closed and deleted meanwhile
            pass
    QTimer.singleShot(0, go)


def _hook_dialogs():
    """Every dialog and message box the application makes is made
    see-through as it is constructed -- after that it is too late. Qt's
    ready-made message boxes (QMessageBox.question...) are made here too,
    so they are glass like the rest."""
    if _state["hooked"]:
        return
    _state["hooked"] = True
    for cls in (QDialog, QMessageBox):
        orig = cls.__init__

        def init(self, *a, _orig=orig, **kw):
            _orig(self, *a, **kw)
            if live():
                self.setAttribute(Qt.WA_TranslucentBackground, True)
        cls.__init__ = init

    def asking(icon):
        def ask(parent, title, text, buttons=QMessageBox.Ok, default=QMessageBox.NoButton):
            box = QMessageBox(icon, title, text, buttons, parent)
            if default != QMessageBox.NoButton:
                box.setDefaultButton(default)
            return QMessageBox.StandardButton(box.exec())
        return staticmethod(ask)
    for name, icon in (("question", QMessageBox.Question), ("information", QMessageBox.Information),
                       ("warning", QMessageBox.Warning), ("critical", QMessageBox.Critical)):
        setattr(QMessageBox, "_vs_" + name, getattr(QMessageBox, name))
        setattr(QMessageBox, name, asking(icon))


def set_enabled(on, app=None):
    """On or off for the whole application; the caller re-applies the theme
    (theme.apply), which asks for tokens() and qss() below. Windows already
    open get the live glass, or lose it, at once."""
    _state["on"] = bool(on)
    app = app or QApplication.instance()
    if app is None:
        return
    if _state["filter"] is None:
        _state["filter"] = _Painter(app)
        app.installEventFilter(_state["filter"])
    if live_supported():
        _hook_dialogs()
    # main windows first: making one again makes the dialogs it owns again
    # too, and a dialog done before it lost its glass
    for w in sorted(app.topLevelWidgets(), key=lambda x: 0 if isinstance(x, QMainWindow) else 1):
        if not w.isWindow():
            continue
        if not w.isVisible():
            # Hidden windows kept for later (Settings, panels) were skipped:
            # they came back without glass, or still glass after it was
            # switched off. Made right now, while nobody sees them.
            if live_supported() and _is_window(w):
                if on:
                    prepare(w)
                elif w.property("_vsLive"):
                    apply_live(w, False)
            continue
        if live_supported() and (_is_window(w) or _is_popup(w)):
            if on:
                if not has_alpha(w) and (isinstance(w, QMainWindow) or
                                         (isinstance(w, QDialog) and not w.isModal())):
                    remake(w)
                if has_alpha(w):
                    w.setAttribute(Qt.WA_TranslucentBackground, True)
                    apply_live(w, True)
            elif w.property("_vsLive"):
                apply_live(w, False)
        w.update()


# ---------------------------------------------------------------- the material
# Windows 11's own material colours (WinUI / Fluent): the frosted look of
# Settings, Explorer and the Start menu -- flat translucent fills, hairline
# strokes, a control's lower edge a touch darker. No gloss.
FLUENT = {
    "dark": {
        "layer": "rgba(255,255,255,0.05)",          # CardBackgroundFillColorDefault
        # palette colours (design.py) at Fluent's alphas: see tokens()
        "layer_alt": ("layer", "0.30"),              # LayerFillColorDefault
        "flyout": ("flyout", "0.70"),                # over the system's acrylic
        "tooltip": ("flyout", "0.80"),
        "float": ("flyout", "0.82"),
        "stroke": "rgba(255,255,255,0.08)",          # CardStroke / ControlStroke
        "stroke_strong": "rgba(255,255,255,0.12)",
        "divider": "rgba(255,255,255,0.08)",         # DividerStrokeColorDefault
        "control": "rgba(255,255,255,0.06)",         # ControlFillColorDefault
        "control_hover": "rgba(255,255,255,0.08)",   # ...Secondary
        "control_pressed": "rgba(255,255,255,0.03)", # ...Tertiary
        "control_disabled": "rgba(255,255,255,0.04)",
        "segment_bg": "rgba(255,255,255,0.04)",
        "edge_low": "rgba(0,0,0,0.25)",              # a control's lower edge
    },
    "light": {
        "layer": "rgba(255,255,255,0.70)",
        "layer_alt": ("layer", "0.50"),
        "flyout": ("flyout", "0.75"),
        "tooltip": ("flyout", "0.85"),
        "float": ("flyout", "0.88"),
        "stroke": "rgba(0,0,0,0.06)",
        "stroke_strong": "rgba(0,0,0,0.10)",
        "divider": "rgba(0,0,0,0.08)",
        "control": "rgba(255,255,255,0.70)",
        "control_hover": "rgba(249,249,249,0.50)",
        "control_pressed": "rgba(249,249,249,0.30)",
        "control_disabled": "rgba(249,249,249,0.30)",
        "segment_bg": "rgba(0,0,0,0.04)",
        "edge_low": "rgba(0,0,0,0.16)",
    },
}


def tokens(t, dark):
    """The palette for the stylesheet with frosted surfaces. Only the
    stylesheet gets these -- code that paints keeps the solid colours."""
    g = dict(t)
    f = FLUENT["dark" if dark else "light"]
    for k, v in f.items():
        if k == "edge_low":
            continue
        if isinstance(v, tuple):              # (palette key, alpha)
            h = t[v[0]].lstrip("#")
            v = "rgba(%d,%d,%d,%s)" % (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), v[1])
        g[k] = v
    g.update({"bg": "transparent", "bg_alt": "transparent", "sidebar": "transparent"})
    return g


def qss(t, dark):
    """Rules appended after the design's stylesheet when frosted glass is
    on: the window's chrome lets the frost through; controls take Windows'
    elevation edge; popups' corners follow the system's rounding."""
    f = FLUENT["dark" if dark else "light"]
    return """
/* ================================================================ frosted glass */
QToolBar, QMenuBar, QStatusBar { background: transparent; }
QMdiArea, QMdiSubWindow, QMdiSubWindow > QWidget { background: transparent; }
QWidget#prefSidebarPane { background: transparent; border-right: 0; }
QWidget#prefFooter { background: transparent; border-top: 1px solid %(divider)s; }
QPushButton, QToolButton#toolbarIcon, QToolButton#moreButton, QLineEdit, QAbstractSpinBox,
QComboBox {
    border: 1px solid %(stroke)s; border-bottom: 1px solid %(low)s; }
QLineEdit:focus, QAbstractSpinBox:focus, QComboBox:focus {
    border: 1px solid %(stroke)s; border-bottom: 2px solid %(accent)s; }
QAbstractSpinBox QLineEdit { border: 0; background: transparent; }
QPushButton:default, QPushButton[accent="true"], QPushButton#primaryButton {
    border: 1px solid %(accent)s; border-bottom: 1px solid %(accent_pressed)s; }
QPushButton[flat="true"], QPushButton#linkButton { border-color: transparent; }
QFrame#kpi, QFrame#modeThumb { border: 1px solid %(stroke)s; }
QMenu { border-radius: 8px; }
QComboBox QAbstractItemView { border-radius: 8px; }
QToolTip { border-radius: 4px; }
""" % {"stroke": f["stroke"], "low": f["edge_low"], "divider": f["divider"],
       "accent": t["accent"], "accent_pressed": t["accent_pressed"]}


def surface_brush(color):
    """The brush code paints a surface with (the document area): none at
    all under glass, so the frost shows."""
    from PySide6.QtGui import QBrush
    return QBrush(Qt.NoBrush) if _state["on"] else QBrush(QColor(color))
