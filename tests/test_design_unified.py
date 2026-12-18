"""One design across the application: the "Line console" look the user
picked on 2026-12-17 (docs/superpowers/specs/2026-12-17-line-console-mockup.html,
?dir=b). design.py is the only place that holds colours; the Run View (Qt
Quick) and Vision Result (web) read theirs from it.

    python -m pytest tests/test_design_unified.py -q
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from vision_station.ui import design  # noqa: E402

TEXT_KEYS = ("text", "text2", "accent_text", "success_text", "critical_text", "caution_text")


# ---------------------------------------------------------------- Task 1: palette
def test_dark_is_the_line_console():
    D = design.DARK
    assert (D["bg"], D["layer"], D["accent"], D["text"]) == ("#0D1822", "#12212E", "#22A6E0", "#E8F0F7")
    assert design.STATUS == {"pass": "#2FD46B", "fail": "#FF4D4F", "warn": "#FFB020", "idle": "#6F8597"}


def test_light_is_the_line_console_in_daylight():
    L = design.LIGHT
    assert (L["bg"], L["layer"], L["accent"], L["text"]) == ("#E9EFF4", "#FFFFFF", "#0973A8", "#0E1A24")


def test_light_and_dark_name_the_same_colours():
    assert set(design.LIGHT) == set(design.DARK)


def test_text_contrast_holds_in_both_modes():
    for P in (design.LIGHT, design.DARK):
        for fg in TEXT_KEYS:
            for bg in ("layer", "bg"):
                assert design.contrast(P[fg], P[bg]) >= 4.5, (fg, bg, P[fg], P[bg])
        assert design.contrast(P["on_accent"], P["accent"]) >= 4.5


def test_radii_are_the_console_ones():
    assert (design.METRICS["r_control"], design.METRICS["r_card"],
            design.METRICS["r_large"]) == (5, 8, 10)


# ---------------------------------------------------------------- Task 2: strip, radii
# Corners that may keep their own size: round marks (indicators, a slider's
# knob), pills and badges, and the spin box's arrows.
_OWN_RADIUS = ("::indicator", "::handle", "badge=", "pill=", "-button", "QTabBar::close")


def _qapp():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_stylesheet_draws_a_strip_for_each_state():
    ss = design.build_stylesheet(design.DARK, design.write_glyphs(design.DARK, "dark"))
    for tone in ("pass", "fail", "warn"):
        rule = '[strip="true"][tone="%s"]' % tone
        assert rule in ss, rule
        block = ss[ss.index(rule):]
        block = block[:block.index("}")]
        assert "border-left: 4px solid %s" % design.STATUS[tone] in block, block


def test_every_card_and_control_takes_the_metrics_corners():
    """Cards and controls round by METRICS only: no other corner size left
    in the stylesheet than the round marks and pills."""
    for rule in design.STYLESHEET.split("}"):
        if "{" not in rule:
            continue
        selector, body = rule.split("{", 1)
        for n in re.findall(r"radius: (\d+)px", body):
            if int(n) > 3 and not any(k in selector for k in _OWN_RADIUS):
                raise AssertionError("own corner size %spx: %s" % (n, selector.strip()))


def test_the_verdict_and_job_tiles_carry_the_strip():
    _qapp()
    from vision_station.ui.simple_view import VerdictBanner
    from vision_station.ui.main_window import JobTile
    assert VerdictBanner().property("strip") is True
    assert JobTile("Front", lambda *_: None).property("strip") is True


def test_user_result_colours_still_reach_pictures():
    from vision_station.core import annotate
    try:
        annotate.set_look("#FFB900", "#10893E")
        assert annotate.colour_hex("pass") == "#FFB900"
        assert design.STATUS["pass"] == "#2FD46B"
    finally:
        annotate.set_look()


# ---------------------------------------------------------------- Task 3: Run View
QML_DIR = os.path.join(HERE, "vision_station", "ui", "inspect", "qml")


def test_run_view_colours_come_from_design():
    from vision_station.ui.inspect import view
    d, l = view.tokens(True), view.tokens(False)
    assert d["bg"] == design.DARK["bg"] and d["s1"] == design.DARK["layer"]
    assert l["s1"] == design.LIGHT["layer"] and l["text"] == design.LIGHT["text"]
    assert d["fail"] == design.STATUS["fail"] and d["pass"] == design.STATUS["pass"]
    assert d["accent"] == design.DARK["accent"] and d["onAccent"] == design.DARK["on_accent"]
    assert (d["radius"], d["radiusSmall"], d["strip"]) == (8, 5, 4)
    assert not hasattr(view, "_DARK") and not hasattr(view, "_LIGHT")


def test_qml_has_no_colour_literals():
    for name in sorted(os.listdir(QML_DIR)):
        if name.endswith(".qml"):
            with open(os.path.join(QML_DIR, name), encoding="utf-8") as f:
                text = f.read()
            found = re.findall(r'"#[0-9A-Fa-f]{3,8}"', text) + re.findall(r"Qt\.rgba\(\s*[0-9.]", text)
            assert not found, (name, found)


def test_run_view_cards_carry_the_strip():
    """The verdict card and each side of the board show the state as a
    T.strip-wide bar on the left, as the widget cards do."""
    for name in ("DecisionColumn.qml", "SideSegment.qml"):
        with open(os.path.join(QML_DIR, name), encoding="utf-8") as f:
            text = f.read()
        assert 'objectName: "stateStrip"' in text and "width: T.strip" in text, name


# ---------------------------------------------------------------- Task 4: Vision Result
WEB = os.path.join(HERE, "vision_station", "results_app", "web")
_NEUTRAL = re.compile(r"rgba\(\s*(0\s*,\s*0\s*,\s*0|255\s*,\s*255\s*,\s*255)\s*,")


def test_web_page_has_no_colour_literals():
    """Every colour of the page comes from design.web_tokens: no hex, and no
    rgba() with a hue (black and white veils and shadows are neutral)."""
    with open(os.path.join(WEB, "app.css"), encoding="utf-8") as f:
        css = f.read()
    assert re.findall(r"#[0-9A-Fa-f]{3,8}\b", css) == []
    hued = [m.group(0) for m in re.finditer(r"rgba\([^)]*\)", css) if not _NEUTRAL.match(m.group(0))]
    assert hued == [], hued


def test_web_tokens_are_the_palette():
    d, l = design.web_tokens(True), design.web_tokens(False)
    assert d["--bg"] == design.DARK["bg"] and l["--bg"] == design.LIGHT["bg"]
    assert d["--layer"] == design.DARK["layer"] and d["--accent"] == design.DARK["accent"]
    assert d["--pass"] == design.STATUS["pass"] and d["--fail-ink"] == design.DARK["critical_text"]
    assert (d["--r"], d["--r-small"], d["--strip"]) == ("8px", "5px", "4px")
    assert set(d) == set(l)


def test_state_carries_the_current_tokens_after_a_switch():
    import json
    app = _qapp()
    from vision_station.ui import theme
    from vision_station.results_app.app import ResultWindow
    w = ResultWindow(None)
    try:
        theme.apply(app, "dark")
        assert json.loads(w.bridge.state())["tokens"]["--bg"] == design.DARK["bg"]
        theme.apply(app, "light")
        s = json.loads(w.bridge.state())
        assert s["theme"] == "light" and s["tokens"]["--bg"] == design.LIGHT["bg"]
        assert w.view.page().backgroundColor().name().upper() == design.LIGHT["bg"]
    finally:
        w.close()
        w.deleteLater()
        app.processEvents()


# ---------------------------------------------------------------- Task 5: glass, classic
def _rgba(hex_colour, alpha):
    h = hex_colour.lstrip("#")
    return "rgba(%d,%d,%d,%s)" % (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha)


def test_glass_tint_follows_the_palette():
    app = _qapp()
    from vision_station.ui import glass, theme
    for mode, P in (("dark", design.DARK), ("light", design.LIGHT)):
        theme.apply(app, mode)
        c = glass.tint()
        assert c.name().upper() == P["bg"] and c.alpha() == 215, (mode, c.name())


def test_frosted_surfaces_take_the_palette_colours():
    from vision_station.ui import glass
    g = glass.tokens(design.DARK, True)
    assert g["flyout"] == _rgba(design.DARK["flyout"], "0.70")
    assert g["float"] == _rgba(design.DARK["flyout"], "0.82")
    assert g["layer_alt"] == _rgba(design.DARK["layer"], "0.30")


def test_the_classic_window_draws_icons_in_the_theme_ink():
    with open(os.path.join(HERE, "vision_station", "ui", "classic_window.py"), encoding="utf-8") as f:
        assert "#DCE3EA" not in f.read()
    from vision_station.ui import classic_window, theme
    assert classic_window.theme is theme, "theme.color() in the classic window would raise NameError"


# ---------------------------------------------------------------- final review fixes
def test_words_on_state_fills_are_readable():
    """Numbers on a side's pass/fail circle and fault tags: dark ink on the
    bright state colours (white was 1.95:1 on pass)."""
    from vision_station.ui.inspect import view
    for dark in (True, False):
        t = view.tokens(dark)
        for fill in ("pass", "fail", "warn"):
            assert design.contrast(t["onState"], t[fill]) >= 4.5, (dark, fill)
        assert design.contrast(t["onAccent"], t["accent"]) >= 4.5, dark
    with open(os.path.join(QML_DIR, "SideSegment.qml"), encoding="utf-8") as f:
        seg = f.read()
    assert 'seg.sideState === "now" ? T.onAccent' in seg


def test_light_run_view_cards_stand_off_the_column():
    from vision_station.ui.inspect import view
    for dark in (True, False):
        t = view.tokens(dark)
        assert t["s2"] != t["s1"] and t["s3"] != t["line"], dark


def test_side_strip_stays_inside_the_rounded_corners():
    with open(os.path.join(QML_DIR, "SideSegment.qml"), encoding="utf-8") as f:
        seg = f.read()
    block = seg[seg.index('objectName: "stateStrip"'):]
    block = block[:block.index("\n    }")]
    assert "radius: T.strip / 2" in block and "topMargin: seg.radius" in block, block


def test_result_page_has_its_colours_before_the_first_poll():
    """The page's colours are injected before its scripts run: until the
    first state arrived, text painted black on the dark page."""
    app = _qapp()
    from vision_station.ui import theme
    from vision_station.results_app.app import ResultWindow
    theme.apply(app, "dark")
    w = ResultWindow(None)
    try:
        scripts = w.view.page().scripts().find("vs-tokens")
        assert scripts, "no token script"
        src = scripts[0].sourceCode()
        assert design.DARK["text"] in src and design.DARK["layer"] in src
    finally:
        w.close()
        w.deleteLater()
        app.processEvents()


def test_vision_result_follows_the_station_appearance_setting(tmp_path, monkeypatch):
    """Settings > Appearance changed in Vision Station (another process):
    Vision Result follows on its next poll, without a restart."""
    import json
    from PySide6.QtCore import QSettings
    app = _qapp()
    from vision_station.ui import main_window, theme
    from vision_station.results_app import app as result_app
    ini = str(tmp_path / "station.ini")
    monkeypatch.setattr(main_window, "_app_settings", lambda: QSettings(ini, QSettings.IniFormat))
    QSettings(ini, QSettings.IniFormat).setValue("theme", "light")
    theme.apply(app, "light")
    w = result_app.ResultWindow(None)
    try:
        assert json.loads(w.bridge.state())["theme"] == "light"
        qs = QSettings(ini, QSettings.IniFormat)
        qs.setValue("theme", "dark")
        qs.sync()
        w._theme_checked = 0.0                 # the next poll checks again
        s = json.loads(w.bridge.state())
        assert s["theme"] == "dark" and s["tokens"]["--bg"] == design.DARK["bg"]
    finally:
        w.close()
        w.deleteLater()
        app.processEvents()
