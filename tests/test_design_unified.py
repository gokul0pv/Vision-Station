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
