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
