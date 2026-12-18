# One design: Line console — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every screen — main window and dialogs (Qt widgets), the Run View (Qt Quick) and Vision Result (web) — draws from one palette, the "Line console" look the user picked on 2026-12-17, in light and dark.

**Architecture:** `vision_station/ui/design.py` stays the only file that holds colours, fonts and radii. The Qt Quick view and the Vision Result page stop carrying their own palettes. They get theirs from `design.py`: `inspect/view.tokens(dark)` maps design keys, and `design.web_tokens(dark)` gives CSS variables that the page applies from the bridge state. A theme switch already reaches all three (12-17 fix: `set_theme` → `set_dark`; the web page polls `state().theme`).

**Tech Stack:** PySide6 6.x (widgets QSS, Qt Quick), QtWebEngine page (HTML/CSS/JS), pytest offscreen.

**Spec:** `docs/superpowers/specs/2026-12-17-line-console-mockup.html` (open with `?dir=b&screen=run|settings|result`), `build/unified/` mockup renders (local). The user picked mockup **B**.

## Global Constraints

- Dark palette (from mockup B, exact): bg `#0D1822`, sidebar `#0D1822`, layer `#12212E`, layer_alt `#152635`, flyout `#182B3A`, control surface `#182B3A`, stroke `#22394C`, stroke_strong `#2D4A61`, text `#E8F0F7`, text2 `#A6B8C8`, text3 `#6F8597`, accent `#22A6E0`, on_accent `#04121C`, accent_text `#5CC3F0`, ink `#C9D8E5`, success_text `#5BE58C`, critical_text `#FF7B7C`, caution_text `#FFC757`, canvas `#07090C`.
- Light palette (derived, same hues): bg `#E9EFF4`, sidebar `#E9EFF4`, layer `#FFFFFF`, layer_alt `#F4F7FA`, flyout `#FFFFFF`, stroke `#C9D6E2`, stroke_strong `#AFC0CF`, text `#0E1A24`, text2 `#3E5366`, text3 `#5C7083`, accent `#0973A8`, on_accent `#FFFFFF`, accent_text `#0A6FA1`, ink `#2A3C4C`, success_text `#167A3C`, critical_text `#C0262A`, caution_text `#8A5700`, canvas `#07090C`.
- State marker colours, both modes (`STATUS`): pass `#2FD46B`, fail `#FF4D4F`, warn `#FFB020`, idle `#6F8597`.
- Radii: controls 5 px, cards 8 px, large 10 px. State strip on a card that has a result: 4 px, on the left edge, in the state's marker colour.
- Font: Inter (bundled), tabular figures for numbers. Sentence case everywhere; no all-caps labels; no middle-dot joins in new labels.
- Text contrast ≥ 4.5:1 for text, text2, accent_text, success_text, critical_text, caution_text on both layer and bg, and on_accent on accent, both modes.
- No colour literal (`#rgb`, `#rrggbb`) left in `ui/inspect/qml/*.qml` or `results_app/web/app.css`; they read `T.*` / `var(--*)`.
- Settings › Results OK/NG colours (`core/annotate.set_look`) keep driving the boxes drawn on pictures; this plan does not touch `annotate.py`.
- Animations stay cheap (transitions only, no loops): line PCs are i3.

## Review Focus

1. A theme switch while Vision Result is open: the page's CSS variables must change on the next poll, not only the `data-theme` attribute (Task 4 test `test_state_carries_the_current_tokens_after_a_switch`).
2. Frosted glass ON (the user's setting) with the new palette: the glass tint must come from the palette's bg, or the frost shows the old grey (Task 5 test `test_glass_tint_follows_the_palette`).
3. Run View states the mockup did not draw, "inspecting" and "turn the board": they must use tokens, not the hand-picked hexes in `DecisionColumn.qml` / `SideSegment.qml` (Task 3 test `test_qml_has_no_colour_literals`).
4. Light mode, which the mockup did not show: contrast must hold (Task 1 test `test_text_contrast_holds_in_both_modes`).
5. The user's own OK/NG colours: boxes on pictures stay in the user's colours, the strip and chips use `STATUS` (Task 2 test `test_user_result_colours_still_reach_pictures`).

---

### Task 1: Line console palette in design.py

**Files:**
- Modify: `vision_station/ui/design.py` (`STATUS`, `LIGHT`, `DARK`, `METRICS`, module docstring's description of the look)
- Test: `tests/test_design_unified.py` (new)

**Interfaces:**
- Produces: `design.LIGHT`, `design.DARK` (same key set as today plus `"strip": "4px"`), `design.STATUS`, `design.METRICS["r_control"]=5`, `["r_card"]=8`, `["r_large"]=10`, `design.contrast(fg: str, bg: str) -> float` (WCAG ratio, `#rrggbb` only).

- [ ] **Step 1: Write the failing tests**

```python
def test_dark_is_the_line_console():
    D = design.DARK
    assert (D["bg"], D["layer"], D["accent"], D["text"]) == ("#0D1822", "#12212E", "#22A6E0", "#E8F0F7")
    assert design.STATUS == {"pass": "#2FD46B", "fail": "#FF4D4F", "warn": "#FFB020", "idle": "#6F8597"}

def test_light_and_dark_name_the_same_colours():
    assert set(design.LIGHT) == set(design.DARK)

def test_text_contrast_holds_in_both_modes():
    for P in (design.LIGHT, design.DARK):
        for fg in ("text", "text2", "accent_text", "success_text", "critical_text", "caution_text"):
            for bg in ("layer", "bg"):
                assert design.contrast(P[fg], P[bg]) >= 4.5, (fg, bg, P[fg], P[bg])
        assert design.contrast(P["on_accent"], P["accent"]) >= 4.5

def test_radii_are_the_console_ones():
    assert (design.METRICS["r_control"], design.METRICS["r_card"], design.METRICS["r_large"]) == (5, 8, 10)
```

- [ ] **Step 2: Run** `python -m pytest tests/test_design_unified.py -q`. Expected: 4 failed.
- [ ] **Step 3: Implement.** Set the Global Constraints values. Keys not listed there (control tints, selected, scroll, *_bg, *_solid, tooltip, float, segment_bg, input_bottom, divider, subtle_*, accent_hover/pressed/subtle) are rederived from the new base colours with the same alpha as today (for example dark `selected` = accent `#22A6E0` at 0.22). Add `contrast()`.
- [ ] **Step 4: Run** the new tests plus `tests/test_glass.py tests/test_glass_and_layout.py tests/test_settings_and_parts.py tests/test_theme_switch_1217.py`. Expected: all pass. A test that pins an old palette hex is updated to read `design.DARK[...]`, not a new literal.
- [ ] **Step 5: Commit** `design: Line console palette (user's pick 12-17)`.

### Task 2: State strip on result cards (widgets)

**Files:**
- Modify: `vision_station/ui/design.py` (STYLESHEET), `vision_station/ui/main_window.py` (cards that carry `tone`: the run page verdict, job rows' edge, the badge; set `strip=True` property)
- Test: `tests/test_design_unified.py`

**Interfaces:**
- Consumes: `design.STATUS`, `theme.set_tone(widget, tone)`.
- Produces: QSS selector `*[strip="true"][tone="pass|fail|warn"]` → `border-left: 4px solid STATUS[tone]`; idle draws no strip.

- [ ] **Step 1: Failing tests:** `test_stylesheet_draws_a_strip_for_each_state` asserts that `build_stylesheet(DARK, glyphs)` contains `border-left: 4px solid #FF4D4F` under a `[tone="fail"]` strip selector, and likewise for pass and warn. `test_user_result_colours_still_reach_pictures`: after `annotate.set_look("#FFB900", "#10893E")`, `annotate.colour_hex("pass") == "#FFB900"` and `design.STATUS["pass"] == "#2FD46B"`. Reset with `set_look()`.
- [ ] **Step 2: Run.** Expected: the strip test fails.
- [ ] **Step 3: Implement** the rule and set `strip=True` on those cards.
- [ ] **Step 4: Run** `tests/test_design_unified.py tests/test_board_cycle.py tests/test_quickbuild.py`. Expected: pass. The timing test `test_closing_while_engines_warm_up_does_not_crash` needs an idle PC.
- [ ] **Step 5: Commit** `design: state strip on result cards`.

### Task 3: Run View (Qt Quick) reads design.py

**Files:**
- Modify: `vision_station/ui/inspect/view.py` (delete `_DARK`, `_LIGHT`, `_STATE`; `tokens(dark)` maps from design), `vision_station/ui/inspect/qml/DecisionColumn.qml`, `FaultBox.qml`, `PrimaryButton.qml`, `ShiftStrip.qml`, `SideSegment.qml`, `InspectView.qml` (a left strip on the decision card and on the job segments, `T.strip` wide)
- Test: `tests/test_design_unified.py`

**Interfaces:**
- Consumes: `design.LIGHT/DARK/STATUS/METRICS`.
- Produces: `view.tokens(dark) -> dict` with every key the QML reads today (`bg s1 s2 s3 line line2 text text2 muted passInk failInk warnInk accentInk stage busyBg busyLine busyText turnBg turnLine onState pass fail warn accent font fontDisplay mono dark`), plus new keys `onAccent`, `busyInk`, `turnInk`, `turnText`, `radius`, `radiusSmall`, `strip`.
- Mapping: bg←bg, s1←layer, s2←flyout, s3←stroke, line←stroke, line2←stroke_strong, text←text, text2←text2, muted←text3, passInk←success_text, failInk←critical_text, warnInk←caution_text, accentInk←accent_text, stage←canvas, pass/fail/warn←STATUS, accent←accent, onAccent←on_accent, font and fontDisplay←`design.family()` (Inter), mono←MONO_FONTS[0] present on the PC. busy*/turn* are accent and caution tints at the same alphas as today's values.

- [ ] **Step 1: Failing tests:** `test_run_view_colours_come_from_design` checks `tokens(True)["bg"] == design.DARK["bg"]`, `tokens(False)["s1"] == design.LIGHT["layer"]` and `tokens(True)["fail"] == design.STATUS["fail"]`. `test_qml_has_no_colour_literals` asserts that `re.findall(r'"#[0-9A-Fa-f]{3,8}"', qml_text)` is empty for every `qml/*.qml`.
- [ ] **Step 2: Run.** Expected: both fail.
- [ ] **Step 3: Implement** the mapping. Replace each QML literal with its token (`"#FFFFFF"` on a state fill becomes `T.onState`, the inspecting/turn hexes become `T.busyInk`/`T.turnInk`/`T.turnText`, the ShiftStrip `#0C0E10` becomes `T.bg`). Use `T.radius` for card radii.
- [ ] **Step 4: Run** `tests/test_design_unified.py tests/test_inspect_qml.py tests/test_inspect_embed.py tests/test_inspect_models.py tests/test_theme_switch_1217.py`. Expected: pass.
- [ ] **Step 5: Commit** `run view: colours from design.py`.

### Task 4: Vision Result page reads design.py

**Files:**
- Modify: `vision_station/ui/design.py` (add `web_tokens`), `vision_station/results_app/app.py` (state carries tokens; first-paint background from tokens), `results_app/web/app.css` (only `var(--*)`; delete the `[data-theme="dark"]` colour overrides that the variables now cover), `results_app/web/app.js` (apply variables when `s.tokens` changes), `results_app/web/index.html` (first paint: `bg` from the query)
- Test: `tests/test_design_unified.py`, `tests/test_results_app.py` (line 239: expect `design.DARK["bg"]` / `design.LIGHT["bg"]`)

**Interfaces:**
- Consumes: `design.LIGHT/DARK/STATUS/METRICS`.
- Produces: `design.web_tokens(dark: bool) -> dict[str, str]`, keys are CSS custom property names: `--bg --layer --layer-alt --line --line-strong --text --mute --faint --accent --on-accent --accent-text --pass --fail --warn --idle --pass-ink --fail-ink --warn-ink --r --r-small --strip --glass --glass-line`. `Bridge.state()["tokens"]` is that dict for the current mode.

- [ ] **Step 1: Failing tests:** `test_web_page_has_no_colour_literals` asserts that `re.findall(r'#[0-9A-Fa-f]{3,8}\b', css)` is empty for `app.css`. `test_state_carries_the_current_tokens_after_a_switch`: Host offscreen as in test_results_app, `theme.apply(app, "dark")`, then `state()["tokens"]["--bg"] == design.DARK["bg"]`; `theme.apply(app, "light")`, then `== design.LIGHT["bg"]`.
- [ ] **Step 2: Run.** Expected: both fail.
- [ ] **Step 3: Implement.** In `render(s)`, app.js applies `s.tokens` to `document.documentElement.style.setProperty` only when they changed (reuse `changed("tokens", s.tokens)`). The `.glass` surface becomes a solid `--layer`, with `--glass` = layer at 0.92 alpha, so the page matches the station. The flow strip and verdict take the 4 px strip. `ResultWindow` first-paint colour and the `?bg=` query come from `design.web_tokens(dark)["--bg"]`.
- [ ] **Step 4: Run** `tests/test_design_unified.py tests/test_results_app.py`. Expected: pass.
- [ ] **Step 5: Commit** `vision result: colours from design.py`.

### Task 5: Glass tint and classic window follow the palette

**Files:**
- Modify: `vision_station/ui/glass.py` (`TINT` and `FLUENT` base colours derived from `bg`/`layer` of the palette), `vision_station/ui/classic_window.py:1077,3400` (`ink="#DCE3EA"` becomes the theme's ink)
- Test: `tests/test_design_unified.py`

**Interfaces:**
- Consumes: `design.LIGHT/DARK`, `theme.color`.
- Produces: `glass.tint()` returns `QColor(design.<mode>["bg"])` with alpha 215.

- [ ] **Step 1: Failing test:** `test_glass_tint_follows_the_palette`: after `theme.apply(app, "dark")`, `glass.tint().name().upper() == design.DARK["bg"]` and `glass.tint().alpha() == 215`; the same for light.
- [ ] **Step 2: Run.** Expected: fail (today it is `#202020`).
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `tests/test_design_unified.py tests/test_glass.py tests/test_glass_and_layout.py`. Expected: pass.
- [ ] **Step 5: Commit** `glass: tint from the palette`.

### Task 6: Look at it, then ship

**Files:**
- Create: `tests/_shots_unified.py` (scratch, not collected: leading underscore)
- Output: `build/unified/<screen>_<mode>.png`

- [ ] **Step 1:** With `QT_QPA_PLATFORM=windows` and a private settings ini (never the user's: COM7 light), capture the Run View (`view.grabWindow()`), Build, History, Settings (all 8 pages) and Vision Result (`view.grab()`), each in light and dark, glass on and off.
- [ ] **Step 2:** Compare against the mockup (`?dir=b`): same surfaces, strip, radii and accent on every screen. Fix any screen that still shows the old grey or blue.
- [ ] **Step 3:** Run the full suite file by file (`ls tests/test_*.py | xargs -P 4 ...`) while the PC is idle. Expected: all pass.
- [ ] **Step 4:** `python packaging/build.py` with both programs closed. Expected: smoke ok, stamp printed, installed hashes match staging.
- [ ] **Step 5: Commit** `one design: Line console across station, run view and Vision Result`.
