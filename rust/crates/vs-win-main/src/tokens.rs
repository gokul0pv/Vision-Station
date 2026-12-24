//! The Inspect view's colours (tokens() of ui/inspect/view.py): the design's
//! own, and tints mixed from them. Solid also with the glass effect.
use slint::Color;
use vs_ui::design::colour_of;

/// `a` blended toward `b` by `t`.
fn mix(a: Color, b: Color, t: f32) -> Color {
    let m = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t).round_ties_even() as u8;
    Color::from_rgb_u8(m(a.red(), b.red()), m(a.green(), b.green()), m(a.blue(), b.blue()))
}
fn alpha(c: Color, a: f32) -> Color {
    Color::from_argb_u8((a * 255.0).round_ties_even() as u8, c.red(), c.green(), c.blue())
}

/// Every colour by its name there.
pub fn tokens(dark: bool) -> Vec<(&'static str, Color)> {
    let p = |n: &str| colour_of(n, dark, false);
    let on = colour_of("on_accent", true, false); // dark ink on the bright fills
    let (layer, text, accent, bg) = (p("layer"), p("text"), p("accent"), p("bg"));
    let (pass, fail, warn, white) = (p("pass"), p("fail"), p("warn"), Color::from_rgb_u8(255, 255, 255));
    let tint = if dark { 0.18 } else { 0.12 };
    let or = |a: Color, b: Color| if dark { a } else { b };
    vec![
        ("bg", bg), ("s1", layer), ("s2", or(p("flyout"), p("layer_alt"))), ("s3", p("divider")), ("line", p("stroke")), ("line2", p("stroke_strong")),
        ("text", text), ("text2", p("text2")), ("muted", p("text3")), ("passInk", p("success_text")), ("failInk", p("critical_text")),
        ("warnInk", p("caution_text")), ("accentInk", p("accent_text")), ("stage", p("canvas")), ("pass", pass), ("fail", fail), ("warn", warn),
        ("accent", accent), ("onAccent", p("on_accent")), ("onState", on), ("onWarn", on), ("busyBg", mix(layer, accent, tint)),
        ("busyLine", mix(layer, accent, 0.35)), ("busyText", mix(text, p("accent_text"), 0.35)), ("busyInk", p("accent_text")),
        ("turnBg", mix(layer, warn, tint)), ("turnLine", mix(layer, warn, 0.35)), ("turnInk", p("caution_text")),
        ("turnText", or(mix(text, p("caution_text"), 0.3), p("text2"))), ("passBg", mix(layer, pass, tint)), ("failBg", mix(layer, fail, tint)),
        ("failSoft", alpha(fail, 0.08)), ("failEdge", alpha(fail, 0.55)), ("failEdgeSoft", alpha(fail, 0.25)), ("nowSoft", alpha(accent, 0.09)),
        ("turnSoft", alpha(warn, 0.10)), ("onStateSoft", alpha(on, 0.80)), ("track", or(alpha(white, 0.12), alpha(text, 0.10))),
        ("keyBg", alpha(p("on_accent"), 0.18)), ("veil", or(alpha(bg, 0.92), alpha(white, 0.94))), ("veilSoft", or(alpha(bg, 0.85), alpha(white, 0.90))),
        ("sweep0", alpha(accent, 0.0)), ("sweep1", alpha(accent, 0.20)), ("sweep2", alpha(p("accent_text"), 0.85)),
    ]
}

/// Into the window's own copy of them.
pub fn fill(t: &crate::ui::T, dark: bool) {
    t.set_dark(dark);
    for (name, c) in tokens(dark) {
        match name {
            "bg" => t.set_bg(c),
            "s1" => t.set_s1(c),
            "s2" => t.set_s2(c),
            "s3" => t.set_s3(c),
            "line" => t.set_line(c),
            "line2" => t.set_line2(c),
            "text" => t.set_text(c),
            "text2" => t.set_text2(c),
            "muted" => t.set_muted(c),
            "passInk" => t.set_passInk(c),
            "failInk" => t.set_failInk(c),
            "warnInk" => t.set_warnInk(c),
            "accentInk" => t.set_accentInk(c),
            "stage" => t.set_stage(c),
            "pass" => t.set_pass(c),
            "fail" => t.set_fail(c),
            "warn" => t.set_warn(c),
            "accent" => t.set_accent(c),
            "onAccent" => t.set_onAccent(c),
            "onState" => t.set_onState(c),
            "onWarn" => t.set_onWarn(c),
            "busyBg" => t.set_busyBg(c),
            "busyLine" => t.set_busyLine(c),
            "busyText" => t.set_busyText(c),
            "busyInk" => t.set_busyInk(c),
            "turnBg" => t.set_turnBg(c),
            "turnLine" => t.set_turnLine(c),
            "turnInk" => t.set_turnInk(c),
            "turnText" => t.set_turnText(c),
            "passBg" => t.set_passBg(c),
            "failBg" => t.set_failBg(c),
            "failSoft" => t.set_failSoft(c),
            "failEdge" => t.set_failEdge(c),
            "failEdgeSoft" => t.set_failEdgeSoft(c),
            "nowSoft" => t.set_nowSoft(c),
            "turnSoft" => t.set_turnSoft(c),
            "onStateSoft" => t.set_onStateSoft(c),
            "track" => t.set_track(c),
            "keyBg" => t.set_keyBg(c),
            "veil" => t.set_veil(c),
            "veilSoft" => t.set_veilSoft(c),
            "sweep0" => t.set_sweep0(c),
            "sweep1" => t.set_sweep1(c),
            "sweep2" => t.set_sweep2(c),
            _ => unreachable!("{name}"),
        }
    }
}
