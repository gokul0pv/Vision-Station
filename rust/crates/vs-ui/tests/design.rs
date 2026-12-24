//! Every colour, size and rule of the look, against Python's
//! (tools/record_design.py): the Rust tables, the values the windows really
//! have, the key hints, and the colour pickers' rules.
use serde_json::Value;
use slint::ComponentHandle;
use vs_ui::picker::{self, Pair, Picker};
use vs_ui::{design, follow_theme, hints, icons, testing, theme};

slint::slint! {
    #[edition = "1.19"]
    import { Theme } from "slint/all.slint";
    export { Theme }
    export component Probe inherits Window {
        pure public function px(l: length) -> float { l / 1px }
        pure public function ms(l: duration) -> float { l / 1ms }
    }
}

fn cases() -> Value {
    serde_json::from_str(include_str!("cases/design.json")).unwrap()
}
fn rgba(c: slint::Color) -> [u64; 4] {
    [c.red(), c.green(), c.blue(), c.alpha()].map(u64::from)
}
fn of(v: &Value) -> [u64; 4] {
    std::array::from_fn(|i| v[i].as_u64().unwrap())
}
fn hex(c: &Value) -> &str {
    c.as_str().unwrap_or("")
}

/// The colour the windows have under a Python name.
fn shown(t: &Theme, name: &str) -> slint::Color {
    macro_rules! pick { ($($n:ident $g:ident),*) => { match name { $(stringify!($n) => t.$g(),)* _ => panic!("{name}: not in theme.slint") } } }
    pick!(bg get_bg, bg_alt get_bg_alt, sidebar get_sidebar, layer get_layer, layer_alt get_layer_alt, flyout get_flyout, float get_float, canvas get_canvas,
        control get_control, control_hover get_control_hover, control_pressed get_control_pressed, control_disabled get_control_disabled,
        subtle_hover get_subtle_hover, subtle_pressed get_subtle_pressed, selected get_selected, segment_bg get_segment_bg,
        stroke get_stroke, stroke_strong get_stroke_strong, divider get_divider, input_bottom get_input_bottom,
        text get_text, text2 get_text2, text3 get_text3, text_disabled get_text_disabled,
        accent get_accent, accent_hover get_accent_hover, accent_pressed get_accent_pressed, on_accent get_on_accent, accent_subtle get_accent_subtle,
        accent_text get_accent_text, ink get_ink, tooltip get_tooltip, scroll get_scroll, scroll_hover get_scroll_hover,
        success_bg get_success_bg, success_text get_success_text, critical_bg get_critical_bg, critical_text get_critical_text,
        caution_bg get_caution_bg, caution_text get_caution_text, success_solid get_success_solid, critical_solid get_critical_solid, caution_solid get_caution_solid,
        pass get_pass, fail get_fail, warn get_warn, idle get_idle)
}

#[test]
fn colours_and_sizes() {
    testing::no_screen();
    let (c, mut n) = (cases(), 0);
    let p = Probe::new().unwrap();
    follow_theme!(p);
    let t = p.global::<Theme>();
    for (glass, dark, key) in [(false, false, "light"), (false, true, "dark"), (true, false, "glass_light"), (true, true, "glass_dark")] {
        theme::apply(if dark { "dark" } else { "light" });
        theme::set_glass(glass);
        let all = c[key].as_object().unwrap();
        assert_eq!(all.len(), design::PALETTE.len());
        for (name, want) in all {
            assert_eq!(rgba(design::colour_of(name, dark, glass)), of(want), "design.rs {key} {name}");
            assert_eq!(rgba(shown(&t, name)), of(want), "theme.slint {key} {name}");
            n += 2;
        }
        for (name, want) in c["status"].as_object().unwrap() {
            assert_eq!(rgba(design::colour_of(name, dark, glass)), of(want));
            assert_eq!(rgba(shown(&t, name)), of(want));
            assert_eq!(rgba(t.invoke_tone_mark(name.into())), of(want));
        }
        for (tone, want) in c["tones"][if dark { "dark" } else { "light" }].as_object().unwrap() {
            assert_eq!(rgba(t.invoke_tone_text(tone.into())), of(want));
            assert_eq!(rgba(design::colour_of(design::tone_text(tone), dark, false)), of(want));
        }
        assert_eq!(rgba(t.get_page()), of(&c[if dark { "dark" } else { "light" }]["bg"]));
        assert_eq!(rgba(t.get_edge_low()), of(&c["edge_low"][dark as usize]));
    }
    theme::set_glass(false);
    for (style, pt) in c["type_pt"].as_object().unwrap() {
        let want = pt.as_f64().unwrap() as f32 * 96.0 / 72.0;
        let have = match style.as_str() {
            "caption" => t.get_t_caption(), "small" => t.get_t_small(), "body" => t.get_t_body(), "callout" => t.get_t_callout(), "title3" => t.get_t_title3(),
            "title2" => t.get_t_title2(), "title1" => t.get_t_title1(), "figure" => t.get_t_figure(), "verdict" => t.get_t_verdict(), s => panic!("{s}"),
        };
        assert!((have - want).abs() < 0.001 && (design::type_px(style) - want).abs() < 0.001, "{style} {have} {want}");
        n += 1;
    }
    let m = &c["metrics"];
    for (key, slint, rust) in [("r_control", t.get_r_control(), design::R_CONTROL), ("r_card", t.get_r_card(), design::R_CARD), ("r_large", t.get_r_large(), design::R_LARGE),
        ("control_min_h", t.get_control_min_h(), design::CONTROL_MIN_H), ("row_h", t.get_row_h(), design::ROW_H), ("sidebar_row_h", t.get_sidebar_row_h(), design::SIDEBAR_ROW_H)] {
        assert_eq!((slint as f64, rust as f64), (m[key].as_f64().unwrap(), m[key].as_f64().unwrap()), "{key}");
        n += 1;
    }
    // a field: 20 + 2 x 4 padding ("4px 11px") + 2 x 1 border
    assert_eq!((m["pad_control"].as_str(), m["pad_button"].as_str()), (Some("4px 11px"), Some("4px 16px")));
    assert_eq!((t.get_control_h(), t.get_strip()), (30.0, 4.0));
    assert_eq!(c["strip"], "4px");
    theme::set_motion(true);
    let ms: Vec<i64> = c["motion_ms"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
    assert_eq!([t.get_fade(), t.get_glide(), t.get_switch()], [ms[0], ms[2], ms[3]]);
    assert_eq!(design::MOTION_MS.map(i64::from).to_vec(), ms);
    theme::set_motion(false);
    assert_eq!([t.get_fade(), t.get_glide(), t.get_switch()], [0; 3]);
    let list = |k: &str| c[k].as_array().unwrap().iter().map(hex).collect::<Vec<_>>();
    assert_eq!(list("fonts"), design::FONTS);
    assert_eq!(list("mono"), design::MONO_FONTS);
    assert_eq!(t.get_font(), "Inter", "the bundled typeface was not registered");
    println!("{n} colours and sizes, 0 differ");
}

#[test]
fn icon_names_and_colours() {
    let c = cases();
    for (name, want) in c["icons"].as_object().unwrap() {
        let a = icons::art(name).unwrap_or_else(|| panic!("no icon {name}"));
        // a glyph is one filled outline: in the ink, in the accent, or in a colour of its own
        let have = match a.colour {
            Some(c) => format!("#{:06X}", c & 0xFF_FFFF),
            None if want[1] == "phosphor" && a.fill.is_empty() && !a.accent_fill.is_empty() => "accent".into(),
            None => "ink".into(),
        };
        assert_eq!(have, hex(&want[0]), "{name}");
        if want[1] == "phosphor" {
            assert!(a.fill.is_empty() != a.accent_fill.is_empty() && a.ink_stroke.is_empty() && a.accent_stroke.is_empty(), "{name}");
        } else {
            assert!(!a.ink_stroke.is_empty() || !a.fill.is_empty(), "{name}");
        }
    }
    assert!(icons::art("no such").is_none() && icons::art("tool:no such").is_some());
}

#[test]
fn rules() {
    let c = cases();
    for k in c["kb"].as_array().unwrap() {
        assert_eq!(hints::without_keys(hex(&k[0])), hex(&k[1]), "{k}");
        assert_eq!(k[0], k[2]);
    }
    for k in c["solid_hex"].as_array().unwrap() {
        assert_eq!(design::solid_hex(hex(&k[0])).as_deref(), k[1].as_str(), "{k}");
    }
    for k in c["contrast"].as_array().unwrap() {
        assert!((design::contrast(hex(&k[0]), hex(&k[1])) - k[2].as_f64().unwrap()).abs() < 1e-12, "{k}");
    }
    for k in c["ink_on"].as_array().unwrap() {
        assert_eq!(design::to_hex(design::ink_on(design::from_hex(hex(&k[0])))), hex(&k[1]).to_uppercase(), "{k}");
    }
    assert_eq!(c["windows_colours"].as_array().unwrap().iter().map(hex).collect::<Vec<_>>(), picker::WINDOWS_COLOURS);
    assert_eq!(c["picker"][2], picker::RECENT_MAX);
}

#[test]
fn colour_pickers() {
    let c = cases();
    let state = |p: &Pair| Value::from([&p.0, &p.1].map(|p| serde_json::json!([p.colour(), p.recent(), p.blocked().0, p.blocked().1])).to_vec());
    let mut n = 0;
    for k in c["picks"].as_array().unwrap() {
        let make = |i: usize, name| Picker::new(hex(&k["colours"][i]), &k["defaults"][i].as_array().unwrap().iter().map(hex).collect::<Vec<_>>(), name);
        let mut p = Pair::new(make(0, "OK"), make(1, "NG"));
        assert_eq!(state(&p), k["start"]);
        for s in k["steps"].as_array().unwrap() {
            let second = s[1] == 1;
            match hex(&s[0]) {
                "pick" => { p.pick(second, hex(&s[2])); }
                "set" => assert_eq!(p.set_colour(second, hex(&s[2])), s[3], "{s}"),
                _ => p.set_pair(hex(&s[2][0]), hex(&s[2][1]), hex(&s[3])),
            }
            assert_eq!(state(&p), s[4], "{s}");
            n += 1;
        }
    }
    println!("{n} picks, 0 differ");
}
