//! Every icon as it is drawn, on and switched off, light and dark, against
//! Python's (tools/record_design.py): 48 px, as 8 x 8 fields' mean colours.
use serde_json::Value;
use slint::ComponentHandle;
use vs_ui::{follow_theme, testing as t, theme};

slint::slint! {
    #[edition = "1.19"]
    import { Theme, Icon } from "slint/all.slint";
    export { Theme }
    export component Sheet inherits Window {
        in property <[string]> names;
        in property <bool> on;
        background: Theme.page;
        for name[i] in names: Icon {
            x: Math.mod(i, 12) * 48px;
            y: Math.floor(i / 12) * 48px;
            size: 48px;
            name: name;
            enabled: on;
        }
    }
}

/// Two programs smooth an outline's edge differently: a field of 36 points may
/// differ by this much of 255 for it. A wrong or shifted icon differs by far more.
const EDGE: i64 = 8;

#[test]
fn icons() {
    t::no_screen();
    let cases: serde_json::Map<String, Value> = serde_json::from_str(include_str!("cases/icons.json")).unwrap();
    let names: Vec<slint::SharedString> = cases.keys().filter_map(|k| k.strip_prefix("light/")?.strip_suffix("/on")).map(Into::into).collect();
    let ui = Sheet::new().unwrap();
    follow_theme!(ui);
    ui.set_names(slint::ModelRc::new(slint::VecModel::from(names.clone())));
    t::show(&ui, 576, 48 * names.len().div_ceil(12) as u32, 1.0);
    let (mut worst, mut n, mut bad) = (0, 0, vec![]);
    for mode in ["light", "dark"] {
        theme::apply(mode);
        for state in ["on", "off"] {
            ui.set_on(state == "on");
            t::wait(50);
            let p = t::picture(ui.window());
            t::save(ui.window(), format!("../../.check/ui/icons-{mode}-{state}.png"));
            for (i, name) in names.iter().enumerate() {
                let key = format!("{mode}/{name}/{state}");
                let want = cases[&key].as_str().unwrap();
                let (mut most, x0, y0) = (0, i % 12 * 48, i / 12 * 48);
                for f in 0..64 {
                    let mut sum = [0i64; 3];
                    for (x, y) in (0..36).map(|k| (x0 + f % 8 * 6 + k % 6, y0 + f / 8 * 6 + k / 6)) {
                        let c = p.as_slice()[y * p.width() as usize + x];
                        sum = [sum[0] + c.r as i64, sum[1] + c.g as i64, sum[2] + c.b as i64];
                    }
                    for (c, s) in sum.iter().enumerate() {
                        let at = f * 6 + c * 2;
                        most = most.max((s / 36 - i64::from_str_radix(&want[at..at + 2], 16).unwrap()).abs());
                    }
                }
                worst = worst.max(most);
                n += 1;
                if most > EDGE {
                    bad.push(format!("{key}: a field differs by {most}"));
                }
            }
        }
    }
    println!("{n} drawn icons, {} differ (the others by {worst} of 255 at most)", bad.len());
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}
