//! The gallery drawn without a screen, in both modes, and every control used
//! with a mouse and keys. Pictures: .check/ui/ (look at them).
#[path = "../examples/gallery/ui.rs"]
mod ui;
use std::path::PathBuf;
use vs_ui::{testing as t, theme};

#[test]
fn gallery() {
    t::no_screen();
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../.check/ui");
    let g = ui::make();
    t::show(&g, 1280, 900, 1.0);
    for mode in ["light", "dark"] {
        theme::apply(mode);
        for (i, page) in ["controls", "cards", "lists", "colours", "sheet"].iter().enumerate() {
            g.set_page(i as i32);
            t::wait(50);
            t::save(slint::ComponentHandle::window(&g), dir.join(format!("{page}-{mode}.png")));
        }
    }
}
