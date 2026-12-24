//! Two displays in a window: cargo run -p vs-canvas --example window
mod ui;

fn main() {
    vs_ui::theme::apply("system");
    let (ui, _hub) = ui::make();
    vs_ui::window::show(&ui, &serde_json::Value::Null);
    slint::run_event_loop().unwrap();
}
