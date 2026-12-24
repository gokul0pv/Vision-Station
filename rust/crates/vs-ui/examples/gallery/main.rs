//! Every control in one window: cargo run -p vs-ui --example gallery
mod ui;

fn main() {
    vs_ui::theme::apply("system");
    let ui = ui::make();
    vs_ui::window::show(&ui, &serde_json::Value::Null);
    slint::run_event_loop().unwrap();
}
