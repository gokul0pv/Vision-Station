fn main() {
    // tests also need a window with the job editor's panels in it
    let testing = std::env::var_os("CARGO_FEATURE_TESTING").is_some();
    vs_ui_build::compile(if testing { "ui/test.slint" } else { "ui/main.slint" });
}
