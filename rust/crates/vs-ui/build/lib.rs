//! For a window crate's build.rs:
//!
//! ```ignore
//! fn main() { vs_ui_build::compile("ui/main.slint"); }
//! ```
//!
//! Its .slint files then `import { Button, Theme } from "@vs/all.slint";`.
//! The fonts are not in here: `vs_ui::init()` registers them once for the
//! whole program.
use std::collections::HashMap;
use std::path::PathBuf;

/// Where the shared .slint files are.
pub fn library() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().join("slint")
}

/// The settings every window crate is compiled with.
pub fn config() -> slint_build::CompilerConfiguration {
    slint_build::CompilerConfiguration::new()
        .with_library_paths(HashMap::from([
            ("vs".to_string(), library()),
            // the picture display: "@canvas/display.slint"
            ("canvas".to_string(), library().join("../../vs-canvas/slint")),
            // the job editor's side panels: "@tools/panels.slint"
            ("tools".to_string(), library().join("../../vs-win-tools/slint")),
        ]))
        .with_edition((1, 19))
        .with_style("fluent".into())
        .embed_resources(slint_build::EmbedResourcesKind::EmbedFiles)
}

/// Compiles the crate's one main file (it exports every window of the crate).
pub fn compile(main: &str) {
    if let Err(e) = slint_build::compile_with_config(main, config()) {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
