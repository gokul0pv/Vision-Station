//! The look every window shares: colours, sizes and typefaces of
//! vision_station/ui/design.py, the icons, the controls (slint/, imported by
//! other crates as "@vs/all.slint"), dialogs, and helpers around windows.
pub mod chart;
pub mod design;
pub mod dialogs;
pub mod files;
pub mod hints;
pub mod icons;
pub mod picker;
pub mod picture;
pub mod rows;
#[cfg(feature = "testing")]
pub mod testing;
pub mod theme;
pub mod tree;
pub mod window;

pub use theme::{colour, init};

/// A control's number as it was typed: 0.7, not 0.699999988 (Slint counts in f32).
pub fn exact(v: f32) -> f64 {
    v.to_string().parse().unwrap_or(0.0)
}

#[allow(clippy::all)]
pub(crate) mod ui {
    slint::include_modules!();
}
