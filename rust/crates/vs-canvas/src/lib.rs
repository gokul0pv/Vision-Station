//! The picture with its areas and results, drawn and edited with the mouse
//! (canvas.py, display.py, previews.py). All of it works without a window:
//! `Canvas` takes pointer and keys and gives events, `paint` draws it into a
//! pixel buffer. `slint/` and `glue` put it into a window.
pub mod canvas;
pub mod display;
pub mod geom;
pub mod glue;
pub mod region;
pub mod paint;
pub mod picture;
pub mod previews;
mod scene;
pub mod text;
pub mod types;

pub use canvas::Canvas;
pub use display::{Display, Options, Record};
pub use glue::{Hub, VisionDisplay};
pub use geom::{p, Rect, P};
pub use paint::Painter;
pub use previews::{Preview, PreviewCache};
pub use region::{rgb, ExtraBox, Pen, Region, Rgb, Shape};
pub use types::*;
