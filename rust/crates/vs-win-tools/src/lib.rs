//! Find parts, find picture, training, live camera, picture settings.
//! The two panels of the job editor: `panel`. The windows: `LiveCamera`,
//! `FindPicture` and `Train`, one of each in the program.
pub mod find;
mod glue;
pub mod live;
pub mod panel;
pub mod parts;
pub mod picture;
pub mod qt;
mod task;
pub mod train;
mod windows;

pub use panel::{Host, SidePanel};
pub use parts::{FindParts, Kind};
pub use picture::{may_set_picture, PictureSettings};
pub use windows::{FindPicture, LiveCamera, Train};

// for the macros
#[doc(hidden)]
pub use {slint, vs_ui};

#[allow(clippy::all)]
mod ui {
    slint::include_modules!();
}
#[cfg(not(feature = "testing"))]
use ui::*;
#[cfg(feature = "testing")]
pub use ui::*;
