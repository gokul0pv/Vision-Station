//! The running heart of Vision Station, without windows: `Controller` is what
//! a window talks to, `Event` what it hears, `View` what it shows.
pub mod controller;
pub mod event;
mod pump;
pub mod recipe;
pub mod settings;
mod station;
pub mod source;
pub mod view;
pub mod words;

pub use controller::{Controller, Setup};
pub use event::{Added, Answer, Ask, AskKind, Asked, Event, FirstPicture, JobNow, Q, RunResult, Said};
pub use settings::Settings;
pub use source::ImageSource;
pub use view::View;
pub use words::Tone;
