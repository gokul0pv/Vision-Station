//! The main window: running jobs, their results, boards, the results queue;
//! and the windows it opens itself: history, Open project, the jobs popup,
//! the live test and the installation report. `MainWindow` answers the calls
//! of `vs_shell::Windows` that are this crate's.
pub mod actions;
mod board;
pub mod inspect;
mod main_window;
mod more_windows;
pub mod stage;
pub mod tokens;
mod work;

/// Slint's own.
#[allow(clippy::all, non_snake_case)]
pub mod ui {
    slint::include_modules!();
}
pub use main_window::{Chosen, MainWindow, Outside};
pub use more_windows::{history_rows, projects, shortcut_rows, Choice};
pub use work::waiting;
