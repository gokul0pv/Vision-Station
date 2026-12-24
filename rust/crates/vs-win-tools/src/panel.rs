//! The panels docked in the job editor's right column, and what they need of
//! the editor.
//!
//! Slint, in the editor's main file:
//! ```slint
//! import { FindPartsPanel, FindPartsData, FindPartsRow, PictureSettingsPanel, PictureData } from "@tools/panels.slint";
//! export { FindPartsData, FindPartsRow, PictureData }      // globals: the macros fill them
//! ... if side == "parts": FindPartsPanel { }     // each fills the place it is given
//! ... if side == "picture": PictureSettingsPanel { }
//! ```
//! Rust, when the user opens one (`host`: the editor's `Rc<dyn Host>`):
//! ```ignore
//! let p: Rc<FindParts> = vs_win_tools::find_parts!(ui, host, Kind::Parts);
//! vs_win_tools::may_set_picture(&host, move |yes| if yes { let p: Rc<PictureSettings> = vs_win_tools::picture_settings!(ui, host); .. });
//! ```
//! Both are a `SidePanel`; the editor keeps the one that is open, shows its
//! markup while it is, and tells it what happens. Open already: `p.set_kind(kind)`.
use std::rc::Rc;
use vs_canvas::types::{Event, Roi};
use vs_cv::Mat;
use vs_station::Controller;

/// What the job editor gives a panel. Window thread only; a panel never calls
/// it with something of its own borrowed.
pub trait Host {
    fn controller(&self) -> Controller;
    fn pid(&self) -> String;
    /// the editor's window, to own a dialog
    fn with_window(&self, f: &mut dyn FnMut(&slint::Window));
    /// the editor's picture: change it, it is drawn afterwards
    /// (`display.edit(|v| f(&mut v.canvas))`)
    fn canvas(&self, f: &mut dyn FnMut(&mut vs_canvas::Canvas));
    /// The next box drawn on the teach picture goes to `then`, not to a new
    /// check: choose the box tool. Replaces one asked for before.
    fn draw_box(&self, then: Box<dyn FnOnce(Roi)>);
    /// Forget it; a drawing tool still chosen goes back to the pointer.
    fn draw_no_box(&self);
    /// The camera's picture as the display's record "Live camera", beside the
    /// teach picture: shown when it first comes, then only renewed. None:
    /// taken off again.
    fn show_live(&self, picture: Option<&Mat>);
    /// Python's `JobEditor.set_reference(image=..)`: the job's new good
    /// reference; false, having said why, when it does not fit.
    fn set_reference(&self, picture: &Mat) -> bool;
    /// The editor's "AI reference image" (`teach_with_best_light`); true when
    /// the job has a new reference, light level and colour.
    fn ai_reference(&self, done: Box<dyn FnOnce(bool)>);
    /// a line in the editor's status bar
    fn status(&self, text: &str, ms: u64);
    /// The panel has let everything go (also after its own Close button):
    /// Layers and Properties come back, the panel is dropped.
    fn closed(&self);
}

/// What the editor tells its open panel.
pub trait SidePanel {
    /// Every event of the editor's canvas; true: it was the panel's own.
    fn on_canvas(&self, e: &Event) -> bool;
    /// `Event::RunFinished` of the station: the run set light and camera for its job.
    fn run_finished(&self) {}
    /// Before something else takes its place, and before the editor closes.
    /// Asks when there is something to save; `done(false)`: the person kept it.
    fn ask_close(self: Rc<Self>, done: Box<dyn FnOnce(bool)>);
    /// Closed without asking. `Host::closed` comes once: before this returns
    /// (Find parts), or a moment later, when the camera is let go.
    fn close(&self);
}
