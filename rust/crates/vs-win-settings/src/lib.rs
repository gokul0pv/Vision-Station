//! The settings windows: Settings with all its pages, Barcode check,
//! Communication (settings_dialog.py, the form of barcode_panel.py,
//! CommunicationDialog of main_window.py). `SettingsWindows` answers the
//! calls of `vs_shell::Windows` that are this crate's.
mod dialogs;
pub mod form;
pub mod pages;
pub mod state;
mod view;
mod window;
mod work;

/// Slint's own.
pub mod ui {
    slint::include_modules!();
}
pub use window::Outside;
pub use work::waiting;

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;

/// One for the program. Window thread only; `vs_shell::install` comes before
/// the first call.
pub struct SettingsWindows {
    outside: Outside,
    settings: RefCell<Option<Rc<window::Settings>>>,
    barcode: RefCell<Option<ui::BarcodeWindow>>,
    newest: dialogs::Newest,
    comms: RefCell<Option<ui::CommunicationWindow>>,
}
impl Default for SettingsWindows {
    fn default() -> Self {
        Self::new()
    }
}
impl SettingsWindows {
    pub fn new() -> SettingsWindows {
        Self::with(Outside::default())
    }
    /// Tests give their own devices and file windows.
    pub fn with(outside: Outside) -> SettingsWindows {
        SettingsWindows { outside, settings: Default::default(), barcode: Default::default(), newest: Default::default(), comms: Default::default() }
    }
    /// `page`: "general", "camera", "light", "results", "barcode", "xml",
    /// "line" or "security". Open already: it comes to the front on that page.
    pub fn show_settings(&self, page: &str) {
        if locked() {
            return;
        }
        let mut kept = self.settings.borrow_mut();
        match &*kept {
            Some(s) => s.show(page),
            None => *kept = window::Settings::open(self.outside.clone(), page),
        }
    }
    /// The Run view's "Barcode check".
    pub fn show_barcode_settings(&self) {
        if locked() {
            return;
        }
        dialogs::barcode(&self.barcode, &self.newest, &self.outside);
    }
    pub fn show_communication(&self) {
        if locked() {
            return;
        }
        dialogs::communication(&self.comms);
    }
    /// Live Camera turned the picture of camera `index`: an open Camera page
    /// follows, or Done would bring the old angle back.
    pub fn camera_angle(&self, index: usize, angle: f64) {
        if let Some(s) = &*self.settings.borrow() {
            s.camera_angle(index, angle);
        }
    }
    /// The program ends: the camera is let go, on a thread of its own.
    pub fn end(&self) {
        if let Some(s) = &*self.settings.borrow() {
            s.close();
        }
    }
    /// For tests.
    pub fn settings_window(&self) -> Option<ui::SettingsWindow> {
        self.settings.borrow().as_ref().map(|s| s.window())
    }
    pub fn barcode_window(&self) -> Option<ui::BarcodeWindow> {
        use slint::ComponentHandle;
        self.barcode.borrow().as_ref().map(|w| w.clone_strong())
    }
    pub fn communication_window(&self) -> Option<ui::CommunicationWindow> {
        use slint::ComponentHandle;
        self.comms.borrow().as_ref().map(|w| w.clone_strong())
    }
}

/// Operator Mode: said in the status bar, and no settings.
fn locked() -> bool {
    vs_shell::windows().controller().locked_out()
}
/// Closes `ui` as Cancel does when Operator Mode is switched on.
fn close_when_locked(c: &vs_station::Controller, cancel: impl Fn() + Clone + Send + 'static) {
    let was = std::sync::Mutex::new((c.view().operator_mode, cancel));
    c.listen(move |e| {
        if let vs_station::Event::Changed(v) = e {
            let mut was = was.lock().unwrap_or_else(|e| e.into_inner());
            if std::mem::replace(&mut was.0, v.operator_mode) != v.operator_mode && v.operator_mode {
                let cancel = was.1.clone();
                vs_ui::window::on_window_thread(move || cancel());
            }
        }
    });
}
/// `f` with the main window, or None when there is none.
fn over_main(mut f: impl FnMut(Option<&slint::Window>)) {
    let mut done = false;
    vs_shell::windows().with_main(&mut |main| {
        done = true;
        f(Some(main));
    });
    if !done {
        f(None);
    }
}

/// The folder in Explorer (Finder...).
fn open_folder(d: &Path) {
    let program = if cfg!(windows) { "explorer" } else if cfg!(target_os = "macos") { "open" } else { "xdg-open" };
    let _ = std::process::Command::new(program).arg(d).spawn();
}
