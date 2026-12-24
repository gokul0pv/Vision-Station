//! The windows of the four crates as one `vs_shell::Windows`.
use slint::Window;
use std::rc::Rc;
use vs_shell::Windows;
use vs_station::{Controller, FirstPicture};
use vs_win_editor::Editors;
use vs_win_main::MainWindow;
use vs_win_settings::SettingsWindows;
use vs_win_tools::{FindPicture, LiveCamera, Train};

/// All windows of the program. Window thread only.
pub struct App {
    pub c: Controller,
    pub main: MainWindow,
    pub editors: Editors,
    pub settings: SettingsWindows,
    pub live: LiveCamera,
    pub find: FindPicture,
    pub train: Train,
}
impl App {
    /// Makes them, none shown yet, and lets them find each other.
    pub fn new(c: Controller) -> Result<Rc<App>, slint::PlatformError> {
        Self::with(MainWindow::new(c.clone())?, SettingsWindows::new(), c)
    }
    /// ...with a main window and settings that use a test's files and ports.
    pub fn with(main: MainWindow, settings: SettingsWindows, c: Controller) -> Result<Rc<App>, slint::PlatformError> {
        let app = Rc::new(App {
            editors: Editors::new(&c), main, settings, live: LiveCamera::default(), find: FindPicture::default(), train: Train::default(), c,
        });
        vs_shell::install(app.clone());
        Ok(app)
    }
    /// Once the station has ended: what is still open lets go of it.
    pub fn end(&self) {
        self.train.close();
        self.live.close();
        self.settings.end();
        self.find.close();
        self.editors.close(None);
        vs_shell::uninstall();
    }
}

impl Windows for App {
    fn controller(&self) -> Controller {
        self.c.clone()
    }
    fn with_main(&self, f: &mut dyn FnMut(&Window)) {
        self.main.with(f);
    }
    fn status(&self, text: &str, ms: u64) {
        self.main.status(text, ms);
    }

    fn show_history(&self) {
        self.main.show_history();
    }
    fn jobs_popup(&self, owner: &Window, at: (f32, f32), current: Option<&str>, pick: Box<dyn Fn(&str)>) {
        self.main.jobs_popup(owner, at, current, pick);
    }
    fn live_test(&self, pid: &str) {
        self.main.live_test(pid);
    }
    fn check_installation(&self) {
        self.main.check_installation();
    }
    fn advanced_mode(&self, on: bool) {
        self.main.advanced_mode(on);
    }

    fn open_job(&self, pid: &str) {
        self.editors.open_job(pid);
    }
    fn picture_settings(&self, pid: &str) {
        self.editors.picture_settings(pid);
    }
    fn open_tool(&self, pid: &str, tid: &str) {
        self.editors.open_tool(pid, tid);
    }
    fn show_posted_items(&self) {
        self.editors.show_posted_items();
    }
    fn close_editors(&self) {
        self.editors.close(None);
    }
    fn ask_close_editors(&self, done: Box<dyn FnOnce(bool)>) {
        self.editors.ask_close(done);
    }
    fn first_picture(&self, owner: &Window, title: &str, done: Box<dyn FnOnce(Option<FirstPicture>)>) {
        self.editors.first_picture(owner, title, done);
    }

    fn show_settings(&self, page: &str) {
        self.settings.show_settings(page);
    }
    fn show_communication(&self) {
        self.settings.show_communication();
    }
    fn camera_angle(&self, index: usize, angle: f64) {
        self.settings.camera_angle(index, angle);
    }
    fn show_barcode_settings(&self) {
        self.settings.show_barcode_settings();
    }

    fn show_live_camera(&self, index: Option<usize>) {
        self.live.show(index);
    }
    fn find_picture(&self) {
        self.find.show();
    }
    fn train(&self, pid: &str) {
        self.train.start(Some(pid).filter(|p| !p.is_empty()));
    }
}
