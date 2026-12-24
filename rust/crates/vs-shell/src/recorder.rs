use super::*;

/// Stands in for the other windows in a test: notes what was asked of them.
pub struct Recorder {
    controller: Controller,
    pub calls: RefCell<Vec<String>>,
    /// what `first_picture` answers
    pub picture: RefCell<Option<FirstPicture>>,
    /// the job that `jobs_popup` picks
    pub job: RefCell<Option<String>>,
}

impl Recorder {
    /// ...and installs it.
    pub fn install(controller: Controller) -> Rc<Recorder> {
        let r = Rc::new(Recorder { controller, calls: Default::default(), picture: Default::default(), job: Default::default() });
        install(r.clone());
        r
    }
    /// The calls since the last time, as "open_tool side_a hole_1".
    pub fn take(&self) -> Vec<String> {
        self.calls.take()
    }
    fn note(&self, what: String) {
        self.calls.borrow_mut().push(what);
    }
}

impl Windows for Recorder {
    fn controller(&self) -> Controller {
        self.controller.clone()
    }
    fn with_main(&self, _: &mut dyn FnMut(&Window)) {}
    fn status(&self, text: &str, _: u64) {
        self.note(format!("status {text}"));
    }
    fn show_history(&self) {
        self.note("show_history".into());
    }
    fn jobs_popup(&self, _: &Window, _: (f32, f32), current: Option<&str>, pick: Box<dyn Fn(&str)>) {
        self.note(format!("jobs_popup {}", current.unwrap_or("-")));
        let job = self.job.borrow().clone();
        if let Some(job) = job {
            pick(&job);
        }
    }
    fn live_test(&self, pid: &str) {
        self.note(format!("live_test {pid}"));
    }
    fn check_installation(&self) {
        self.note("check_installation".into());
    }
    fn advanced_mode(&self, on: bool) {
        self.note(format!("advanced_mode {on}"));
    }
    fn open_job(&self, pid: &str) {
        self.note(format!("open_job {pid}"));
    }
    fn picture_settings(&self, pid: &str) {
        self.note(format!("picture_settings {pid}"));
    }
    fn open_tool(&self, pid: &str, tid: &str) {
        self.note(format!("open_tool {pid} {tid}"));
    }
    fn show_posted_items(&self) {
        self.note("show_posted_items".into());
    }
    fn close_editors(&self) {
        self.note("close_editors".into());
    }
    fn first_picture(&self, _: &Window, title: &str, done: Box<dyn FnOnce(Option<FirstPicture>)>) {
        self.note(format!("first_picture {title}"));
        let picture = self.picture.borrow().clone();
        done(picture);
    }
    fn show_settings(&self, page: &str) {
        self.note(format!("show_settings {page}"));
    }
    fn show_communication(&self) {
        self.note("show_communication".into());
    }
    fn camera_angle(&self, index: usize, angle: f64) {
        self.note(format!("camera_angle {index} {angle}"));
    }
    fn show_barcode_settings(&self) {
        self.note("show_barcode_settings".into());
    }
    fn show_live_camera(&self, index: Option<usize>) {
        self.note(format!("show_live_camera {}", index.map_or("-".into(), |i| i.to_string())));
    }
    fn find_picture(&self) {
        self.note("find_picture".into());
    }
    fn train(&self, pid: &str) {
        self.note(format!("train {pid}"));
    }
}
