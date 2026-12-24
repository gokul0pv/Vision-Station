//! What the windows know of each other. They live in crates of their own and
//! never depend on one another: each calls `vs_shell::windows()`, and the
//! program (`vs-app`) decides who answers. Window thread only.
use std::cell::RefCell;
use std::rc::Rc;
use vs_station::{Answer, Ask, AskKind, Asked, Controller, FirstPicture, Said};

mod recorder;
pub use recorder::Recorder;
pub use slint::Window;

/// Every window opens once: asked for again, it comes to the front.
pub trait Windows {
    fn controller(&self) -> Controller;
    /// the main window, to own a dialog; nothing happens when it is closed
    fn with_main(&self, f: &mut dyn FnMut(&Window));
    /// a line in the main window's status bar, for this long
    fn status(&self, text: &str, ms: u64);

    // vs-win-main
    fn show_history(&self);
    /// the list of jobs by `at` (window pixels of `owner`); `pick` gets the job
    fn jobs_popup(&self, owner: &Window, at: (f32, f32), current: Option<&str>, pick: Box<dyn Fn(&str)>);
    fn live_test(&self, pid: &str);
    /// the report of what this PC has and what is missing
    fn check_installation(&self);
    /// Advanced mode on or off: saves it, shows or hides the menu bar and sidebar
    fn advanced_mode(&self, on: bool);

    // vs-win-editor
    fn open_job(&self, pid: &str);
    /// the job editor with its Picture settings panel open
    fn picture_settings(&self, pid: &str);
    fn open_tool(&self, pid: &str, tid: &str);
    fn show_posted_items(&self);
    /// job and tool editors; each asks first when it has something unsaved
    fn close_editors(&self);
    /// The same before the program ends: `done` once every editor has its
    /// answer, false when the person keeps one open.
    fn ask_close_editors(&self, done: Box<dyn FnOnce(bool)>) {
        self.close_editors();
        done(true);
    }
    /// the first picture of a good part, from a file or the camera (the
    /// choice, the search for the best light, the candidates); None: cancelled
    fn first_picture(&self, owner: &Window, title: &str, done: Box<dyn FnOnce(Option<FirstPicture>)>);

    // vs-win-settings
    /// "general", "camera"...: Python's names of the pages
    fn show_settings(&self, page: &str);
    fn show_communication(&self);
    /// the live camera was turned: the open settings take the angle over
    fn camera_angle(&self, index: usize, angle: f64);
    /// the "Barcode check" dialog of the run page
    fn show_barcode_settings(&self);

    // vs-win-tools
    fn show_live_camera(&self, index: Option<usize>);
    fn find_picture(&self);
    /// "" teaches every job, one after the other
    fn train(&self, pid: &str);
}

thread_local! {
    static WINDOWS: RefCell<Option<Rc<dyn Windows>>> = const { RefCell::new(None) };
}

/// The program calls it once, before the first window; a test with a `Recorder`.
pub fn install(w: Rc<dyn Windows>) {
    WINDOWS.with(|x| *x.borrow_mut() = Some(w));
}
/// At the end of the program: the windows let go of the controller.
pub fn uninstall() {
    let _old = WINDOWS.with(|x| x.borrow_mut().take());
}
pub fn windows() -> Rc<dyn Windows> {
    WINDOWS.with(|x| x.borrow().clone()).expect("vs_shell::install() first, on the window thread")
}

/// Runs a command that may need a person: shows each question it comes back
/// with and calls it again with the answer. `done` gets the result; a
/// cancelled question ends it without calling `done`.
///
/// ```ignore
/// vs_shell::ask_through(Some(ui.window()), move |said| c.open_application(&app, said), |ok| ..);
/// ```
pub fn ask_through<T: 'static>(owner: Option<&Window>, command: impl Fn(&Said) -> Asked<T> + 'static, done: impl FnOnce(T) + 'static) {
    go(owner, Said::nothing(), Box::new(command), Box::new(done));
}

type Command<T> = Box<dyn Fn(&Said) -> Asked<T>>;

fn go<T: 'static>(owner: Option<&Window>, said: Said, command: Command<T>, done: Box<dyn FnOnce(T)>) {
    match command(&said) {
        Ok(v) => done(v),
        // the next question is over the window open then: this one may be gone
        Err(a) => question(owner, &a, move |answer| {
            if let Some(answer) = answer {
                go(None, said.with(a.q, answer), command, done);
            }
        }),
    }
}

/// One question of the station's; None: cancelled.
pub fn question(owner: Option<&Window>, a: &Ask, done: impl FnOnce(Option<Answer>) + 'static) {
    use vs_ui::dialogs::{self, Asks, Kind, Look};
    let buttons = |names: &[(&str, Look)]| names.iter().map(|b| (b.0.to_string(), b.1)).collect();
    let base = dialogs::Ask::new(Kind::Question, &a.title, &a.text, &[]);
    let (ask, answers) = match &a.kind {
        AskKind::YesNo => (dialogs::Ask { buttons: buttons(&[("Yes", Look::Normal), ("No", Look::Normal)]), enter: 1, escape: 1, ..base }, vec![Some(Answer::Yes), None]),      // No ends the command, as Python's `return`: it asked again without end
        AskKind::YesNoCancel => (
            dialogs::Ask { buttons: buttons(&[("Yes", Look::Normal), ("No", Look::Normal), ("Cancel", Look::Normal)]), enter: 2, escape: 2, ..base },
            vec![Some(Answer::Yes), Some(Answer::No), None],
        ),
        AskKind::SaveDiscard => (
            dialogs::Ask { buttons: buttons(&[("Save", Look::Normal), ("Discard", Look::Danger), ("Cancel", Look::Normal)]), enter: 0, escape: 2, ..base },
            vec![Some(Answer::Save), Some(Answer::Discard), None],
        ),
        AskKind::Text { value, secret } => {
            let ask = dialogs::Ask {
                kind: Kind::Plain,
                asks: Asks::Words { start: value.clone(), placeholder: String::new(), secret: *secret },
                buttons: buttons(&[("OK", Look::Normal), ("Cancel", Look::Normal)]),
                escape: 1,
                ..base
            };
            return dialogs::ask(owner, ask, move |r| done((r.button == 0).then_some(Answer::Text(r.words))));
        }
    };
    dialogs::ask(owner, ask, move |r| done(answers.into_iter().nth(r.button).flatten()));
}
