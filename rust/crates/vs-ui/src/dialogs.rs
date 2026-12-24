//! Questions to the user, in windows over the one that asks. Nothing blocks:
//! each takes a function that gets the answer. Written one after another:
//!
//! ```ignore
//! slint::spawn_local(async move {
//!     let name = dialogs::wait(|done| dialogs::text(None, "New job", "Name:", "", done)).await;
//! });
//! ```
//!
//! `owner`: the window that waits, `Some(ui.window())`; None: the dialog open
//! now, or none.
use crate::ui::{ButtonKind, DialogAsks, DialogButton, DialogWindow, ProgressWindow, Theme};
use crate::{design, follow_theme, picker, window};
use slint::{ComponentHandle, ModelRc, SharedString, VecModel, Weak, Window};
use std::cell::{Cell, RefCell};
use std::future::Future;
use std::rc::Rc;
use std::task::{Poll, Waker};

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind {
    Plain,
    Info,
    Question,
    Warning,
    Error,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Look {
    Normal,
    /// deletes or throws away
    Danger,
}

/// What a window can ask besides its buttons.
#[derive(Clone, Debug)]
pub enum Asks {
    Nothing,
    Words { start: String, placeholder: String, secret: bool },
    Number { start: f64, min: f64, max: f64, step: f64, decimals: i32, unit: String },
    Choice { choices: Vec<String>, start: usize },
}

/// The whole question, for what the short functions below do not cover.
pub struct Ask {
    pub title: String,
    pub text: String,
    pub kind: Kind,
    pub asks: Asks,
    pub buttons: Vec<(String, Look)>,
    /// button for Enter (drawn solid), and for Escape or the window's x
    pub enter: usize,
    pub escape: usize,
    /// a check box under it: its text and whether it is ticked
    pub check: Option<(String, bool)>,
    /// refuses an answer: Some(why) is shown and the window stays
    #[allow(clippy::type_complexity)]
    pub refuse: Option<Box<dyn Fn(&Reply) -> Option<String>>>,
}

#[derive(Clone, Debug, PartialEq, Default)]
pub struct Reply {
    pub button: usize,
    pub words: String,
    pub number: f64,
    pub choice: usize,
    pub checked: bool,
}

impl Ask {
    pub fn new(kind: Kind, title: &str, text: &str, buttons: &[&str]) -> Ask {
        Ask {
            title: title.into(),
            text: text.into(),
            kind,
            asks: Asks::Nothing,
            buttons: buttons.iter().map(|b| (b.to_string(), Look::Normal)).collect(),
            enter: 0,
            escape: buttons.len().saturating_sub(1),
            check: None,
            refuse: None,
        }
    }
}

fn model<T: Clone + 'static>(v: Vec<T>) -> ModelRc<T> {
    ModelRc::new(VecModel::from(v))
}

/// Opens the question; `done` gets the reply once, on the window thread.
pub fn ask(owner: Option<&Window>, a: Ask, done: impl FnOnce(Reply) + 'static) {
    let Ok(d) = DialogWindow::new() else { return };
    follow_theme!(d);
    d.set_heading(a.title.into());
    d.set_message(a.text.into());
    let (icon, tone) = match a.kind {
        Kind::Plain => ("", ""),
        Kind::Info => ("info", ""),
        Kind::Question => ("help", ""),
        Kind::Warning => ("warning", "warn"),
        Kind::Error => ("warning", "fail"),
    };
    d.set_icon_name(icon.into());
    d.set_tone(tone.into());
    match a.asks {
        Asks::Nothing => {}
        Asks::Words { start, placeholder, secret } => {
            d.set_words(start.into());
            d.set_placeholder(placeholder.into());
            d.set_secret(secret);
            d.set_asks(DialogAsks::Words);
        }
        Asks::Number { start, min, max, step, decimals, unit } => {
            d.set_minimum(min as f32);
            d.set_maximum(max as f32);
            d.set_step(step as f32);
            d.set_decimals(decimals);
            d.set_unit(unit.into());
            d.set_number(start as f32);
            d.set_asks(DialogAsks::Number);
        }
        Asks::Choice { choices, start } => {
            d.set_choices(model(choices.into_iter().map(SharedString::from).collect()));
            d.set_choice(start as i32);
            d.set_asks(DialogAsks::Choice);
        }
    }
    if let Some((text, on)) = a.check {
        d.set_check_text(text.into());
        d.set_checked(on);
    }
    d.set_buttons(model(a.buttons.into_iter().map(|(t, l)| DialogButton { text: t.into(), kind: if l == Look::Danger { ButtonKind::Danger } else { ButtonKind::Secondary } }).collect()));
    d.set_enter(a.enter as i32);
    d.set_escape(a.escape as i32);
    let weak = d.as_weak();
    let done = Cell::new(Some(done));
    let (refuse, escape) = (a.refuse, a.escape);
    d.on_answered(move |button| {
        let Some(d) = weak.upgrade() else { return };
        let number = crate::exact(d.get_number());
        let r = Reply { button: button as usize, words: d.get_words().into(), number, choice: d.get_choice().max(0) as usize, checked: d.get_checked() };
        if let Some(why) = refuse.as_ref().filter(|_| r.button != escape).and_then(|f| f(&r)) {
            d.set_problem(why.into());
            return;
        }
        if let Some(done) = done.take() {
            window::close_modal(&d);
            done(r);
        }
    });
    #[cfg(feature = "testing")]
    OPEN.with_borrow_mut(|o| o.push(d.as_weak()));
    let weak = d.as_weak();
    window::open_modal(owner, &d, move || {
        if let Some(d) = weak.upgrade() {
            d.invoke_answered(d.get_escape());
        }
        false
    });
}

#[cfg(feature = "testing")]
thread_local!(static OPEN: RefCell<Vec<Weak<DialogWindow>>> = const { RefCell::new(Vec::new()) });
/// For tests: title, text and buttons of the question open now.
#[cfg(feature = "testing")]
pub fn asked() -> Option<(String, String, Vec<String>)> {
    use slint::Model;
    let d = OPEN.with_borrow_mut(|o| {
        o.retain(|d| d.upgrade().is_some_and(|d| d.window().is_visible()));
        o.last().and_then(Weak::upgrade)
    })?;
    Some((d.get_heading().into(), d.get_message().into(), d.get_buttons().iter().map(|b| b.text.to_string()).collect()))
}
/// For tests: presses its button of this name.
#[cfg(feature = "testing")]
pub fn answer(button: &str) {
    let (_, text, buttons) = asked().expect("a question is open");
    let i = buttons.iter().position(|b| b == button).unwrap_or_else(|| panic!("{text}: no {button} in {buttons:?}"));
    let d = OPEN.with_borrow(|o| o.last().and_then(Weak::upgrade)).unwrap();      // refused, it stays open
    d.invoke_answered(i as i32);
}

/// QMessageBox.information, .warning, .critical: one OK.
pub fn message(owner: Option<&Window>, kind: Kind, title: &str, text: &str, done: impl FnOnce() + 'static) {
    ask(owner, Ask::new(kind, title, text, &["OK"]), move |_| done());
}

/// QMessageBox.question with Yes and No; Enter means `enter_yes`.
pub fn question(owner: Option<&Window>, title: &str, text: &str, enter_yes: bool, done: impl FnOnce(bool) + 'static) {
    let a = Ask { enter: !enter_yes as usize, ..Ask::new(Kind::Question, title, text, &["Yes", "No"]) };
    ask(owner, a, move |r| done(r.button == 0));
}

/// Several answers; the last one is Escape's. `done` gets the button's number.
pub fn confirm(owner: Option<&Window>, kind: Kind, title: &str, text: &str, buttons: &[(&str, Look)], done: impl FnOnce(usize) + 'static) {
    let a = Ask { buttons: buttons.iter().map(|b| (b.0.to_string(), b.1)).collect(), escape: buttons.len().saturating_sub(1), ..Ask::new(kind, title, text, &[]) };
    ask(owner, a, move |r| done(r.button));
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Unsaved {
    Save,
    Discard,
    Cancel,
}

/// widgets.confirm_unsaved: Enter keeps the work, it never throws it away.
pub fn confirm_unsaved(owner: Option<&Window>, what: &str, done: impl FnOnce(Unsaved) + 'static) {
    let text = format!("Save the changes to {what} first?");
    confirm(owner, Kind::Question, "Unsaved changes", &text, &[("Save", Look::Normal), ("Discard", Look::Danger), ("Cancel", Look::Normal)], move |b| {
        done([Unsaved::Save, Unsaved::Discard, Unsaved::Cancel][b]);
    });
}

fn ok_cancel<T: 'static>(owner: Option<&Window>, title: &str, label: &str, asks: Asks, pick: impl Fn(Reply) -> T + 'static, done: impl FnOnce(Option<T>) + 'static) {
    let a = Ask { asks, ..Ask::new(Kind::Plain, title, label, &["OK", "Cancel"]) };
    ask(owner, a, move |r| done((r.button == 0).then(|| pick(r))));
}

/// QInputDialog.getText; None: cancelled.
pub fn text(owner: Option<&Window>, title: &str, label: &str, start: &str, done: impl FnOnce(Option<String>) + 'static) {
    ok_cancel(owner, title, label, Asks::Words { start: start.into(), placeholder: String::new(), secret: false }, |r| r.words, done);
}
pub fn password(owner: Option<&Window>, title: &str, label: &str, done: impl FnOnce(Option<String>) + 'static) {
    ok_cancel(owner, title, label, Asks::Words { start: String::new(), placeholder: String::new(), secret: true }, |r| r.words, done);
}
/// QInputDialog.getInt (decimals 0) and getDouble.
#[allow(clippy::too_many_arguments)]
pub fn number(owner: Option<&Window>, title: &str, label: &str, start: f64, min: f64, max: f64, decimals: i32, done: impl FnOnce(Option<f64>) + 'static) {
    ok_cancel(owner, title, label, Asks::Number { start, min, max, step: 1.0, decimals, unit: String::new() }, |r| r.number, done);
}
/// QInputDialog.getItem: the number of the chosen one.
pub fn choice(owner: Option<&Window>, title: &str, label: &str, choices: &[String], start: usize, done: impl FnOnce(Option<usize>) + 'static) {
    ok_cancel(owner, title, label, Asks::Choice { choices: choices.to_vec(), start }, |r| r.choice, done);
}

/// Any solid colour, '#RRGGBB'. `taken`: a colour the other result uses, and
/// by whom; choosing it is refused as in ui/accent_picker.py.
pub fn colour(owner: Option<&Window>, title: &str, start: &str, taken: Option<(String, String)>, done: impl FnOnce(Option<String>) + 'static) {
    let Ok(d) = DialogWindow::new() else { return };
    follow_theme!(d);
    d.set_heading(title.into());
    d.set_asks(DialogAsks::Colour);
    d.set_buttons(model(["OK", "Cancel"].map(|t| DialogButton { text: t.into(), kind: ButtonKind::Secondary }).to_vec()));
    d.set_escape(1);
    let put = |d: &DialogWindow, hex: &str| {
        let c = design::from_hex(hex).to_hsva();
        d.set_hue(c.hue);
        d.set_saturation(c.saturation);
        d.set_brightness(c.value);
        d.set_hex(hex.into());
    };
    put(&d, &design::solid_hex(start).unwrap_or_else(|| picker::WINDOWS_COLOURS[16].into()));
    let weak = d.as_weak();
    d.on_mixed(move || {
        let d = weak.unwrap();
        d.set_hex(design::to_hex(slint::Color::from_hsva(d.get_hue(), d.get_saturation(), d.get_brightness(), 1.0)).into());
        d.set_problem("".into());
    });
    let weak = d.as_weak();
    d.on_typed_hex(move |h| {
        let d = weak.unwrap();
        match design::solid_hex(&h) {
            Some(h) => put(&d, &h),
            None => d.set_hex(d.get_hex()),
        }
    });
    let (weak, done) = (d.as_weak(), Cell::new(Some(done)));
    d.on_answered(move |b| {
        let d = weak.unwrap();
        let hex = d.get_hex().to_string();
        if let Some((_, by)) = taken.as_ref().filter(|t| b == 0 && design::solid_hex(&t.0).as_ref() == Some(&hex)) {
            let by = if by.is_empty() { "the other result" } else { by };
            d.set_problem(format!("{hex} is already used for {by}. Choose another colour.").into());
            return;
        }
        if let Some(done) = done.take() {
            window::close_modal(&d);
            done((b == 0).then_some(hex));
        }
    });
    let weak = d.as_weak();
    window::open_modal(owner, &d, move || {
        weak.unwrap().invoke_answered(1);
        false
    });
}

/// QProgressDialog. Can be sent to the thread that does the work.
#[derive(Clone)]
pub struct Progress(Weak<ProgressWindow>);

/// `on_cancel`: None for work that cannot be stopped. The window stays until
/// `close()`.
pub fn progress(owner: Option<&Window>, title: &str, text: &str, on_cancel: Option<Box<dyn Fn()>>) -> Option<Progress> {
    let d = ProgressWindow::new().ok()?;
    follow_theme!(d);
    d.set_heading(title.into());
    d.set_message(text.into());
    if on_cancel.is_none() {
        d.set_cancel_text("".into());
    }
    let weak = d.as_weak();
    d.on_cancelled(move || {
        weak.unwrap().set_stopping(true);
        if let Some(f) = &on_cancel {
            f();
        }
    });
    let weak = d.as_weak();
    window::open_modal(owner, &d, move || {
        let d = weak.unwrap();
        if !d.get_cancel_text().is_empty() && !d.get_stopping() {
            d.invoke_cancelled();
        }
        false
    });
    Some(Progress(d.as_weak()))
}

impl Progress {
    /// What its button says instead of Cancel: "Stop", "Skip".
    pub fn button(self, words: &str) -> Progress {
        if let Some(d) = self.0.upgrade() {
            d.set_cancel_text(words.into());
        }
        self
    }
    /// 0..1, or below 0 for no known end; None leaves what is there.
    pub fn set(&self, value: Option<f32>, text: Option<&str>) {
        let text = text.map(SharedString::from);
        let _ = self.0.upgrade_in_event_loop(move |d| {
            if let Some(v) = value {
                d.set_value(v);
            }
            if let Some(t) = text {
                d.set_message(t);
            }
        });
    }
    pub fn close(&self) {
        let _ = self.0.upgrade_in_event_loop(|d| window::close_modal(&d));
    }
}

/// A question as something to `.await` (in `slint::spawn_local`).
pub fn wait<T: 'static>(open: impl FnOnce(Box<dyn FnOnce(T)>)) -> impl Future<Output = T> {
    let state: Rc<RefCell<(Option<T>, Option<Waker>)>> = Rc::new(RefCell::new((None, None)));
    let s = state.clone();
    open(Box::new(move |v| {
        let mut s = s.borrow_mut();
        s.0 = Some(v);
        if let Some(w) = s.1.take() {
            w.wake();
        }
    }));
    std::future::poll_fn(move |cx| {
        let mut s = state.borrow_mut();
        match s.0.take() {
            Some(v) => Poll::Ready(v),
            None => {
                s.1 = Some(cx.waker().clone());
                Poll::Pending
            }
        }
    })
}
