//! The AI reference picture as a person sees it: how far the search is, the
//! best pictures to choose from (ReferencePickerDialog), the colour compared.
use crate::show;
use crate::ui::{PickWindow, Thumb};
use slint::{ComponentHandle, Timer, TimerMode, Window};
use std::cell::RefCell;
use std::rc::Rc;
use std::time::Duration;
use vs_canvas::display::Record;
use vs_canvas::{Options, VisionDisplay};
use vs_core::py::g;
use vs_engine::light_tuning::Try;
use vs_station::controller::{AiPicture, AiReference, AiStep, Candidate};
use vs_station::Controller;
use vs_ui::dialogs::{self, Progress};

/// "Light 128, 10 ms" with its grey, for under a picture; `long` for the caption.
pub fn caption(t: &Try, best: bool, long: bool) -> String {
    let level = format!("Light {}", t.level);
    let exposure = t.exposure_ms.filter(|m| *m != 0.0).map_or("camera exposure".into(), |m| format!("{} ms", g(m, 6)));
    let grey = format!("{:.0}% grey", 100.0 * t.mean);
    if !long {
        return format!("{}{level}, {exposure}\n{grey}", if best { "Clearest: " } else { "" });
    }
    let mut bits = vec![level, exposure, grey];
    if t.clip != 0.0 {
        bits.push(format!("{:.1}% burnt out", 100.0 * t.clip));
    }
    if t.parts_found != 0 {
        bits.push(format!("{} components found by the AI", t.parts_found));
    }
    format!("{}{}", if best { "Clearest, chosen by the AI. " } else { "" }, bits.join(", "))
}

/// The best pictures side by side; the clearest comes first and is chosen.
/// `done(None)`: none of them.
pub fn pick(owner: Option<&Window>, title: &str, all: Vec<Candidate>, done: impl Fn(Option<usize>) + 'static) -> Option<PickWindow> {
    let ui = PickWindow::new().ok()?;
    vs_ui::follow_theme!(ui, crate::ui::Theme);
    let d: VisionDisplay = vs_canvas::displays!(ui, crate::ui).display(0, Options { records: false, ..Default::default() });
    ui.set_name(title.into());
    ui.set_pictures(show::model(all.iter().enumerate().map(|(i, c)| {
        let (h, w) = (c.image.rows(), c.image.cols());
        let (w, h) = vs_canvas::previews::fit_size(w, h, 336.0, 228.0);
        let small = vs_canvas::previews::reduce(&c.image, w, h);
        Thumb {
            picture: vs_canvas::previews::to_image(small.as_ref().unwrap_or(&c.image)), text: caption(&c.tried, i == 0, false).into(),
            tip: caption(&c.tried, i == 0, true).into(), ..Default::default()
        }
    }).collect()));
    let show_one = { let (ui, all) = (ui.as_weak(), Rc::new(all)); move |i: usize| if let (Some(ui), Some(c)) = (ui.upgrade(), all.get(i)) {
        // the same place stays in view from one to the next
        d.edit(|v| v.set_records(vec![Record::new("Picture", Some(c.image.clone()), vec![])], None));
        ui.set_caption(caption(&c.tried, i == 0, true).into());
    } };
    show_one(0);
    ui.on_chosen(move |i| show_one(i.max(0) as usize));
    let weak = ui.as_weak();
    ui.on_done(move |used| if let Some(ui) = weak.upgrade() {
        let i = ui.get_current().max(0) as usize;
        vs_ui::window::close_modal(&ui);
        done(used.then_some(i));
    });
    let weak = ui.as_weak();
    vs_ui::window::open_modal(owner, &ui, move || {
        if let Some(ui) = weak.upgrade() {
            ui.invoke_done(false);
        }
        false
    });
    Some(ui)
}

enum Step {
    Search(Option<Progress>),
    Pick(Option<PickWindow>),
    Colour(Option<Progress>),
}
impl Step {
    fn end(&self) {
        match self {
            Step::Search(Some(p)) | Step::Colour(Some(p)) => p.close(),
            _ => {}
        }
    }
}
thread_local! {
    /// The search that runs: one camera, one light.
    static RUNNING: RefCell<Option<(Rc<AiReference>, Step, Timer)>> = const { RefCell::new(None) };
}
/// For tests: the window with the pictures to choose from.
pub fn picker() -> Option<PickWindow> {
    RUNNING.with_borrow(|r| match r {
        Some((_, Step::Pick(Some(w)), _)) => Some(w.clone_strong()),
        _ => None,
    })
}

/// A picture of a good part from the camera at the best light. `done(None)`:
/// stopped, or failed, having said why. `pid`: with the job's own camera.
pub fn search(c: &Controller, owner: Option<&Window>, title: &str, pid: Option<&str>, done: impl FnOnce(Option<AiPicture>) + 'static) {
    if RUNNING.with_borrow(Option::is_some) {
        return done(None);
    }
    let Some(ai) = c.ai_reference(title, pid) else { return done(None) };
    let ai = Rc::new(ai);
    let progress = |owner: Option<&Window>, title: &str, text: &str, button: &str, stop: Box<dyn Fn()>| {
        dialogs::progress(owner, title, text, Some(stop)).map(|p| p.button(button))
    };
    let stop = ai.clone();
    let first = progress(owner, title, "Taking the picture...", "Stop", Box::new(move || stop.stop()));
    let timer = Timer::default();
    let (title, done) = (title.to_string(), RefCell::new(Some(done)));
    // which question is open; the state itself says only what is asked for
    timer.start(TimerMode::Repeated, Duration::from_millis(100), move || {
        let Some(ai) = RUNNING.with_borrow(|r| r.as_ref().map(|r| r.0.clone())) else { return };
        let now = ai.state();
        let turn = |to: Step| RUNNING.with_borrow_mut(|r| if let Some(r) = r { r.1 = to });
        let close = || RUNNING.with_borrow(|r| if let Some(r) = r { r.1.end() });
        let is = |f: fn(&Step) -> bool| RUNNING.with_borrow(|r| r.as_ref().is_some_and(|r| f(&r.1)));
        match now.step {
            AiStep::Searching => RUNNING.with_borrow(|r| if let Some((_, Step::Search(Some(p)), _)) = r {
                let part = (now.of > 0).then(|| now.done as f32 / now.of as f32);
                p.set(part, (!now.text.is_empty()).then_some(&*now.text));
            }),
            AiStep::Choose(all) => if !is(|s| matches!(s, Step::Pick(_))) {
                close();
                let to = ai.clone();
                turn(Step::Pick(pick(None, &title, all, move |i| to.choose(i))));
            },
            AiStep::Colour => if !is(|s| matches!(s, Step::Colour(_))) {
                close();
                let to = ai.clone();
                turn(Step::Colour(progress(None, &title, "The AI compares the picture's colour settings...", "Skip", Box::new(move || to.skip_colour()))));
            },
            end @ (AiStep::Done(_) | AiStep::Ended) => {
                close();
                let old = RUNNING.take();
                vs_ui::window::later(0, move || drop(old)); // its timer runs this
                if let Some(done) = done.take() {
                    done(if let AiStep::Done(p) = end { Some(p) } else { None });
                }
            }
        }
    });
    RUNNING.set(Some((ai, Step::Search(first), timer)));
}
