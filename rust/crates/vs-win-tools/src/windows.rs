//! The windows as the program opens them: one of each, brought to the front
//! when asked for again. Window thread only.
use crate::find::{self, Finder, COLUMNS, WHICH};
use crate::live::{Live, Stage, OVERLAYS};
use crate::train::{self, Training};
use crate::{FindWindow, LiveWindow, ResultLine, TrainWindow};
use crate::{Cell, Column, TableRow, Theme};
use slint::{CloseRequestResponse, ComponentHandle, ModelRc, SharedString, Timer, TimerMode, VecModel, Window};
use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;
use vs_canvas::display::Options;
use vs_canvas::text::{width, Weight};
use vs_cv::Mat;
use vs_station::controller::Teaching;
use vs_ui::dialogs;
use vs_ui::{exact, files, window};

// its types are looked for in one place
mod types {
    pub(crate) use crate::{DisplayBars, DisplayPlaces, DisplayRead, DisplaySizes, Displays, MenuRow};
}

fn image(m: Option<&Mat>) -> slint::Image {
    m.map_or_else(Default::default, |m| {
        let bytes: Vec<u8> = m.to_vec();
        if m.channels() == 1 {
            vs_ui::picture::from_grey(m.cols(), m.rows(), m.cols(), &bytes)
        } else {
            vs_ui::picture::from_bgr(m.cols(), m.rows(), 3 * m.cols(), &bytes)
        }
    })
}
fn words(w: impl IntoIterator<Item = impl Into<SharedString>>) -> ModelRc<SharedString> {
    ModelRc::new(VecModel::from(w.into_iter().map(Into::into).collect::<Vec<_>>()))
}
type Kept<T> = Rc<RefCell<Option<T>>>;
/// The window is closed: what it showed is let go once its own click is over.
fn on_close<T: 'static>(w: &Window, kept: &Kept<T>) {
    let kept = Rc::downgrade(kept);
    w.on_close_requested(move || {
        if let Some(k) = kept.upgrade() {
            let old = k.borrow_mut().take();
            window::later(0, move || drop(old));
        }
        CloseRequestResponse::HideWindow
    });
}

// ---------------------------------------------------------------- Live Camera
struct LiveOpen {
    ui: LiveWindow,
    live: Rc<Live>,
}
/// Live Camera: `Windows::show_live_camera`.
#[derive(Default)]
pub struct LiveCamera(Kept<LiveOpen>);
impl LiveCamera {
    /// Opens it, or brings it forward; with `index` at that camera.
    pub fn show(&self, index: Option<usize>) {
        if let Some(o) = &*self.0.borrow() {
            if let Some(i) = index {
                o.live.set_index(i);
            }
            return window::to_front(o.ui.window());
        }
        let Ok(ui) = LiveWindow::new() else { return };
        vs_ui::follow_theme!(ui);
        let hub = vs_canvas::displays!(ui, types);
        let display = hub.display(0, Options { records: false, ..Default::default() });
        let stage: Stage = Box::new(move |f| display.edit(|v| f(&mut v.canvas)));
        ui.set_overlays(words(OVERLAYS));
        let live = Live::new(vs_shell::windows().controller(), stage, index.unwrap_or(0));
        wire_live(&ui, &live);
        on_close(ui.window(), &self.0);
        window::show(&ui, &serde_json::Value::Null);
        window::to_front(ui.window());
        *self.0.borrow_mut() = Some(LiveOpen { ui, live });
    }
    /// Its window and what is behind it, while it is open.
    pub fn with(&self, f: impl FnOnce(&LiveWindow, &Rc<Live>)) {
        if let Some(o) = &*self.0.borrow() {
            f(&o.ui, &o.live);
        }
    }
    /// Closed with the program.
    pub fn close(&self) {
        if let Some(o) = self.0.borrow_mut().take() {
            let _ = o.ui.hide();
        }
    }
}
fn wire_live(ui: &LiveWindow, live: &Rc<Live>) {
    let me = Rc::downgrade(live);
    crate::on!(ui me on_camera_chosen, |l, v| l.set_index(v.round() as usize));
    crate::on!(ui me on_exposure_typed, |l, v| l.type_exposure(exact(v)));
    crate::on!(ui me on_exposure_slid, |l, v| l.slide_exposure(v.round() as i64));
    crate::on!(ui me on_gain_typed, |l, v| l.type_gain(exact(v)));
    crate::on!(ui me on_gain_slid, |l, v| l.slide_gain(v.round() as i64));
    crate::on!(ui me on_typed, |l| l.typed());
    crate::on!(ui me on_auto_toggled, |l, v| l.set_auto(v));
    crate::on!(ui me on_overlay_chosen, |l, i| l.set_overlay(i.max(0) as usize));
    crate::on!(ui me on_level_edited, |l, v| l.set_level(v.round() as i64));
    crate::on!(ui me on_light_toggled, |l, v| l.switch_light(v));
    crate::on!(ui me on_fit, |l| l.fit());
    crate::on!(ui me on_pause, |l| { let on = !l.view().paused; l.set_paused(on); });
    ui.on_settings(|| vs_shell::windows().show_settings("camera"));
    let weak = ui.as_weak();
    ui.on_save(move || {
        let (Some(ui), Some(l)) = (weak.upgrade(), me.upgrade()) else { return };
        let Some(name) = l.file_name() else { return };
        // the live view goes on: the picture shown when the name is given is saved, as in Python,
        // also when Live Camera was closed meanwhile
        files::ask_save(Some(ui.window()), "Save camera image", std::path::Path::new(&name), "PNG (*.png);;JPEG (*.jpg)", move |p| if let Some(p) = p {
            l.save(&p);
        });
    });
    let weak = ui.as_weak();
    let before = RefCell::new(None::<crate::live::View>);
    live.on_view(move |v| {
        let Some(ui) = weak.upgrade() else { return };
        let old = before.replace(Some(v.clone()));
        let old = old.as_ref();
        crate::put! { ui old v;
            set_camera index v.index as f32;
            set_name name (&v.name).into();
            set_rate rate (&v.rate).into();
            set_status status (&v.status).into();
            set_exposure_min exposure_min v.exposure_min as f32;
            set_exposure_max exposure_max v.exposure_max as f32;
            set_exposure exposure v.exposure as f32;
            set_exposure_slider exposure_slider v.exposure_slider as f32;
            set_exposure_tip exposure_tip v.exposure_tip.into();
            set_can_expose can_expose v.can_expose;
            set_gain_min gain_min v.gain_min as f32;
            set_gain_max gain_max v.gain_max as f32;
            set_gain_decimals gain_decimals v.gain_decimals as i32;
            set_gain gain v.gain as f32;
            set_gain_slider gain_slider v.gain_slider as f32;
            set_gain_label gain_label (&v.gain_label).into();
            set_can_set can_set v.can_set;
            set_auto auto v.auto;
            set_overlay overlay v.overlay as i32;
            set_paused paused v.paused;
            set_light light v.light;
            set_lit lit v.lit;
            set_light_state light_state (&v.light_state).into();
            set_light_note light_note (&v.light_note).into();
            set_level level v.level as f32;
        }
    });
}

// --------------------------------------------------------------- Find picture
struct FindOpen {
    ui: FindWindow,
    finder: Rc<Finder>,
}
/// Find picture: `Windows::find_picture`.
#[derive(Default)]
pub struct FindPicture(Kept<FindOpen>);
impl FindPicture {
    /// Opens it, or brings it forward, the search box ready.
    pub fn show(&self) {
        if let Some(o) = &*self.0.borrow() {
            o.finder.refresh();
            window::to_front(o.ui.window());
            return o.ui.invoke_ask();
        }
        let Ok(ui) = FindWindow::new() else { return };
        vs_ui::follow_theme!(ui);
        ui.set_which(words(WHICH.map(|w| w.0)));
        let c = vs_shell::windows().controller();
        let index = c.pictures();
        let finder = Finder::new(index, move || c.picture_folders(), find::open);
        wire_find(&ui, &finder);
        on_close(ui.window(), &self.0);
        let kept = Rc::downgrade(&self.0);
        ui.on_leave(move || if let Some(k) = kept.upgrade() {
            let Some(o) = k.borrow_mut().take() else { return };
            let _ = o.ui.hide();
            window::later(0, move || drop(o));
        });
        window::show(&ui, &serde_json::Value::Null);
        window::to_front(ui.window());
        ui.invoke_ask();
        *self.0.borrow_mut() = Some(FindOpen { ui, finder });
    }
    pub fn with(&self, f: impl FnOnce(&FindWindow, &Rc<Finder>)) {
        if let Some(o) = &*self.0.borrow() {
            f(&o.ui, &o.finder);
        }
    }
    pub fn close(&self) {
        if let Some(o) = self.0.borrow_mut().take() {
            let _ = o.ui.hide();
        }
    }
}
/// The columns as wide as what is in them; the job takes the rest.
fn columns(rows: &[[String; 5]]) -> Vec<Column> {
    COLUMNS.iter().enumerate().map(|(i, title)| {
        let head = width(title, Weight::SemiBold, 12.0);
        let most = rows.iter().map(|r| width(&r[i], Weight::Regular, 13.0)).fold(head, f64::max);
        Column { title: (*title).into(), width: if i == 3 { 0.0 } else { most.ceil() as f32 + 26.0 }, right: false, unsortable: true }
    }).collect()
}
fn wire_find(ui: &FindWindow, finder: &Rc<Finder>) {
    let me = Rc::downgrade(finder);
    crate::on!(ui me on_searched, |f, t| f.set_query(&t));
    crate::on!(ui me on_which_chosen, |f, i| f.set_which(i.max(0) as usize));
    crate::on!(ui me on_originals, |f, on| f.set_originals(on));
    crate::on!(ui me on_entered, |f| f.enter());
    crate::on!(ui me on_chosen, |f, i| f.select(i.max(0) as usize));
    crate::on!(ui me on_open_picture, |f| f.open_picture());
    crate::on!(ui me on_show_folder, |f| f.show_in_folder());
    let weak = ui.as_weak();
    let before = RefCell::new(None::<find::View>);
    finder.on_view(move |v| {
        let Some(ui) = weak.upgrade() else { return };
        let old = before.replace(Some(v.clone()));
        let old = old.as_ref();
        if !old.is_some_and(|o| o.rows.len() == v.rows.len() && o.rows.iter().zip(&v.rows).all(|(a, b)| Arc::ptr_eq(a, b))) {
            let all: Vec<_> = v.rows.iter().map(|p| find::cells(p)).collect();
            let rows: Vec<TableRow> = v.rows.iter().zip(&all).map(|(p, (cells, tone))| {
                let cell = |(i, t): (usize, &String)| Cell { text: t.into(), tone: if i == 4 { *tone } else { "" }.into(), ..Default::default() };
                TableRow { id: (&p.path).into(), cells: ModelRc::new(VecModel::from(cells.iter().enumerate().map(cell).collect::<Vec<_>>())), selected: false, tip: (&p.path).into() }
            }).collect();
            let texts: Vec<_> = all.into_iter().map(|c| c.0).collect();
            ui.set_columns(ModelRc::new(VecModel::from(columns(&texts))));
            ui.set_current(-1);
            ui.set_rows(ModelRc::new(VecModel::from(rows)));
        }
        ui.set_current(v.current.map_or(-1, |i| i as i32));
        ui.set_has_preview(v.preview.is_some());
        // the pixels are shared: the same picture has the same address
        let at = |m: &Option<Mat>| m.as_ref().map(|m| m.row::<u8>(0).as_ptr());
        if old.is_none_or(|o| at(&o.preview) != at(&v.preview)) {
            ui.set_preview(image(v.preview.as_ref()));
        }
        crate::put! { ui old v;
            set_words words v.words.into();
            set_place place (&v.place).into();
            set_path path (&v.path).into();
            set_status status (&v.status).into();
        }
    });
}

// ---------------------------------------------------------- advanced training
#[derive(Default)]
struct TrainNow {
    left: VecDeque<String>,
    /// the job whose training starts, on its own thread
    starting: Option<(String, crate::task::Task<Option<Teaching>>)>,
    open: Option<(TrainWindow, Rc<Training>)>,
    /// the job to test live when all is over
    test: Option<String>,
    busy: bool,
}
/// Advanced training: `Windows::train`.
#[derive(Default)]
pub struct Train {
    s: Rc<RefCell<TrainNow>>,
    timer: Rc<Timer>,
}
impl Train {
    /// Python's `teaching_run`: this job, or every one, its model taught in a
    /// window over the main window. Nothing happens while one is taught.
    pub fn start(&self, pid: Option<&str>) {
        if self.s.borrow().busy {
            return;
        }
        let left: VecDeque<String> = vs_shell::windows().controller().begin_teaching(pid).into();
        if left.is_empty() {
            return;
        }
        *self.s.borrow_mut() = TrainNow { left, busy: true, ..Default::default() };
        next(&self.s, &self.timer);
    }
    pub fn busy(&self) -> bool {
        self.s.borrow().busy
    }
    pub fn with(&self, f: impl FnOnce(&TrainWindow, &Rc<Training>)) {
        let open = self.s.borrow().open.as_ref().map(|(u, t)| (u.clone_strong(), t.clone()));
        if let Some((ui, t)) = open {
            f(&ui, &t);
        }
    }
    /// With the program: what is being taught is cancelled and undone.
    pub fn close(&self) {
        self.timer.stop();
        let old = self.s.take();
        if let Some((ui, _)) = &old.open {
            window::close_modal(ui);
        }
    }
}
type Now = Rc<RefCell<TrainNow>>;
/// The next job, or the end.
fn next(s: &Now, timer: &Rc<Timer>) {
    let c = vs_shell::windows().controller();
    let Some(pid) = s.borrow_mut().left.pop_front() else {
        c.end_teaching();
        let test = std::mem::take(&mut *s.borrow_mut()).test;
        if let Some(pid) = test {
            vs_shell::windows().live_test(&pid);
        }
        return;
    };
    let (teach, id) = (c.clone(), pid.clone());
    // it takes a picture first
    let task = crate::task::Task::run("training-start", move || Ok(teach.teach(&id)));
    s.borrow_mut().starting = Some((pid, task));
    let (s, t) = (s.clone(), Rc::downgrade(timer));
    timer.start(TimerMode::Repeated, Duration::from_millis(30), move || {
        let got = s.borrow().starting.as_ref().and_then(|(p, t)| t.take().map(|g| (p.clone(), g)));
        let (Some((pid, got)), Some(timer)) = (got, t.upgrade()) else { return };
        s.borrow_mut().starting = None;
        timer.stop();
        let (s, c) = (s.clone(), c.clone());
        window::later(0, move || match got.ok().flatten() {
            Some(t) => {
                let name = c.job(&pid).map(|j| j.name).unwrap_or_default();
                open_training(&s, &timer, &pid, &name, Box::new(t));
            }
            None => next(&s, &timer),              // it said why
        });
    });
}
fn open_training(s: &Now, timer: &Rc<Timer>, pid: &str, name: &str, session: Box<dyn train::Session>) {
    let Ok(ui) = TrainWindow::new() else { return next(s, timer) };
    vs_ui::follow_theme!(ui);
    let owner = ui.as_weak();
    let ask = move |answer: Box<dyn FnOnce(bool)>| {
        if let Some(ui) = owner.upgrade() {
            dialogs::question(Some(ui.window()), "Cancel advanced training",
                              "Stop the advanced training?\n\nEverything it has made so far is deleted, and the job runs with its classic checks.", false, answer);
        }
    };
    let (weak, s2, t2, pid) = (ui.as_weak(), s.clone(), timer.clone(), pid.to_string());
    let training = Training::new(session, name, ask, move |outcome, test| {
        if let Some(ui) = weak.upgrade() {
            window::close_modal(&ui);
        }
        let old = {
            let s = &mut *s2.borrow_mut();
            if test {
                s.test = Some(pid);
            }
            if outcome == "cancelled" {
                s.left.clear();                    // cancelled: not the next job either
            }
            s.open.take()
        };
        window::later(0, move || {
            drop(old);
            next(&s2, &t2);
        });
    });
    wire_training(&ui, &training);
    let me = Rc::downgrade(&training);
    let on_x = move || {
        if let Some(t) = me.upgrade() {
            t.ask_cancel();
        }
        false                                      // never just closed
    };
    let on_x = Rc::new(on_x);
    let mut opened = false;
    vs_shell::windows().with_main(&mut |w| {
        opened = true;
        let x = on_x.clone();
        window::open_modal(Some(w), &ui, move || x());
    });
    if !opened {
        window::open_modal(None, &ui, move || on_x());
    }
    s.borrow_mut().open = Some((ui, training));
}
/// The training window shows `t`.
pub(crate) fn wire_training(ui: &TrainWindow, t: &Rc<Training>) {
    let me = Rc::downgrade(t);
    ui.set_note(train::NOTE.into());
    ui.set_round_help(train::round_help().into());
    ui.set_take_text(train::take_text().into());
    crate::on!(ui me on_take, |t| t.take_round());
    crate::on!(ui me on_train, |t| t.train_now());
    crate::on!(ui me on_keep_toggled, |t, on| t.set_keep(on));
    crate::on!(ui me on_cancel, |t| t.ask_cancel());
    crate::on!(ui me on_test, |t| t.live_test());
    crate::on!(ui me on_ok, |t| t.accept());
    let weak = ui.as_weak();
    let before = RefCell::new(None::<train::View>);
    t.on_view(move |v| {
        let Some(ui) = weak.upgrade() else { return };
        let old = before.replace(Some(v.clone()));
        let old = old.as_ref();
        crate::put! { ui old v;
            set_heading title v.title.into();
            set_job job (&v.job).into();
            set_stage stage (&v.stage).into();
            set_progress progress v.progress as f32;
            set_percent percent (&v.percent).into();
            set_elapsed elapsed (&v.elapsed).into();
            set_left left (&v.left).into();
            set_detail detail (&v.detail).into();
            set_note_shown note v.note;
            set_rounds rounds v.rounds;
            set_earlier earlier (&v.earlier).into();
            set_can_keep can_keep v.can_keep;
            set_keep keep v.keep;
            set_train_text train (&v.train).into();
            set_can_train can_train v.can_train;
            set_can_take can_take v.can_take;
            set_results results ModelRc::new(VecModel::from(v.results.iter().map(|r| ResultLine { name: r.name.into(), value: (&r.value).into(), tip: r.tip.into() }).collect::<Vec<_>>()));
            set_extra extra (&v.extra).into();
            set_cancel_shown cancel v.cancel;
            set_can_cancel can_cancel v.can_cancel;
            set_test_shown test v.test;
            set_ok_text ok v.ok.into();
        }
        let at = |m: &Option<Mat>| m.as_ref().map(|m| m.row::<u8>(0).as_ptr());
        if v.thumb.is_some() && old.is_none_or(|o| at(&o.thumb) != at(&v.thumb)) {
            ui.set_thumb(image(v.thumb.as_ref()));
            ui.set_has_thumb(true);
        }
    });
}
#[cfg(feature = "testing")]
impl Train {
    /// A training that a test plays, in the same window.
    pub fn play(&self, pid: &str, name: &str, session: Box<dyn train::Session>) {
        self.s.borrow_mut().busy = true;
        open_training(&self.s, &self.timer, pid, name, session);
    }
}
