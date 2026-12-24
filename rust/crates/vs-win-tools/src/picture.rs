//! Picture settings (picture_settings.py): the light level, exposure, gain and
//! colour one job takes its camera picture with, seen on the live picture.
use crate::panel::{Host, SidePanel};
use crate::qt::Number;
use serde_json::json;
use slint::{Timer, TimerMode, Window};
use std::cell::{Cell, RefCell};
use std::rc::{Rc, Weak};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};
use vs_core::py::Dict;
use vs_engine::py::float;
use vs_cv::Mat;
use vs_engine::picture_colour::{measure, Colour, SATURATION};
use vs_station::source::{Camera, Cameras};
use vs_station::ImageSource;
use vs_ui::dialogs::{self, Ask, Kind, Look};

/// what holds the light on
const HOLD: &str = "picture";
const TITLE: &str = "Picture settings";

fn held<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Frames from the camera, one after another, at the settings asked for, on a
/// thread of its own: at a long exposure each takes up to a second.
#[derive(Default)]
struct Feed {
    /// exposure and gain; None: the camera's own
    want: Mutex<(Option<f64>, Option<f64>)>,
    stop: AtomicBool,
    /// the camera is let go
    ended: AtomicBool,
    /// unit, lowest, highest
    gain: Mutex<Option<(String, f64, f64)>>,
    /// a frame waiting to be shown: no other is taken meanwhile
    frame: Mutex<Option<Mat>>,
    failed: Mutex<Option<String>>,
}
impl Feed {
    fn run(&self, cameras: &Cameras, index: i64, paused: impl Fn() -> bool) {
        let stop = || self.stop.load(Ordering::SeqCst);
        let cam = cameras.open(index);
        let t = Instant::now();
        while cam.backend().is_none() && cam.is_alive() && !stop() && t.elapsed() < Duration::from_secs(8) {
            std::thread::sleep(Duration::from_millis(50));
        }
        let mut gain = ("dB".to_string(), 0.0, 48.0);
        if let Some(t) = cam.thread().filter(|_| !stop()) {
            let got = t.call(|c| Ok(c.map(|c| c.gain_unit()).transpose()?.flatten())).map_err(|e| e.0)
                .and_then(|g| g.map(|g| Ok((g.unit.to_string(), g.min.number()?, g.max.number()?))).transpose());
            match got {
                Ok(g) => gain = g.unwrap_or(gain),
                Err(e) => eprintln!("[picture] gain range not read: {e}"),
            }
        }
        *held(&self.gain) = Some(gain);
        while !stop() {
            if paused() || held(&self.frame).is_some() {
                std::thread::sleep(Duration::from_millis(20));
                continue;
            }
            let (ms, gain) = *held(&self.want);
            let got = cam.frame_at_exposure(ms, 2, 4.0, gain);
            if stop() {
                break;
            }
            match got {
                Some(m) => {
                    *held(&self.frame) = Some(m);
                    std::thread::sleep(Duration::from_millis(50));
                }
                None => {
                    let why = cam.last_error();
                    *held(&self.failed) = Some(if why.is_empty() { "the camera gave no picture".into() } else { why });
                    std::thread::sleep(Duration::from_millis(300));
                }
            }
        }
        cam.back_to_own();
        cam.stop();
    }
}

/// What the recipe says, or would.
#[derive(Debug, Clone, Default, PartialEq)]
struct Values {
    level: Option<i64>,
    ms: Option<f64>,
    gain: Option<f64>,
    colour: Option<Colour>,
}
impl Values {
    fn of(spec: &Dict, colour: Option<Colour>) -> Values {
        let n = |k: &str| spec.get(k).filter(|v| !v.is_null()).and_then(|v| float(v).ok());
        Values { level: n("light_level").map(|v| v as i64), ms: n("camera_exposure_ms").filter(|v| *v != 0.0), gain: n("camera_gain"), colour }
    }
}

/// Everything the panel shows.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct View {
    pub stats: String,
    pub level: i64,
    /// Vision Station controls the light
    pub lit: bool,
    pub ms: f64,
    /// its slider, in tenths
    pub ms_slider: i64,
    pub gain: f64,
    pub gain_min: f64,
    pub gain_max: f64,
    pub gain_decimals: usize,
    pub gain_unit: &'static str,
    pub gain_own: bool,
    pub clear: bool,
    pub black: i64,
    pub white: i64,
    /// per cent
    pub colour: i64,
    /// letting the camera go, or the AI at work: no control answers
    pub busy: bool,
}

struct State {
    index: i64,
    base_ms: f64,
    start: Values,
    level: i64,
    ms: Number,
    gain: Number,
    gain_unit: &'static str,
    gain_own: bool,
    clear: bool,
    black: i64,
    white: i64,
    sat: i64,
    stats: String,
    full: Option<Mat>,
    feed: Option<Arc<Feed>>,
    held: bool,
    open: bool,
    busy: bool,
}
impl State {
    fn colour(&self) -> Option<Colour> {
        if !self.clear {
            return None;
        }
        Colour::of(&json!({"black": self.black, "white": self.white, "saturation": self.sat as f64 / 100.0}))
    }
    fn own_ms(&self) -> Option<f64> {
        Some(self.ms.value).filter(|v| (v - self.base_ms).abs() >= 1e-3)
    }
    fn own_gain(&self) -> Option<f64> {
        (!self.gain_own).then_some(self.gain.value)
    }
    fn set_colour(&mut self, c: Option<Colour>) {
        self.clear = c.is_some();
        if let Some(c) = c {
            self.black = c.black.clamp(0, 80);
            self.white = c.white.clamp(120, 255);
            self.sat = (100.0 * c.saturation).round_ties_even().clamp(50.0, 200.0) as i64;
        }
    }
}

type Show = Box<dyn Fn(&View)>;
type Then = Box<dyn FnOnce()>;
pub struct PictureSettings {
    me: Weak<PictureSettings>,
    host: Rc<dyn Host>,
    s: RefCell<State>,
    show: RefCell<Option<Show>>,
    shown: RefCell<Option<View>>,
    timer: Timer,
    light: Timer,
    /// once the camera is let go
    then: RefCell<Vec<Then>>,
    closed: Cell<bool>,
}

thread_local! {
    /// One at a time in the whole program: two would set one camera two ways.
    static OPEN: RefCell<Weak<PictureSettings>> = const { RefCell::new(Weak::new()) };
}

/// Before the editor opens the panel: whether it can be, the one of another
/// job closed first. Says why not.
pub fn may_set_picture(host: &Rc<dyn Host>, done: impl FnOnce(bool) + 'static) {
    let c = host.controller();
    let camera = c.job(&host.pid()).is_some_and(|j| ImageSource::from_spec(Some(&j.source)).uses_camera());
    let why = if !camera {
        "This job does not take its picture from the camera - set its Image Source to the camera first."
    } else if c.view().running {
        "Stop the inspection first."
    } else {
        ""
    };
    if !why.is_empty() {
        over(host, |w| dialogs::message(w, Kind::Info, TITLE, why, || ()));
        return done(false);
    }
    match OPEN.with_borrow(Weak::upgrade).filter(|p| p.is_open()) {
        Some(p) if p.host.pid() != host.pid() => p.ask_close(Box::new(done)),
        _ => done(true),
    }
}
/// A dialog over the editor.
fn over(host: &Rc<dyn Host>, f: impl FnOnce(Option<&Window>)) {
    let mut f = Some(f);
    host.with_window(&mut |w| if let Some(f) = f.take() { f(Some(w)) });
    if let Some(f) = f {
        f(None);
    }
}

impl PictureSettings {
    /// Made by `picture_settings!`; a test without a window calls it itself.
    pub fn new(host: Rc<dyn Host>) -> Rc<PictureSettings> {
        let (c, pid) = (host.controller(), host.pid());
        let job = c.job(&pid);
        let src = ImageSource::from_spec(job.as_ref().map(|j| &j.source));
        let base = c.settings().camera(src.camera_index);
        let base_ms = base.as_ref().map(|b| b.exposure_ms).filter(|v| *v != 0.0).unwrap_or(10.0);
        let base_gain = base.as_ref().map_or(0.0, |b| b.gain_db);
        let spec = job.map(|j| j.spec).unwrap_or_default();
        let start = Values::of(&spec, src.colour);
        let light = c.light();
        let mut s = State {
            index: src.camera_index, base_ms,
            level: start.level.unwrap_or_else(|| if light.enabled() { light.level() } else { 128 }).clamp(0, 255),
            ms: Number::new(0.1, 200.0, 2, start.ms.unwrap_or(base_ms)),
            // limited once the camera said how far it goes
            gain: { let g = start.gain.unwrap_or(base_gain); Number::new(0.0, g.max(48.0), 1, g) },
            gain_unit: " dB", gain_own: start.gain.is_none(), clear: false, black: 0, white: 255, sat: 100, start,
            stats: "Starting the camera...".into(), full: None, feed: None, held: false, open: true, busy: false,
        };
        s.set_colour(src.colour);
        let me = Rc::new_cyclic(|me| PictureSettings {
            me: me.clone(), host, s: RefCell::new(s), show: RefCell::new(None), shown: RefCell::new(None), timer: Timer::default(), light: Timer::default(),
            then: RefCell::default(), closed: Cell::new(false),
        });
        OPEN.with_borrow_mut(|o| *o = Rc::downgrade(&me));
        me.start();
        me
    }
    pub fn on_view(&self, f: impl Fn(&View) + 'static) {
        *self.show.borrow_mut() = Some(Box::new(f));
        *self.shown.borrow_mut() = None;
        self.update();
    }
    pub fn view(&self) -> View {
        let s = self.s.borrow();
        View {
            stats: s.stats.clone(), level: s.level, lit: self.host.controller().light().enabled(), ms: s.ms.value, ms_slider: ((s.ms.value * 10.0) as i64).clamp(1, 2000),
            gain: s.gain.value, gain_min: s.gain.min, gain_max: s.gain.max, gain_decimals: s.gain.decimals, gain_unit: s.gain_unit, gain_own: s.gain_own,
            clear: s.clear, black: s.black, white: s.white, colour: s.sat, busy: s.busy,
        }
    }
    fn update(&self) {
        let v = self.view();
        if self.shown.borrow().as_ref() == Some(&v) {
            return;
        }
        if let Some(f) = &*self.show.borrow() {
            f(&v);
        }
        *self.shown.borrow_mut() = Some(v);
    }
    pub fn is_open(&self) -> bool {
        self.s.borrow().open
    }

    // ---------------------------------------------------------- the camera
    fn start(&self) {
        let c = self.host.controller();
        if !self.is_open() {
            return;
        }
        let light = c.light();
        if light.enabled() {
            light.hold(HOLD);
            self.s.borrow_mut().held = true;
            self.send_light();
        }
        let feed = Arc::new(Feed::default());
        let index = {
            let s = &mut *self.s.borrow_mut();
            s.feed = Some(feed.clone());
            s.busy = false;
            s.index
        };
        self.camera_changed();
        let (cameras, f) = (c.cameras().clone(), feed.clone());
        let started = std::thread::Builder::new().name("picture-settings".into()).spawn(move || {
            struct Ended<'a>(&'a Feed);
            impl Drop for Ended<'_> {
                fn drop(&mut self) {
                    self.0.ended.store(true, Ordering::SeqCst);
                }
            }
            let _end = Ended(&f);
            f.run(&cameras, index, || c.view().running);
        });
        if let Err(e) = started {
            *held(&feed.failed) = Some(e.to_string());
            feed.ended.store(true, Ordering::SeqCst);
        }
        let me = self.me.clone();
        self.timer.start(TimerMode::Repeated, Duration::from_millis(30), move || if let Some(me) = me.upgrade() { me.poll() });
        self.update();
    }
    /// Camera and light let go; `then` once they are.
    fn stop(&self, then: impl FnOnce() + 'static) {
        self.then.borrow_mut().push(Box::new(then));
        self.light.stop();
        let light = {
            let s = &mut *self.s.borrow_mut();
            s.busy = true;
            if let Some(f) = &s.feed {
                f.stop.store(true, Ordering::SeqCst);
            }
            std::mem::take(&mut s.held)
        };
        if light {
            self.host.controller().light().release(HOLD);
        }
        self.poll();
        self.update();
    }
    fn poll(&self) {
        let Some(feed) = self.s.borrow().feed.clone() else { return self.stopped() };
        if feed.stop.load(Ordering::SeqCst) {
            if feed.ended.load(Ordering::SeqCst) {
                self.s.borrow_mut().feed = None;
                self.stopped();
            }
            return;
        }
        if let Some((unit, lo, hi)) = held(&feed.gain).take() {
            let s = &mut *self.s.borrow_mut();
            let raw = unit == "raw";
            s.gain = Number::new(lo, hi, if raw { 0 } else { 1 }, s.gain.value);
            s.gain_unit = if unit == "dB" { " dB" } else { "" };
        }
        // Python never shows it either: its message waits for the event loop of
        // a thread that has none while it takes pictures
        if let Some(why) = held(&feed.failed).take() {
            eprintln!("[picture] camera: {why}");
        }
        self.camera_changed();
        let full = held(&feed.frame).clone();
        if let Some(full) = full {
            self.s.borrow_mut().full = Some(full);
            self.show_picture();
            *held(&feed.frame) = None;
        }
        self.update();
    }
    fn stopped(&self) {
        let then = std::mem::take(&mut *self.then.borrow_mut());
        if !then.is_empty() {
            self.timer.stop();
            then.into_iter().for_each(|f| f());
        }
    }
    fn send_light(&self) {
        let (c, level) = (self.host.controller(), self.s.borrow().level);
        if c.light().enabled() {
            c.light().send_level(level);
        }
    }
    fn camera_changed(&self) {
        let s = self.s.borrow();
        if let Some(f) = &s.feed {
            *held(&f.want) = (s.own_ms(), s.own_gain());
        }
    }

    // --------------------------------------------------------- the controls
    fn change(&self, f: impl FnOnce(&mut State)) {
        f(&mut self.s.borrow_mut());
        self.camera_changed();
        self.update();
    }
    pub fn set_level(&self, v: i64) {
        self.change(|s| s.level = v.clamp(0, 255));
        let me = self.me.clone();
        self.light.start(TimerMode::SingleShot, Duration::from_millis(150), move || if let Some(me) = me.upgrade() { me.send_light() });
    }
    pub fn set_ms(&self, v: f64) {
        self.change(|s| s.ms.set(v));
    }
    /// The slider beside it, in tenths of a millisecond.
    pub fn slide_ms(&self, v: i64) {
        self.set_ms(v as f64 / 10.0);
    }
    pub fn set_gain(&self, v: f64) {
        self.change(|s| s.gain.set(v));
    }
    /// The gain set in Settings > Camera.
    pub fn set_gain_own(&self, on: bool) {
        self.change(|s| s.gain_own = on);
    }
    pub fn set_clear(&self, on: bool) {
        self.change(|s| s.clear = on);
        self.show_picture();
    }
    pub fn set_black(&self, v: i64) {
        self.change(|s| s.black = v.clamp(0, 80));
        self.show_picture();
    }
    pub fn set_white(&self, v: i64) {
        self.change(|s| s.white = v.clamp(120, 255));
        self.show_picture();
    }
    pub fn set_saturation(&self, v: i64) {
        self.change(|s| s.sat = v.clamp(50, 200));
        self.show_picture();
    }
    /// Black and white points from the live picture.
    pub fn auto_levels(&self) {
        let Some(full) = self.s.borrow().full.clone() else { return };
        let c = measure(&full, SATURATION).ok().flatten().unwrap_or(Colour { black: 0, white: 255, saturation: 1.0 });
        self.change(|s| {
            let on = s.clear;
            s.set_colour(Some(c));
            s.clear = on;
        });
        self.show_picture();
    }

    // ---------------------------------------------------------- the picture
    /// The live picture as the job would take it now.
    pub fn picture(&self) -> Option<Mat> {
        let s = self.s.borrow();
        let full = s.full.as_ref()?;
        Some(s.colour().and_then(|c| c.apply(full).ok()).unwrap_or_else(|| full.clone()))
    }
    fn show_picture(&self) {
        let Some(img) = self.picture().filter(|_| self.is_open()) else { return };
        let (grey, clip) = exposed(&img);
        self.s.borrow_mut().stats = format!("Live: mean grey {:.0} %, burnt out {:.1} %", 100.0 * grey / 255.0, 100.0 * clip);
        self.host.show_live(Some(&img));
        self.update();
    }

    // ---------------------------------------------------------- the buttons
    fn values(&self) -> Values {
        let s = self.s.borrow();
        let level = self.host.controller().light().enabled().then_some(s.level);
        Values { level, ms: s.own_ms(), gain: s.own_gain(), colour: s.colour() }
    }
    pub fn changed(&self) -> bool {
        let (v, s) = (self.values(), &self.s.borrow().start);
        v.ms != s.ms || v.gain != s.gain || v.colour != s.colour || v.level.is_some() && v.level != s.level
    }
    /// The values into the job's recipe, on disk and in memory.
    pub fn apply_to_job(&self) -> bool {
        let (c, pid, v) = (self.host.controller(), self.host.pid(), self.values());
        let Some(job) = c.job(&pid) else { return false };
        let mut keys = Dict::from_iter([("camera_exposure_ms".to_string(), json!(v.ms)), ("camera_gain".to_string(), json!(v.gain))]);
        if let Some(l) = v.level {
            keys.insert("light_level".into(), json!(l));
            if v.level != self.s.borrow().start.level {
                c.light().forget_job(&pid);
            }
        }
        let mut src = ImageSource::from_spec(Some(&job.source));
        src.colour = v.colour;
        keys.insert("image_source".into(), src.to_spec());
        c.write_keys(&pid, &keys);
        self.s.borrow_mut().start = v;
        true
    }
    pub fn use_as_reference(&self) {
        let Some(img) = self.picture() else {
            return over(&self.host, |w| dialogs::message(w, Kind::Info, TITLE, "No picture from the camera yet.", || ()));
        };
        // refused (another size), the settings stay unsaved too: saved alone
        // they no longer matched the reference
        if self.host.set_reference(&img) {
            self.apply_to_job();
            let c = self.host.controller();
            let name = c.job(&self.host.pid()).map_or_else(String::new, |j| j.name);
            c.status(&format!("{name}: new good reference taken with these picture settings"), 10000);
            self.close();
        }
    }
    pub fn save(&self) {
        if !self.changed() {
            return self.close();
        }
        if self.host.controller().job(&self.host.pid()).is_some_and(|j| j.reference.is_some()) {
            let me = self.me.clone();
            let text = "The good reference picture was taken with the old settings, and every check compares with it.\n\nTake the live picture as the new good \
                        reference too?\n\n(Yes is recommended. Make sure a GOOD part is under the camera.)";
            let ask = Ask { enter: 0, escape: 2, ..Ask::new(Kind::Question, TITLE, text, &["Yes", "No", "Cancel"]) };
            return over(&self.host, |w| dialogs::ask(w, ask, move |r| {
                let Some(me) = me.upgrade() else { return };
                match r.button {
                    0 => me.use_as_reference(),
                    1 => {
                        me.apply_to_job();
                        me.close();
                    }
                    _ => {}
                }
            }));
        }
        self.apply_to_job();
        self.close();
    }
    /// The AI reference image (light, exposure, colour), then its values shown
    /// here to adjust.
    pub fn let_ai_choose(&self) {
        let me = self.me.clone();
        self.stop(move || {
            let Some(me) = me.upgrade() else { return };
            let host = me.host.clone();
            host.ai_reference(Box::new(move |got| {
                if got {
                    me.read_job();
                }
                me.start();
            }));
        });
    }
    fn read_job(&self) {
        let Some(job) = self.host.controller().job(&self.host.pid()) else { return };
        let colour = ImageSource::from_spec(Some(&job.source)).colour;
        let v = Values::of(&job.spec, colour);
        self.change(|s| {
            if let Some(l) = v.level {
                s.level = l.clamp(0, 255);
            }
            s.ms.set(v.ms.unwrap_or(s.base_ms));
            s.set_colour(colour);
            s.start = v;
        });
        self.show_picture();
    }
    fn let_go(&self, done: impl FnOnce() + 'static) {
        self.s.borrow_mut().open = false;
        let me = self.me.clone();
        self.stop(move || {
            if let Some(me) = me.upgrade() {
                if !me.closed.replace(true) {
                    me.host.show_live(None);
                    me.host.closed();
                }
            }
            done();
        });
    }
}
impl SidePanel for PictureSettings {
    fn on_canvas(&self, _: &vs_canvas::types::Event) -> bool {
        false
    }
    fn run_finished(&self) {
        if self.is_open() {
            if self.s.borrow().held {
                self.send_light();
            }
            self.camera_changed();
        }
    }
    fn ask_close(self: Rc<Self>, done: Box<dyn FnOnce(bool)>) {
        if !self.is_open() || !self.changed() {
            return self.let_go(move || done(true));
        }
        let name = self.host.controller().job(&self.host.pid()).map_or_else(String::new, |j| j.name);
        let ask = Ask {
            buttons: [("Save", Look::Normal), ("Discard", Look::Danger), ("Cancel", Look::Normal)].map(|b| (b.0.to_string(), b.1)).to_vec(),
            enter: 0,
            escape: 2,
            ..Ask::new(Kind::Question, TITLE, &format!("Save the changed picture settings of {name}?"), &[])
        };
        let host = self.host.clone();
        over(&host, move |w| dialogs::ask(w, ask, move |r| {
            if r.button == 2 {
                return done(false);
            }
            if r.button == 0 {
                self.apply_to_job();
            }
            self.let_go(move || done(true));
        }));
    }
    fn close(&self) {
        self.let_go(|| ());
    }
}
impl Drop for PictureSettings {
    fn drop(&mut self) {
        let s = self.s.get_mut();
        if let Some(f) = &s.feed {
            f.stop.store(true, Ordering::SeqCst);
        }
        if s.held {
            self.host.controller().light().release(HOLD);
        }
    }
}

/// Mean grey (0 to 255) and the share burnt out (0 to 1), on every eighth pixel.
pub fn exposed(img: &Mat) -> (f64, f64) {
    let (ch, mut sum, mut out, mut n) = (img.channels(), 0u64, 0u64, 0u64);
    for y in (0..img.rows()).step_by(8) {
        for p in img.row::<u8>(y).chunks_exact(ch).step_by(8) {
            sum += p.iter().map(|v| u64::from(*v)).sum::<u64>();
            out += u64::from(p.iter().any(|v| *v >= 250));
            n += 1;
        }
    }
    let n = n.max(1) as f64;
    (sum as f64 / ch as f64 / n, out as f64 / n)
}
