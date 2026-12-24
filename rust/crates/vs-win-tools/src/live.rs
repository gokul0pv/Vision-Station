//! Live Camera (live_view.py): the camera's picture at full rate, for aiming,
//! focusing and choosing an exposure. Nothing is inspected. It shares the
//! camera with the jobs, so it can stay open while one runs.
use crate::qt::Number;
use crate::task::Task;
use serde_json::json;
use slint::{Timer, TimerMode};
use std::cell::RefCell;
use std::path::Path;
use std::rc::{Rc, Weak};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use vs_canvas::geom::{p, Rect};
use vs_canvas::region::{Pen, Shape};
use vs_canvas::Canvas;
use vs_core::py::Dict;
use vs_cv::{ops, Mat};
use vs_station::source::{Camera, SharedCamera};
use vs_station::Controller;

pub const OVERLAYS: [&str; 4] = ["None", "Centre cross", "Thirds grid", "Fine grid (10 x 10)"];
const HOLD: &str = "live";
const EXPOSURE_TIP: &str = "Longer is brighter; a moving part blurs when it is too long";

/// Sharpness of the centre of the frame: variance of the Laplacian at full
/// resolution. Only comparable from moment to moment on the same scene: turn
/// the focus ring and watch for the peak.
pub fn focus_score(img: &Mat) -> f64 {
    let (h, w) = (img.rows() as i64, img.cols() as i64);
    let s = h.min(w).min(800);
    let (y, x) = ((h - s) / 2, (w - s) / 2);
    let cut = img.slice(y, y + s, x, x + s);
    let Ok(l) = ops::gray(&cut).and_then(|g| ops::laplacian_f64(&g)) else { return 0.0 };
    f64::from(vs_cv::np::var(&l.to_vec::<f64>().iter().map(|v| *v as f32).collect::<Vec<_>>(), 0))
}
/// Mean, 0 to 255, and per cent of pixels at 255, on a cheap subsample.
pub fn brightness(img: &Mat) -> (f64, f64) {
    let (ch, mut sum, mut out, mut n) = (img.channels(), 0u64, 0u64, 0u64);
    for y in (0..img.rows()).step_by(8) {
        for q in img.row::<u8>(y).chunks_exact(ch).step_by(8) {
            sum += q.iter().map(|v| u64::from(*v)).sum::<u64>();
            out += u64::from(q.contains(&255));
            n += 1;
        }
    }
    let n = n.max(1) as f64;
    (sum as f64 / (n * ch as f64), out as f64 / n * 100.0)
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct View {
    pub index: usize,
    pub name: String,
    pub rate: String,
    pub status: String,
    pub exposure: f64,
    pub exposure_min: f64,
    pub exposure_max: f64,
    /// 0 to 1000, logarithmic
    pub exposure_slider: i64,
    pub exposure_tip: &'static str,
    pub can_expose: bool,
    pub gain: f64,
    pub gain_min: f64,
    pub gain_max: f64,
    pub gain_decimals: usize,
    pub gain_slider: i64,
    pub gain_label: String,
    pub can_set: bool,
    pub auto: bool,
    pub overlay: usize,
    pub paused: bool,
    /// Vision Station controls a light
    pub light: bool,
    pub lit: bool,
    pub light_state: String,
    pub light_note: String,
    pub level: i64,
}

/// What a camera that is up says of itself.
struct About {
    pylon: bool,
    name: String,
    exposure_ms: f64,
    gain: f64,
    auto: bool,
    /// milliseconds
    range: Option<(f64, f64)>,
    gain_range: Option<(&'static str, f64, f64)>,
}
fn ask(cam: &SharedCamera) -> Result<About, String> {
    let s = cam.settings();
    let pylon = cam.backend().as_deref() == Some("pylon");
    let (mut range, mut gain_range, mut serial) = (None, None, String::new());
    if let Some(t) = cam.thread() {
        serial = t.info().get("serial").map(|v| vs_core::py::str_or_empty(Some(v))).unwrap_or_default();
        if pylon {
            let got = t.call(|c| c.map(|c| Ok((c.exposure_range_us()?, c.gain_unit()?))).transpose()).map_err(|e| e.0)?;
            if let Some((us, unit)) = got {
                range = us.map(|(lo, hi)| (lo / 1000.0, hi / 1000.0));
                gain_range = unit.map(|u| Ok::<_, String>((u.unit, u.min.number()?, u.max.number()?))).transpose()?;
            }
        }
    }
    let model = cam.model();
    let model = if model.is_empty() { format!("Camera {}", cam.index) } else { model };
    let serial = if serial.is_empty() { serial } else { format!("serial {serial}") };
    Ok(About { pylon, name: format!("{model}   {serial}"), exposure_ms: s.exposure_ms, gain: s.gain_db, auto: s.auto_exposure, range, gain_range })
}
/// One opens or closes at a time: a camera opened again at once would be
/// refused while the last window still lets it go.
static GATE: Mutex<()> = Mutex::new(());
fn let_go(cam: Arc<SharedCamera>) {
    let _ = std::thread::Builder::new().name("camera-close".into()).spawn(move || {
        let _one = GATE.lock().unwrap_or_else(|e| e.into_inner());
        cam.stop();
    });
}

struct State {
    index: usize,
    opening: Option<Task<Arc<SharedCamera>>>,
    cam: Option<Arc<SharedCamera>>,
    /// its settings are asked for, and are known
    asking: Option<Task<About>>,
    known: bool,
    watching: bool,
    last: Option<u64>,
    frame: Option<Mat>,
    fitted: Option<(usize, usize)>,
    counted: (Instant, u32),
    fps: f64,
    shapes: Vec<u64>,
    exposure: Number,
    exposure_slider: i64,
    gain: Number,
    gain_slider: i64,
    typed: Option<(bool, f64)>,
    level_waits: bool,
    lighting: Vec<Task<()>>,
    saving: Option<Task<String>>,
    v: View,
}
impl State {
    fn to_slider(n: &Number) -> i64 {
        (1000.0 * (n.value - n.min) / (n.max - n.min)).round_ties_even() as i64
    }
    fn place_exposure(&mut self) {
        let n = &self.exposure;
        if n.min > 0.0 && n.max > n.min {
            self.exposure_slider = (1000.0 * (n.value.max(n.min) / n.min).ln() / (n.max / n.min).ln()).round_ties_even() as i64;
        }
    }
    fn place_gain(&mut self) {
        if self.gain.max > self.gain.min {
            self.gain_slider = State::to_slider(&self.gain);
        }
    }
    fn view(&self) -> View {
        View {
            index: self.index, exposure: self.exposure.value, exposure_min: self.exposure.min, exposure_max: self.exposure.max, exposure_slider: self.exposure_slider,
            gain: self.gain.value, gain_min: self.gain.min, gain_max: self.gain.max, gain_decimals: self.gain.decimals, gain_slider: self.gain_slider, ..self.v.clone()
        }
    }
}

/// How the window's picture is changed: `display.edit(|v| f(&mut v.canvas))`.
pub type Stage = Box<dyn Fn(&mut dyn FnMut(&mut Canvas))>;
type Show = Box<dyn Fn(&View)>;
pub struct Live {
    me: Weak<Live>,
    c: Controller,
    stage: Stage,
    s: RefCell<State>,
    show: RefCell<Option<Show>>,
    shown: RefCell<Option<View>>,
    timer: Timer,
    light: Timer,
    typing: Timer,
}
impl Live {
    pub const POLL_MS: u64 = 60;

    pub fn new(c: Controller, stage: Stage, index: usize) -> Rc<Live> {
        let v = View {
            exposure_tip: EXPOSURE_TIP, can_expose: true, can_set: true, gain_label: "Gain".into(), overlay: 1, ..Default::default()
        };
        // aiming and focusing need the part lit
        c.light().hold(HOLD);
        stage(&mut |c| c.placeholder = "Opening the camera...".into());
        let me = Rc::new_cyclic(|me| Live {
            me: me.clone(), c, stage,
            s: RefCell::new(State {
                index: index.min(16), opening: None, cam: None, asking: None, known: false, watching: false, last: None, frame: None, fitted: None,
                counted: (Instant::now(), 0), fps: 0.0, shapes: vec![], exposure: Number::new(0.05, 5000.0, 2, 0.05), exposure_slider: 0,
                gain: Number::new(0.0, 5000.0, 1, 0.0), gain_slider: 0, typed: None, level_waits: false, lighting: vec![], saving: None, v,
            }),
            show: RefCell::new(None), shown: RefCell::new(None), timer: Timer::default(), light: Timer::default(), typing: Timer::default(),
        });
        me.show_light();
        let weak = me.me.clone();
        me.timer.start(TimerMode::Repeated, Duration::from_millis(Self::POLL_MS), move || if let Some(me) = weak.upgrade() { me.poll() });
        me.reopen();
        me
    }
    pub fn on_view(&self, f: impl Fn(&View) + 'static) {
        *self.show.borrow_mut() = Some(Box::new(f));
        *self.shown.borrow_mut() = None;
        self.update();
    }
    pub fn view(&self) -> View {
        self.s.borrow().view()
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
    fn say(&self, t: impl Into<String>) {
        self.s.borrow_mut().v.status = t.into();
    }

    // ---------------------------------------------------------- the light
    /// Its state and level as they are now.
    fn show_light(&self) {
        let l = self.c.light();
        let s = &mut *self.s.borrow_mut();
        s.v.light = l.enabled();
        if !s.v.light {
            s.v.light_state.clear();
            s.v.light_note = "Not controlled by Vision Station - Settings > Light".into();
            return;
        }
        // switched by hand against the rule, `is_on` is not known until the next change
        s.v.lit = l.lit().or_else(|| l.is_on()) == Some(true);
        let port = vs_core::py::str_or_empty(l.cfg().get("port"));
        s.v.light_state = format!("{}{}", if s.v.lit { "On" } else { "Off" }, if port.is_empty() { String::new() } else { format!("  \u{b7}  {port}") });
        s.v.light_note = l.error();
        if !s.level_waits {
            s.v.level = l.sent_level().unwrap_or_else(|| l.level());
        }
    }
    /// The light follows the slider as it moves.
    pub fn set_level(&self, v: i64) {
        {
            let s = &mut *self.s.borrow_mut();
            s.v.level = v.clamp(0, 255);
            s.level_waits = true;
        }
        let me = self.me.clone();
        self.light.start(TimerMode::SingleShot, Duration::from_millis(120), move || {
            let Some(me) = me.upgrade() else { return };
            let level = me.s.borrow().v.level;
            me.on_light(move |l| {
                l.set_level(level);
            });
        });
        self.update();
    }
    pub fn switch_light(&self, on: bool) {
        self.s.borrow_mut().v.lit = on;
        self.on_light(move |l| if let Err(e) = l.test(on) { eprintln!("[live] light: {e}") });
        self.update();
    }
    fn on_light(&self, f: impl FnOnce(&vs_light::Light) + Send + 'static) {
        let l = self.c.light().clone();
        if l.enabled() {
            self.s.borrow_mut().lighting.push(Task::run("live-light", move || {
                f(&l);
                Ok(())
            }));
        }
    }

    // --------------------------------------------------------- the camera
    /// Another camera, 0 to 16.
    pub fn set_index(&self, index: usize) {
        let index = index.min(16);
        if self.s.borrow().index != index {
            self.s.borrow_mut().index = index;
            self.reopen();
        }
    }
    fn reopen(&self) {
        self.release();
        (self.stage)(&mut |c| c.set_image(None, false));
        {
            let s = &mut *self.s.borrow_mut();
            (s.last, s.frame, s.fitted, s.known, s.asking) = (None, None, None, false, None);
            s.v.name.clear();
            s.v.status = format!("Opening camera {}...", s.index);
            let (cameras, index) = (self.c.cameras().clone(), s.index as i64);
            s.opening = Some(Task::run("camera-open", move || {
                let _one = GATE.lock().unwrap_or_else(|e| e.into_inner());
                Ok(Arc::new(cameras.open(index)))
            }));
            s.watching = false;
        }
        self.update();
    }
    fn release(&self) {
        let s = &mut *self.s.borrow_mut();
        s.watching = false;
        if let Some(cam) = s.cam.take() {
            let_go(cam);
        }
    }
    fn no_picture(&self, why: String) {
        self.s.borrow_mut().watching = false;
        (self.stage)(&mut |c| c.placeholder = "No picture".into());
        self.say(why);
    }
    fn know(&self, a: About) {
        let s = &mut *self.s.borrow_mut();
        if let Some((lo, hi)) = a.range {
            s.exposure.limit(lo.max(0.01), hi.min(10000.0));
        }
        if let Some((unit, lo, hi)) = a.gain_range {
            s.gain = Number::new(lo, hi, if unit == "raw" { 0 } else { 1 }, s.gain.value);
            s.v.gain_label = format!("Gain ({unit})");
        }
        s.exposure.set(a.exposure_ms);
        s.gain.set(a.gain);
        s.place_exposure();
        s.place_gain();
        s.v.auto = a.auto;
        s.v.can_set = a.pylon;
        s.v.can_expose = a.pylon && !a.auto;
        if !a.pylon {
            s.v.exposure_tip = "An OpenCV device: exposure cannot be set from here";
        }
        s.v.name = a.name;
        s.known = true;
    }

    // ------------------------------------------------------- its settings
    /// A number typed counts once the typing pauses, or at Enter.
    pub fn type_exposure(&self, v: f64) {
        self.type_soon(false, v);
    }
    pub fn type_gain(&self, v: f64) {
        self.type_soon(true, v);
    }
    fn type_soon(&self, gain: bool, v: f64) {
        self.s.borrow_mut().typed = Some((gain, v));
        let me = self.me.clone();
        self.typing.start(TimerMode::SingleShot, Duration::from_millis(500), move || if let Some(me) = me.upgrade() { me.typed() });
    }
    /// Enter, or the field was left.
    pub fn typed(&self) {
        self.typing.stop();
        let typed = self.s.borrow_mut().typed.take();
        match typed {
            Some((false, v)) => self.set_exposure(v),
            Some((true, v)) => self.set_gain(v),
            None => {}
        }
    }
    pub fn set_exposure(&self, ms: f64) {
        let old = self.s.borrow().exposure.value;
        let new = {
            let s = &mut *self.s.borrow_mut();
            s.exposure.set(ms);
            if s.exposure.value != old {
                s.place_exposure();
            }
            s.exposure.value
        };
        self.apply(new != old);
    }
    pub fn slide_exposure(&self, v: i64) {
        let (lo, hi) = { let s = self.s.borrow(); (s.exposure.min, s.exposure.max) };
        self.s.borrow_mut().exposure_slider = v;
        self.set_exposure(lo * (hi / lo).powf(v as f64 / 1000.0));
    }
    pub fn set_gain(&self, g: f64) {
        let old = self.s.borrow().gain.value;
        let new = {
            let s = &mut *self.s.borrow_mut();
            s.gain.set(g);
            if s.gain.value != old {
                s.place_gain();
            }
            s.gain.value
        };
        self.apply(new != old);
    }
    pub fn slide_gain(&self, v: i64) {
        let (lo, hi) = { let s = self.s.borrow(); (s.gain.min, s.gain.max) };
        self.s.borrow_mut().gain_slider = v;
        self.set_gain(lo + (hi - lo) * v as f64 / 1000.0);
    }
    pub fn set_auto(&self, on: bool) {
        let old = std::mem::replace(&mut self.s.borrow_mut().v.auto, on);
        self.apply(old != on);
    }
    /// The camera runs with them, and they are kept for it.
    fn apply(&self, changed: bool) {
        let to = {
            let s = &mut *self.s.borrow_mut();
            let cam = s.cam.clone().filter(|c| changed && c.backend().as_deref() == Some("pylon"));
            cam.map(|cam| {
                s.v.can_expose = !s.v.auto;
                (cam, s.index as i64, s.exposure.value, s.gain.value, s.v.auto)
            })
        };
        if let Some((cam, index, ms, gain, auto)) = to {
            let mut n = cam.settings();
            (n.auto_exposure, n.exposure_ms, n.gain_db, n.auto_gain) = (auto, ms, gain, false);
            cam.update_settings(&n);
            self.c.settings().save_live(index, ms, gain, auto);
        }
        self.update();
    }

    // --------------------------------------------------------------- frames
    fn poll(&self) {
        self.poll_light();
        self.poll_saving();
        let opened = {
            let s = &mut *self.s.borrow_mut();
            let got = s.opening.as_ref().and_then(Task::take);
            if got.is_some() {
                s.opening = None;
            }
            got
        };
        match opened {
            Some(Ok(cam)) => {
                let s = &mut *self.s.borrow_mut();
                (s.cam, s.watching) = (Some(cam), true);
            }
            Some(Err(e)) => self.say(format!("The camera would not open: {e}")),
            None => {}
        }
        self.look();
        self.update();
    }
    fn look(&self) {
        let Some(cam) = self.s.borrow().cam.clone().filter(|_| self.s.borrow().watching) else { return };
        let why = |or: &str| Some(cam.last_error()).filter(|e| !e.is_empty()).unwrap_or_else(|| or.into());
        if cam.backend().is_none() {
            if !cam.is_alive() {
                self.no_picture(why("The camera did not start."));
            }
            return;
        }
        if !cam.is_alive() {
            // unplugged: the last frame must not stay up as if live
            self.s.borrow_mut().watching = false;
            return self.say(why("The camera stopped."));
        }
        if !self.s.borrow().known {
            let got = {
                let s = &mut *self.s.borrow_mut();
                let c = cam.clone();
                s.asking.get_or_insert_with(|| Task::run("camera-ask", move || ask(&c))).take()
            };
            match got {
                None => return,
                Some(Ok(a)) => self.know(a),
                Some(Err(e)) => {
                    self.release();
                    return self.no_picture(format!("The camera stopped answering: {e}"));
                }
            }
        }
        let paused = {
            let s = &mut *self.s.borrow_mut();
            let seq = cam.thread().map(|t| t.frames());
            if seq.is_some() && seq == s.last {
                return;
            }
            s.last = seq;
            s.counted.1 += 1;
            let t = s.counted.0.elapsed().as_secs_f64();
            if t >= 1.0 {
                s.fps = f64::from(s.counted.1) / t;
                s.counted = (Instant::now(), 0);
            }
            s.v.paused
        };
        let Some(f) = cam.get_frame().filter(|_| !paused) else { return };
        let size = (f.cols(), f.rows());
        let new_size = self.s.borrow().fitted != Some(size);
        (self.stage)(&mut |c| {
            c.set_image(Some(&f), true);
            if new_size {
                c.fit();
            }
        });
        self.s.borrow_mut().frame = Some(f.clone());
        if new_size {
            self.s.borrow_mut().fitted = Some(size);
            self.draw_overlay();
        }
        let (mean, burnt) = brightness(&f);
        let (fps, once) = { let s = self.s.borrow(); (s.fps, s.counted.1 == 0) };
        if once {
            self.show_light();
        }
        let text = describe(fps, &f, mean, burnt, focus_score(&f), &cam.last_error());
        let s = &mut *self.s.borrow_mut();
        s.v.rate = format!("\u{25cf}  {fps:.1} fps");
        s.v.status = text;
    }
    fn poll_light(&self) {
        let done = {
            let s = &mut *self.s.borrow_mut();
            let n = s.lighting.len();
            s.lighting.retain(|t| t.take().is_none());
            n > 0 && s.lighting.is_empty()
        };
        if done {
            if !self.light.running() {
                self.s.borrow_mut().level_waits = false;
            }
            self.show_light();
        }
    }
    pub fn set_paused(&self, on: bool) {
        self.s.borrow_mut().v.paused = on;
        self.update();
    }

    // --------------------------------------------------------------- guides
    pub fn set_overlay(&self, kind: usize) {
        self.s.borrow_mut().v.overlay = kind;
        self.draw_overlay();
        self.update();
    }
    fn draw_overlay(&self) {
        let (old, new) = {
            let s = &mut *self.s.borrow_mut();
            let new = s.fitted.map_or(vec![], |(w, h)| guides(s.v.overlay, w as f64, h as f64));
            (std::mem::take(&mut s.shapes), new)
        };
        let pen = Pen { alpha: 200, ..Pen::solid([0, 230, 255], 1.5) };
        let mut ids = vec![];
        (self.stage)(&mut |c| {
            old.iter().for_each(|id| c.remove_extra(*id));
            ids = new.iter().map(|g| c.add_shape(g.clone(), pen, 50.0)).collect();
        });
        self.s.borrow_mut().shapes = ids;
    }
    pub fn fit(&self) {
        (self.stage)(&mut |c| c.fit());
    }

    // --------------------------------------------------------------- saving
    /// The name offered for a picture saved now; None: no picture yet.
    pub fn file_name(&self) -> Option<String> {
        self.s.borrow().frame.as_ref()?;
        Some(chrono::Local::now().format("camera_%Y%m%d_%H%M%S.png").to_string())
    }
    /// The frame at full resolution, with the light level it was taken at: used
    /// as a job's reference, the job takes its pictures at that level.
    pub fn save(&self, path: &Path) {
        let Some(f) = self.s.borrow().frame.clone() else { return };
        let info = self.c.light().level_now().map(|v| Dict::from_iter([("light_level".to_string(), json!(v))]));
        let path = path.to_path_buf();
        self.s.borrow_mut().saving = Some(Task::run("save-picture", move || {
            let ok = vs_engine::imio::imwrite(&path, &f, &[], info.as_ref());
            let name = path.display();
            Ok(match info.as_ref().and_then(|i| i["light_level"].as_i64()) {
                _ if !ok => format!("Could not save {name}"),
                Some(l) => format!("Saved {name} (light level {l})"),
                None => format!("Saved {name}"),
            })
        }));
    }
    fn poll_saving(&self) {
        let got = {
            let s = &mut *self.s.borrow_mut();
            let got = s.saving.as_ref().and_then(Task::take);
            if got.is_some() {
                s.saving = None;
            }
            got
        };
        if let Some(t) = got {
            self.say(t.unwrap_or_else(|e| format!("Could not save the picture: {e}")));
        }
    }
    /// Nothing opens, asks or saves at the moment; for tests.
    pub fn settled(&self) -> bool {
        let s = self.s.borrow();
        s.opening.is_none() && (s.known || !s.watching) && s.saving.is_none() && s.lighting.is_empty()
    }
}
impl Drop for Live {
    fn drop(&mut self) {
        if let Some(cam) = self.s.get_mut().cam.take() {
            let_go(cam);
        }
        self.c.light().release(HOLD);
    }
}

/// The line under the picture.
pub fn describe(fps: f64, f: &Mat, mean: f64, burnt: f64, sharp: f64, last_error: &str) -> String {
    let mut t = format!("{fps:.1} frames/s     brightness {mean:.0} / 255     burnt out {burnt:.2} %     sharpness {sharp:.0}     {} x {}", f.cols(), f.rows());
    if mean < 40.0 {
        t += "   - dark: lengthen the exposure or add light";
    } else if burnt > 2.0 {
        t += "   - parts are burnt out: shorten the exposure";
    }
    if !last_error.is_empty() {
        t += &format!("   (last camera message: {last_error})");
    }
    t
}
/// The lines of `OVERLAYS[kind]` on a picture of this size.
pub fn guides(kind: usize, w: f64, h: f64) -> Vec<Shape> {
    let grid = |n: usize| -> Vec<Shape> {
        let at = |i: usize, side: f64| side * i as f64 / n as f64;
        (1..n).map(|i| Shape::Line(p(at(i, w), 0.0), p(at(i, w), h))).chain((1..n).map(|i| Shape::Line(p(0.0, at(i, h)), p(w, at(i, h))))).collect()
    };
    match kind {
        1 => {
            let r = w.min(h) * 0.03;               // a small ring marks the exact centre
            let mut v = grid(2);
            v.push(Shape::Ellipse(Rect::new(w / 2.0 - r, h / 2.0 - r, 2.0 * r, 2.0 * r)));
            v
        }
        2 => grid(3),
        3 => grid(10),
        _ => vec![],
    }
}
