//! The Inspect view in the window: the model's rows into Slint's, the
//! pictures at the size they are shown, tags and the zoom on a fault.
use crate::inspect::{Model, Side};
use crate::stage::{self, Rect, Tag};
use crate::{tokens, ui};
use slint::{ComponentHandle, Global, Image, Model as _, ModelRc, VecModel};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::{Rc, Weak};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use ui::{FaultRow, Mark, SideRow, Track, Zoom};
use vs_canvas::previews::{cache, to_image};
use vs_cv::{ops, Mat};
use vs_ui::window::later;

pub struct Board {
    pub model: Arc<Mutex<Model>>,
    ui: slint::Weak<ui::MainWindow>,
    seen: RefCell<Seen>,
}
/// What the window has now.
#[derive(Default)]
struct Seen {
    sides: Vec<Side>,
    faults: Vec<crate::inspect::Fault>,
    pictures: HashMap<String, Shown>,
    rows: Rc<VecModel<SideRow>>,
    marks: Vec<Rc<VecModel<i32>>>,
    /// each side's good checks as they lie on its view, and their tags
    tags: HashMap<usize, Vec<Option<(Rect, (f64, f64))>>>,
    arranging: bool,
}

/// A side's pictures, its reference and its last result's, each with a number
/// that is never used again. Python keeps what it has reduced under the
/// picture's address, which a later one gets again: then an earlier board is
/// shown beside the present verdict.
#[derive(Default)]
struct Shown {
    kept: [Option<(Mat, i32)>; 2],
    /// what Slint asks again for: the picture is another, or a sharp one is there
    change: i32,
}
impl Shown {
    fn take(&mut self, m: Option<&Mat>, reference: bool) {
        let kept = &mut self.kept[reference as usize];
        // held here, so nothing else can lie at its place meanwhile
        if !same(kept.as_ref().map(|k| &k.0), m) {
            *kept = m.map(|m| (m.clone(), next()));
        }
    }
}
fn next() -> i32 {
    thread_local!(static NEXT: Cell<i32> = const { Cell::new(0) });
    NEXT.set(NEXT.get().wrapping_add(1));
    NEXT.get()
}
/// The very same pixels, not equal ones.
pub fn same(a: Option<&Mat>, b: Option<&Mat>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => a.same_shape(b) && a.row::<u8>(0).as_ptr() == b.row::<u8>(0).as_ptr(),
        (a, b) => a.is_none() && b.is_none(),
    }
}
/// At once, from a few of its pixels, until the sharp one is made.
fn coarse(m: &Mat, w: usize, h: usize) -> Image {
    ops::resize(m, w.max(1) as i32, h.max(1) as i32, ops::NEAREST).map_or_else(|_| Image::default(), |m| to_image(&m))
}
/// Slint's software renderer enlarges by the nearest pixel, Python's scene
/// smoothly: a picture shown larger than it is comes enlarged already.
fn enlarged(m: &Mat, w: f64, h: f64) -> Image {
    let k = (w / m.cols() as f64).max(h / m.rows() as f64);
    let to = |n: usize| (n as f64 * k).round().max(1.0) as i32;
    if k > 1.0 {
        if let Ok(m) = ops::resize(m, to(m.cols()), to(m.rows()), ops::LINEAR) {
            return to_image(&m);
        }
    }
    to_image(m)
}
impl Seen {
    fn key(&self, s: &Side, kind: &str) -> Option<String> {
        let no = self.pictures.get(&s.pid)?.kept[s.reference as usize].as_ref()?.1;
        Some(format!("inspect/{}/{kind}/{no}", s.pid))
    }
    fn picture(&self, i: usize, w: f64, h: f64, zoom: f64, dpr: f64) -> Option<Image> {
        let s = self.sides.get(i)?;
        let m = s.picture.as_ref()?;
        if w < 1.0 || h < 1.0 {
            return None;
        }
        let kind = if s.reference { "reference" } else { "stage" };
        if let Some(p) = cache().request(&self.key(s, kind)?, m, (w / dpr, h / dpr), dpr) {
            let k = (w / m.cols() as f64).min(h / m.rows() as f64) * zoom.max(1.0);
            return p.pixels.map(|p| enlarged(&p, m.cols() as f64 * k, m.rows() as f64 * k));
        }
        let (w, h) = vs_canvas::previews::fit_size(m.cols(), m.rows(), w, h);
        Some(coarse(m, w, h))
    }
    fn crop(&self, i: usize, w: f64, h: f64, dpr: f64) -> Option<Image> {
        const PAD: f64 = 0.35;
        let f = self.faults.get(i)?;
        let s = self.sides.iter().find(|s| s.pid == f.pid)?;
        let m = s.picture.as_ref()?;
        let at = f.at?;
        if w < 1.0 || h < 1.0 {
            return None;
        }
        if let Some(p) = cache().crop(&self.key(s, "crop")?, m, at, (w / dpr, h / dpr), PAD, dpr) {
            return p.pixels.map(|p| enlarged(&p, w, h));     // it covers its frame
        }
        let r = around(at, PAD, m)?;
        let (w, h) = vs_canvas::previews::fit_size(r.cols(), r.rows(), w, h);
        Some(coarse(&r, w, h))
    }
    fn zoom(&self, side: usize, focus: i32, view: (f64, f64)) -> [f64; 3] {
        let still = [1.0, 0.0, 0.0];
        let (Some(s), Some(f)) = (self.sides.get(side), usize::try_from(focus).ok().and_then(|i| self.faults.get(i))) else { return still };
        let (Some(m), Some(at)) = (s.picture.as_ref(), f.at) else { return still };
        if s.pid != f.pid || s.reference || view.0 <= 0.0 || view.1 <= 0.0 {
            return still;
        }
        let drawn = stage::whole((m.cols() as f64, m.rows() as f64), view);
        stage::zoom_to(stage::on_view(at, drawn[2] / m.cols() as f64, drawn), view)
    }
}
/// The box of the picture with `pad` x its longer side round it.
pub fn around(at: Rect, pad: f64, m: &Mat) -> Option<Mat> {
    let p = pad * at[2].max(at[3]);
    let cut = |a: f64, size: f64, most: usize| ((a - p).max(0.0) as usize, ((a + size + p).max(0.0) as usize).min(most));
    let ((x0, x1), (y0, y1)) = (cut(at[0], at[2], m.cols()), cut(at[1], at[3], m.rows()));
    (x1 > x0 && y1 > y0).then(|| m.roi(x0, y0, x1 - x0, y1 - y0))
}
fn colour(hex: &str) -> slint::Color {
    let n = u32::from_str_radix(hex.trim_start_matches('#'), 16).unwrap_or(0x1F6FFF);
    slint::Color::from_rgb_u8((n >> 16) as u8, (n >> 8) as u8, n as u8)
}

impl Board {
    pub fn new(ui: &ui::MainWindow) -> Rc<Board> {
        let b = Rc::new(Board { model: Default::default(), ui: ui.as_weak(), seen: Default::default() });
        let g = ui::Board::get(ui);
        g.set_sides(ModelRc::from(b.seen.borrow().rows.clone()));
        g.on_columns(|n, w, h| stage::best_columns(n.max(0) as usize, w as f64, h as f64, 1.5) as i32);
        g.on_track(|n, w, active, shift| {
            let (one, shift) = stage::track(n.max(0) as usize, w as f64, active.max(0) as usize, shift as f64);
            Track { one: one as f32, shift: shift as f32 }
        });
        g.on_head(|w, h| stage::head(w as f64, h as f64) as f32);
        let dpr = |b: &Board| b.ui.upgrade().map_or(1.0, |u| u.window().scale_factor() as f64).max(0.1);
        let me = Rc::downgrade(&b);
        let ask = move |f: &dyn Fn(&Seen, f64) -> Option<Image>| {
            me.upgrade().and_then(|b| { let k = dpr(&b); let s = b.seen.borrow(); f(&s, k) }).unwrap_or_default()
        };
        let a = ask.clone();
        g.on_picture(move |i, _, w, h, zoom| a(&|s, k| s.picture(i.max(0) as usize, w as f64, h as f64, zoom as f64, k)));
        g.on_crop(move |i, _, w, h| ask(&|s, k| s.crop(i.max(0) as usize, w as f64, h as f64, k)));
        let me = Rc::downgrade(&b);
        g.on_zoom(move |i, focus, w, h| {
            let [s, x, y] = me.upgrade().map_or([1.0, 0.0, 0.0], |b| b.seen.borrow().zoom(i.max(0) as usize, focus, (w as f64, h as f64)));
            Zoom { s: s as f32, x: x as f32, y: y as f32 }
        });
        let me = Rc::downgrade(&b);
        g.on_tag(move |side, i, x, y, w, h| {
            if let Some(b) = me.upgrade() {
                b.tag(side as usize, i as usize, [x, y, w, h].map(f64::from));
            }
        });
        let weak = ui.as_weak();
        g.on_jump(move |i| {
            if let Some(ui) = weak.upgrade() {
                ui::Board::get(&ui).set_focus(i);
            }
        });
        let me = Rc::downgrade(&b);
        cache().on_ready(move |key, _| {
            if let (Some(b), Some(pid)) = (me.upgrade(), key.strip_prefix("inspect/").and_then(|k| k.rsplitn(3, '/').nth(2))) {
                b.sharper(pid);
            }
        });
        b
    }
    /// A sharp picture is there: Slint asks for it again.
    fn sharper(&self, pid: &str) {
        let mut s = self.seen.borrow_mut();
        let Some(p) = s.pictures.get_mut(pid) else { return };
        p.change = next();
        let change = p.change;
        let (rows, at) = (s.rows.clone(), s.sides.iter().position(|x| x.pid == pid));
        let faults: Vec<usize> = s.faults.iter().enumerate().filter(|f| f.1.pid == pid).map(|f| f.0).collect();
        drop(s);
        if let Some((i, mut r)) = at.and_then(|i| Some((i, rows.row_data(i)?))) {
            r.change = change;
            rows.set_row_data(i, r);
        }
        let Some(ui) = self.ui.upgrade() else { return };
        let model = ui::Board::get(&ui).get_faults();
        for i in faults {
            if let Some(mut f) = model.row_data(i) {
                f.change = change;
                model.set_row_data(i, f);
            }
        }
    }
    fn tag(self: &Rc<Self>, side: usize, i: usize, [x, y, w, tag]: Rect) {
        let mut s = self.seen.borrow_mut();
        let of = s.tags.entry(side).or_default();
        if of.len() <= i {
            of.resize(i + 1, None);
        }
        of[i] = Some(([x, y, w, 0.0], (tag, 20.0)));
        if !std::mem::replace(&mut s.arranging, true) {
            let me = Rc::downgrade(self);
            later(0, move || arrange(&me));
        }
    }
    pub fn look(&self, dark: bool) {
        if let Some(ui) = self.ui.upgrade() {
            tokens::fill(&ui::T::get(&ui), dark);
        }
    }
    /// The colours of OK and NG (Settings > Results).
    pub fn colours(&self, ok: &str, ng: &str) {
        if let Some(ui) = self.ui.upgrade() {
            let g = ui::Board::get(&ui);
            g.set_ok_colour(colour(ok));
            g.set_ng_colour(colour(ng));
        }
    }
    /// The window as the model is now.
    pub fn draw(&self) {
        let Some(ui) = self.ui.upgrade() else { return };
        let g = ui::Board::get(&ui);
        let mut m = self.model.lock().unwrap_or_else(|e| e.into_inner());
        if std::mem::take(&mut m.left_reject) {
            g.set_focus(-1);
        }
        let w = &m.words;
        g.set_state(if w.state.is_empty() { "ready" } else { w.state }.into());
        g.set_code(w.board.as_str().into());
        g.set_scanning(w.scanning);
        g.set_active(w.active as i32);
        g.set_title(w.title.as_str().into());
        g.set_subtitle(w.subtitle.as_str().into());
        g.set_next(w.next.as_str().into());
        g.set_button(w.button.as_str().into());
        g.set_key(w.key.into());
        g.set_can_press(w.can_press);
        g.set_expected(Duration::from_millis(if w.expected_ms > 0.0 { w.expected_ms as u64 } else { 2500 }).as_millis() as i64);
        g.set_can_undo(w.can_undo);
        g.set_can_cancel(w.can_cancel);
        g.set_meta(w.meta.as_str().into());
        g.set_ok(m.ok.to_string().into());
        g.set_ng(m.ng.to_string().into());
        g.set_yield(m.yield_text().into());
        let avg = m.average();
        g.set_average(if avg > 0.0 { format!("{avg:.1} s") } else { "-".into() }.into());
        if g.get_last().iter().ne(m.boards.iter().copied()) {
            g.set_last(ModelRc::new(m.boards.iter().copied().collect::<VecModel<bool>>()));
        }
        let mut s = self.seen.borrow_mut();
        if same_sides(&s.sides, &m.sides) && s.faults == m.faults && self.goods_seen(&s, &m) {
            return;
        }
        let same_faults = s.faults == m.faults;
        s.sides.clone_from(&m.sides);
        s.faults.clone_from(&m.faults);
        s.tags.clear();
        let mark = |index: usize, name: &str, value: &str, at: Rect| {
            let [x, y, w, h] = at.map(|v| v as f32);
            Mark { index: index as i32, name: name.into(), value: value.into(), x, y, w, h }
        };
        let Seen { sides, faults, pictures, marks, .. } = &mut *s;
        pictures.retain(|pid, _| sides.iter().any(|x| x.pid == *pid));
        marks.clear();
        let rows: Vec<SideRow> = sides.iter().map(|x| {
            let p = pictures.entry(x.pid.clone()).or_default();
            p.take(x.picture.as_ref(), x.reference);
            p.change = next();
            let goods: VecModel<Mark> = m.goods.iter().filter(|g| g.pid == x.pid).map(|g| mark(0, &g.name, "", g.at)).collect();
            let places = Rc::new(VecModel::from(vec![0; goods.row_count()]));
            marks.push(places.clone());
            let own: VecModel<Mark> = faults.iter().enumerate().filter(|f| f.1.pid == x.pid).filter_map(|(i, f)| Some(mark(i, &f.name, &f.value, f.at?))).collect();
            SideRow {
                pid: x.pid.as_str().into(), name: x.name.as_str().into(), state: x.state.into(), sub: x.sub.as_str().into(),
                pic_w: x.picture.as_ref().map_or(0.0, |m| m.cols() as f32), pic_h: x.picture.as_ref().map_or(0.0, |m| m.rows() as f32),
                reference: x.reference, change: p.change, faults: ModelRc::new(own), goods: ModelRc::new(goods), places: places.into(),
            }
        }).collect();
        let found: Vec<FaultRow> = faults.iter().map(|f| FaultRow {
            name: f.name.as_str().into(), side: f.side.as_str().into(), value: f.value.as_str().into(), limit: f.limit.as_str().into(),
            margin: f.margin as f32, change: pictures.get(&f.pid).map_or(0, |p| p.change),
        }).collect();
        let model = s.rows.clone();
        drop(s);
        drop(m);
        // what changes asks for pictures: nothing is borrowed now
        if !same_faults {
            g.set_focus(-1);
            g.set_faults(ModelRc::new(VecModel::from(found)));
        }
        model.set_vec(rows);
    }
    fn goods_seen(&self, s: &Seen, m: &Model) -> bool {
        let mut old = (0..s.rows.row_count()).filter_map(|i| s.rows.row_data(i)).flat_map(|r| r.goods.iter().map(move |g| (r.pid.clone(), g.name, [g.x, g.y, g.w, g.h])).collect::<Vec<_>>());
        let order = |pid: &str| m.sides.iter().position(|s| s.pid == pid);
        let mut now: Vec<_> = m.goods.iter().collect();
        now.sort_by_key(|g| order(&g.pid));
        now.iter().all(|g| old.next().is_some_and(|o| o.0 == g.pid.as_str() && o.1 == g.name.as_str() && o.2 == g.at.map(|v| v as f32))) && old.next().is_none()
    }
}
fn same_sides(a: &[Side], b: &[Side]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| {
        a.pid == b.pid && a.name == b.name && a.state == b.state && a.sub == b.sub && a.reference == b.reference && same(a.picture.as_ref(), b.picture.as_ref())
    })
}
fn arrange(me: &Weak<Board>) {
    let Some(b) = me.upgrade() else { return };
    let mut s = b.seen.borrow_mut();
    s.arranging = false;
    let mut out = vec![];
    for (side, of) in &s.tags {
        let (boxes, tags): (Vec<Rect>, Vec<(f64, f64)>) = of.iter().flatten().copied().unzip();
        if let Some(m) = s.marks.get(*side).filter(|_| boxes.len() == of.len()) {
            out.push((m.clone(), stage::arrange(&boxes, &tags)));
        }
    }
    drop(s);
    for (m, places) in out {
        for (i, p) in places.into_iter().enumerate().filter(|p| p.0 < m.row_count()) {
            let p = match p {
                Tag::Above => 0,
                Tag::Inside => 1,
                Tag::None => 2,
            };
            if m.row_data(i) != Some(p) {
                m.set_row_data(i, p);
            }
        }
    }
}
