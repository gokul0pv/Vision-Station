//! The canvas without a window (canvas.py): pictures, areas and results in,
//! pointer and keys in, events out. `scene.rs` holds what Qt did underneath,
//! `paint.rs` draws it.
use crate::geom::{p, q_round, rot, round, Rect, P};
use crate::region::*;
use crate::scene::{DragMode, Qt, DRAG_DISTANCE};
use crate::types::*;
use serde_json::Value;
use vs_cv::Mat;

/// One thing a check found, drawn over the picture.
#[derive(Debug, Clone, PartialEq)]
pub struct Graphic {
    pub tool: String,
    pub kind: String,
    pub points: Vec<P>,
    pub status: String,
    /// the check's own outline
    pub region: bool,
}
/// A result's words, for a check whose area is not on the canvas.
#[derive(Debug, Clone, PartialEq)]
pub struct ResultTag {
    pub tool: String,
    pub rect: Rect,
    pub lines: Vec<String>,
    pub status: String,
    pub lift: f64,
    pub floor: (f64, f64),
}
/// Something being drawn now.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Draft {
    Rect(Rect),
    Ellipse(Rect),
    Label(Rect),
    Line(P, P),
}
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ExtraShape {
    pub id: u64,
    pub shape: Shape,
    pub pen: Pen,
    pub z: f64,
}

/// What the comparison with Python looks at besides the public state.
#[doc(hidden)]
pub struct DebugState {
    pub draft: Option<[f64; 4]>,
    pub pending: Vec<P>,
    pub hud: Option<(String, P)>,
    pub line: String,
    pub band: Option<(i64, i64, i64, i64)>,
    pub guides: Vec<P>,
    pub named: Vec<String>,
}

type LineText = Box<dyn Fn(P, P) -> Option<String>>;
type ClassLook = Box<dyn Fn(i64) -> (Rgb, String)>;

pub struct Canvas {
    // what the window sets
    /// the smallest and the largest a result tag is drawn, in screen pixels
    pub tag_min_px: f64,
    pub tag_max_px: f64,
    /// pixel grid at 8x and above
    pub show_grid: bool,
    /// where tools looked; set before `draw_results`
    pub show_search: bool,
    /// only checks that did not pass get a tag; set before `draw_results`
    pub tags_only_failures: bool,
    pub label_policy: LabelPolicy,
    /// said in the middle while there is no picture
    pub placeholder: String,
    /// what the menu and the keys offer
    pub allow_duplicate: bool,
    pub allow_delete: bool,
    /// R / E / P switch to the drawing tools
    pub draw_keys: bool,
    /// the class of a label drawn now
    pub new_class: i64,
    /// a class's colour and name
    pub class_look: ClassLook,
    /// the words beside a line being drawn; its length in pixels without
    pub line_text: Option<LineText>,
    /// the left button pressed twice sends `DoubleClicked` and does nothing else
    pub double_click_opens: bool,
    /// said under the pointer where no area has words of its own (setToolTip)
    pub tooltip: String,
    /// behind the picture
    pub behind: Rgb,
    /// physical pixels per window pixel
    pub dpr: f64,

    pub(crate) events: Vec<Event>,
    pub(crate) img: Option<Mat>,
    /// goes up with every new picture
    pub(crate) picture_no: u64,
    print: Vec<u8>,
    pub(crate) scene_size: Option<(usize, usize)>,
    // Qt's reduced pixmap: its size and its pixels per picture pixel
    pix: (i64, i64),
    pix_scale: f64,
    fitting: bool,
    pub(crate) fitted: bool,
    pub(crate) fit_mode: bool,

    pub(crate) regions: Vec<Region>,
    pub(crate) labels: Vec<Region>,
    pub(crate) extras: Vec<Region>,
    pub(crate) shapes: Vec<ExtraShape>,
    next: u64,
    layer: Layer,
    pub(crate) mode: Mode,
    pub(crate) n_selected: usize,

    pub(crate) graphics: Vec<Graphic>,
    pub(crate) tags: Vec<ResultTag>,
    captions: Vec<(String, Vec<String>)>,

    pub(crate) draft: Option<Draft>,
    draft_origin: P,
    pub(crate) line_label: (String, P),
    pub(crate) pending: Vec<P>,
    pub(crate) ants: f64,
    pub(crate) guides: (Vec<f64>, Vec<f64>),
    pub(crate) hud: Option<(String, P)>,

    pan: Option<P>,
    left_pan: bool,
    pan_from: P,
    space: bool,
    suppress_band: bool,
    moving: bool,
    drag_mods: Mods,
    move_start: Vec<(u64, P)>,

    pub(crate) qt: Qt,
}

impl Default for Canvas {
    fn default() -> Self {
        Canvas::new()
    }
}

fn num(v: &Value) -> f64 {
    v.as_f64().or(v.as_bool().map(|b| b as u8 as f64)).unwrap_or(0.0)
}
fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64() != Some(0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}
/// Python's `params.get(key, default)` as true or false.
fn on(params: &Value, key: &str, default: bool) -> bool {
    params.get(key).map_or(default, |v| truthy(Some(v)))
}
fn point(v: &Value) -> P {
    p(v.get(0).map_or(0.0, num), v.get(1).map_or(0.0, num))
}
fn points(v: Option<&Value>) -> Vec<P> {
    v.and_then(Value::as_array).map(|a| a.iter().map(point).collect()).unwrap_or_default()
}
fn text(v: Option<&Value>) -> String {
    v.and_then(Value::as_str).unwrap_or_default().to_string()
}
fn whole(at: P) -> (i64, i64) {
    (q_round(at.x), q_round(at.y))
}

impl Canvas {
    pub fn new() -> Canvas {
        Canvas {
            tag_min_px: TAG_MIN_SCREEN_PX, tag_max_px: TAG_MAX_SCREEN_PX, show_grid: false, show_search: true,
            tags_only_failures: false, label_policy: LabelPolicy::Smart, placeholder: String::new(), allow_duplicate: true,
            allow_delete: true, draw_keys: false, new_class: 0,
            class_look: Box::new(|i| (rgb("#00A8FF"), i.to_string())), line_text: None, double_click_opens: false, tooltip: String::new(),
            behind: rgb("#07090C"), dpr: 1.0, events: vec![], img: None, picture_no: 0, print: vec![], scene_size: None,
            pix: (0, 0), pix_scale: 1.0, fitting: false, fitted: false, fit_mode: true, regions: vec![], labels: vec![],
            extras: vec![], shapes: vec![], next: 1, layer: Layer::Tools, mode: Mode::Select, n_selected: 0,
            graphics: vec![], tags: vec![], captions: vec![], draft: None, draft_origin: P::default(),
            line_label: Default::default(), pending: vec![], ants: 0.0, guides: Default::default(), hud: None, pan: None,
            left_pan: false, pan_from: P::default(), space: false, suppress_band: false, moving: false,
            drag_mods: Mods::default(), move_start: vec![], qt: Qt::new(),
        }
    }

    /// What happened since the last call, in order.
    pub fn take_events(&mut self) -> Vec<Event> {
        self.grow();
        std::mem::take(&mut self.events)
    }
    pub(crate) fn emit(&mut self, e: Event) {
        let zoomed = matches!(e, Event::ZoomChanged(_));
        self.events.push(e);
        if zoomed {
            // tags keep a readable size at every zoom
            self.apply_captions();
        }
    }
    fn new_uid(&mut self) -> u64 {
        self.next += 1;
        self.next - 1
    }

    // -- the view --------------------------------------------------------
    /// The whole canvas, bands included, in window pixels.
    pub fn resize(&mut self, w: f64, h: f64) {
        self.qt.size = (w as i64, h as i64);
        self.lay_out();
    }
    /// A band kept free round the picture for the display's bars.
    pub fn set_chrome_margins(&mut self, l: i64, t: i64, r: i64, b: i64) {
        if self.qt.margins == Some((l, t, r, b)) {
            return;
        }
        self.qt.margins = Some((l, t, r, b));
        self.lay_out();
        if self.fit_mode && self.img.is_some() {
            self.fit();
        }
    }
    fn lay_out(&mut self) {
        let (l, t, r, b) = self.qt.margins.unwrap_or_default();
        let v = ((self.qt.size.0 - l - r).max(0), (self.qt.size.1 - t - b).max(0));
        if v == (self.qt.vw, self.qt.vh) {
            return;
        }
        (self.qt.vw, self.qt.vh) = v;
        self.view_resized();
        self.pad_scene();
        if self.fit_mode && self.img.is_some() {
            self.fit();
        }
    }
    /// The picture's place in the canvas: left, top, width, height.
    pub fn viewport(&self) -> (i64, i64, i64, i64) {
        let (l, t, ..) = self.qt.margins.unwrap_or_default();
        (l, t, self.qt.vw, self.qt.vh)
    }
    /// Screen pixels per picture pixel.
    pub fn zoom_factor(&self) -> f64 {
        self.qt.k
    }
    /// Fit is a mode: it follows the window's size until the next zoom.
    pub fn fit_mode(&self) -> bool {
        self.fit_mode
    }

    fn fit_zoom(&self, w: f64, h: f64) -> f64 {
        ((self.qt.vw - 4).max(50) as f64 / w).min((self.qt.vh - 4).max(50) as f64 / h)
    }
    fn needed_scale(&self, zoom: f64) -> f64 {
        let need = zoom * self.dpr.max(1.0) * 1.15;
        if need >= 0.7 { 1.0 } else { need.max(1e-3) }
    }
    pub fn image(&self) -> Option<&Mat> {
        self.img.as_ref()
    }
    /// Show a picture. `keep_view`: the same place and zoom if it has the
    /// same size (Fit stays Fit).
    pub fn set_image(&mut self, img: Option<&Mat>, keep_view: bool) {
        let Some(img) = img.filter(|m| !m.is_empty()) else {
            self.img = None;
            self.pix = (0, 0);
            self.picture_no += 1;
            return;
        };
        let (h, w, ch) = (img.rows(), img.cols(), img.channels());
        let resized = self.scene_size != Some((w, h));
        let refit = resized || !keep_view || !self.fitted || self.fit_mode;
        let zoom = if refit { self.fit_zoom(w as f64, h as f64) } else { self.qt.k };
        let want = self.needed_scale(zoom);
        let mut print = vec![];
        for y in (0..h).step_by((h / 9).max(1)) {
            let r = img.row::<u8>(y);
            for x in (0..w).step_by((w / 9).max(1)) {
                print.extend_from_slice(&r[x * ch..(x + 1) * ch]);
            }
        }
        let shown = self.print == print
            && self.img.as_ref().is_some_and(|m| m.row::<u8>(0).as_ptr() == img.row::<u8>(0).as_ptr());
        let same = shown && !resized && (self.pix_scale - want).abs() <= 0.02 * want;
        if !shown {
            self.picture_no += 1;
        }
        self.print = print;
        self.img = Some(img.clone());
        if same {
            if refit && !self.fitting {
                self.fit_once();
            }
            return;
        }
        let part = |v: usize| (round(v as f64 * want) as i64).max(1);
        self.pix = if want < 1.0 { (part(w), part(h)) } else { (w as i64, h as i64) };
        self.pix_scale = if want < 1.0 { self.pix.0 as f64 / w as f64 } else { 1.0 };
        self.scene_size = Some((w, h));
        self.pad_scene();
        if refit {
            self.fit_once();
        }
    }
    fn fit_once(&mut self) {
        self.fitting = true;
        self.fit();
        self.fitting = false;
    }
    // Qt's picture is drawn again at another size when the zoom asks for it;
    // here only its rounded size matters, for the same Fit as in Python.
    fn refresh_detail(&mut self) {
        if self.img.is_none() || self.fitting {
            return;
        }
        let need = self.needed_scale(self.qt.k);
        if need > self.pix_scale * 1.2 || need < self.pix_scale / 2.0 {
            let img = self.img.clone();
            self.set_image(img.as_ref(), true);
        }
    }
    /// The picture and 90 % of the window round it can be scrolled to.
    fn pad_scene(&mut self) {
        let Some((w, h)) = self.scene_size else { return };
        let k = self.qt.k.max(1e-6);
        let mx = 0.9 * self.qt.vw.max(1) as f64 / k;
        let my = 0.9 * self.qt.vh.max(1) as f64 / k;
        self.set_scene_rect(Rect::new(-mx, -my, w as f64 + 2.0 * mx, h as f64 + 2.0 * my));
    }
    /// Before the first picture the scene is as large as everything that has
    /// been on it, and the view lies on its middle.
    fn grow(&mut self) {
        if self.scene_size.is_some() {
            return;
        }
        let long = self.picture_long();
        let mut all: Vec<Rect> = self.regions.iter().chain(&self.labels).chain(&self.extras).map(|r| r.extent(self.qt.k)).collect();
        all.extend(self.tags.iter().map(|t| result_tag(&t.rect, &t.lines, long, t.floor).rect.moved(0.0, -t.lift).grown(2.0, 2.0, 2.0, 2.0)));
        all.extend(self.graphics.iter().map(Graphic::extent));
        let was = Some(self.qt.scene).filter(|r| r.w > 0.0 || r.h > 0.0);
        if let Some(r) = was.into_iter().chain(all).reduce(|a, b| a.united(&b)) {
            self.set_scene_rect(r);
        }
    }
    fn pix_rect(&self) -> Rect {
        let s = 1.0 / self.pix_scale;
        Rect::new(0.0, 0.0, self.pix.0 as f64 * s, self.pix.1 as f64 * s)
    }
    fn zoomed(&mut self) {
        self.emit(Event::ZoomChanged(self.qt.k));
        self.refresh_detail();
    }
    pub fn fit(&mut self) {
        if self.pix.0 == 0 {
            return;
        }
        let r = self.pix_rect();
        self.fit_in_view(r);
        self.pad_scene();
        self.center_on(r.center());
        (self.fitted, self.fit_mode) = (true, true);
        self.zoomed();
    }
    pub fn scale_limits(&self) -> (f64, f64) {
        let Some(m) = &self.img else { return (0.02, 32.0) };
        (80.0 / m.cols().max(m.rows()) as f64, 32.0)
    }
    /// Zoom about the middle of the view, or about a place in the viewport
    /// that stays where it is (the wheel).
    pub fn zoom(&mut self, f: f64, at: Option<P>) {
        let (lo, hi) = self.scale_limits();
        let cur = self.qt.k;
        let f = (lo / cur).max((hi / cur).min(f));
        if (f - 1.0).abs() < 1e-6 {
            return;
        }
        let vp = Rect::new(0.0, 0.0, self.qt.vw as f64, self.qt.vh as f64);
        let mid = self.view_centre();
        let pos = at.filter(|q| vp.contains(*q)).unwrap_or(p(mid.0 as f64, mid.1 as f64));
        let near = whole(pos);
        let s = self.map_to_scene(near);
        let s = p(s.x + (pos.x - near.0 as f64) / cur, s.y + (pos.y - near.1 as f64) / cur);
        self.set_transform(self.qt.m() * f, false);
        self.pad_scene();
        let k = self.qt.k;
        let d = (k * s.x - self.qt.h.val as f64 - pos.x, k * s.y - self.qt.v.val as f64 - pos.y);
        self.scroll_h(self.qt.h.val + round(d.0) as i64);
        self.scroll_v(self.qt.v.val + round(d.1) as i64);
        self.fit_mode = false;
        self.zoomed();
    }
    /// One picture pixel per screen pixel.
    pub fn zoom_100(&mut self) {
        self.fit_mode = false;
        let c = self.map_to_scene(self.view_centre());
        self.set_transform(1.0, true);
        self.pad_scene();
        self.center_on(c);
        self.zoomed();
    }
    pub fn zoom_to_selection(&mut self) {
        let k = self.qt.k;
        let mut all: Option<Rect> = None;
        for id in self.selected_items() {
            if let Some(it) = self.item(id).filter(|i| i.is_box()) {
                let r = it.extent(k);
                all = Some(all.map_or(r, |a| a.united(&r)));
            }
        }
        let Some(r) = all else { return self.fit() };
        self.fit_in_view(r.grown(40.0, 40.0, 40.0, 40.0));
        self.pad_scene();
        self.center_on(r.center());
        self.fit_mode = false;
        self.zoomed();
    }
    /// Show this part of the picture (tool_editor's frame_tool), within the
    /// zoom's limits.
    pub fn show_rect(&mut self, r: Rect) {
        self.fit_in_view(r);
        self.pad_scene();
        self.center_on(r.center());
        let (lo, hi) = self.scale_limits();
        let k = self.qt.k;
        if k > hi || k < lo {
            self.zoom(k.clamp(lo, hi) / k, None);
        }
        (self.fitted, self.fit_mode) = (false, false);       // as in Python the tags keep the size of the last zoom
        self.refresh_detail();
    }
    /// Scroll just enough to show this, with a margin in screen pixels.
    pub fn ensure_visible(&mut self, r: Rect, margin: i64) {
        self.scroll_to(r, margin);
    }
    /// Where a place in the viewport lies on the picture.
    pub fn to_picture(&self, at: P) -> P {
        self.map_to_scene(whole(at))
    }
    /// Where a place on the picture lies in the viewport.
    pub fn from_picture(&self, at: P) -> P {
        let (sx, sy) = self.qt.scroll();
        p(at.x * self.qt.k - sx as f64, at.y * self.qt.k - sy as f64)
    }

    // -- areas -----------------------------------------------------------
    pub fn regions(&self) -> &[Region] {
        &self.regions
    }
    pub fn region(&self, id: &str) -> Option<&Region> {
        self.regions.iter().find(|r| r.tool_id == id)
    }
    /// The checks' areas as the job has them (`id`, `params` with `roi`,
    /// `angle`, `shape`, `points`, `locked`, `enabled`), and how each check
    /// ended (`results["tools"]`).
    pub fn sync_regions(&mut self, tools: &[Value], results: Option<&Value>) {
        let null = Value::Null;
        let params = |t: &'_ Value| t.get("params").cloned().unwrap_or(null.clone());
        let id = |t: &Value| text(t.get("id"));
        let keep: Vec<String> = tools.iter().filter(|t| {
            let q = params(t);
            truthy(q.get("roi")) || text(q.get("shape")) == "polygon" && points(q.get("points")).len() >= 3
        }).map(id).collect();
        let selected = self.selected_ids();
        for u in self.regions.iter().filter(|r| !keep.contains(&r.tool_id)).map(|r| r.uid).collect::<Vec<_>>() {
            self.remove_item(u);
        }
        let status = |tid: &str| results?.get("tools")?.as_array()?.iter().rev()
            .find(|r| r["tool_id"] == tid)?["status"].as_str().map(str::to_string);
        for t in tools {
            let (q, tid) = (params(t), id(t));
            if !truthy(q.get("roi")) {
                continue;
            }
            let roi: [f64; 4] = std::array::from_fn(|i| q["roi"].get(i).map_or(0.0, num));
            let angle = q.get("angle").map_or(0.0, num);
            let shape = text(q.get("shape"));
            let polygon = shape == "polygon";
            let pts = if polygon { points(q.get("points")) } else { vec![] };
            if polygon && pts.len() < 3 {
                continue;
            }
            let place = self.regions.iter().position(|r| r.tool_id == tid);
            match place.map(|i| &mut self.regions[i]).filter(|r| r.is_polygon() == polygon) {
                Some(r) if polygon => if r.points() != pts {
                    (r.pos, r.body) = (P::default(), Body::Poly(pts));
                },
                Some(r) => {
                    let (u, moved) = (r.uid, r.roi().map(|v| v as f64) != roi || (r.angle - angle).abs() > 1e-6);
                    if moved {
                        self.put_roi(u, roi, Some(angle));
                    }
                    if let Some(Body::Box { ellipse, .. }) = self.item_mut(u).map(|r| &mut r.body) {
                        *ellipse = shape == "ellipse";
                    }
                }
                None => {
                    if let Some(u) = place.map(|i| self.regions[i].uid) {
                        self.remove_item(u);
                    }
                    let u = self.new_uid();
                    let r = if polygon { Region::new(u, &tid, Body::Poly(pts), P::default(), 0.0) }
                        else { Region::of_roi(u, &tid, roi, angle, shape == "ellipse") };
                    // a box turned into a polygon keeps its place in the list
                    self.regions.insert(place.filter(|_| polygon).unwrap_or(self.regions.len()), r);
                }
            }
            let (st, enabled) = (status(&tid), on(&q, "enabled", true));
            let r = self.regions.iter_mut().find(|r| r.tool_id == tid).expect("just added");
            if !polygon {
                r.locked = on(&q, "locked", false);
            }
            r.status = st;
            // a check switched off is drawn faded, not hidden
            r.visible = true;
            r.opacity = if enabled { 1.0 } else { 0.35 };
            r.tooltip = if enabled { String::new() } else { format!("{tid} - not run (switched off)") };
        }
        self.select(&selected, true);
        self.apply_captions();
    }

    pub fn labels(&self) -> &[Region] {
        &self.labels
    }
    #[doc(hidden)]
    pub fn debug_state(&self) -> DebugState {
        let r4 = |r: &Rect| [r.x, r.y, r.w, r.h];
        DebugState {
            draft: self.draft.as_ref().map(|d| match d {
                Draft::Rect(r) | Draft::Ellipse(r) | Draft::Label(r) => r4(r),
                Draft::Line(a, b) => [a.x, a.y, b.x, b.y],
            }),
            pending: self.pending.clone(), hud: self.hud.clone(), line: self.line_label.0.clone(), band: self.qt.band,
            guides: self.guides.0.iter().map(|x| p(*x, 0.0)).chain(self.guides.1.iter().map(|y| p(0.0, *y))).collect(),
            named: self.regions.iter().chain(&self.labels).filter(|r| r.visible && self.show_label(r)).map(|r| r.tool_id.clone()).collect(),
        }
    }

    // -- training labels -------------------------------------------------
    pub fn layer(&self) -> Layer {
        self.layer
    }
    pub fn set_layer(&mut self, layer: Layer) {
        self.layer = layer;
        let tools = layer == Layer::Tools;
        for u in self.regions.iter().map(|r| r.uid).collect::<Vec<_>>() {
            self.set_flags(u, tools);
            self.item_mut(u).expect("listed").opacity = if tools { 1.0 } else { 0.25 };
        }
        for u in self.labels.iter().map(|r| r.uid).collect::<Vec<_>>() {
            self.set_flags(u, !tools);
            self.set_visible(u, !tools);
        }
        self.clear_selection();
    }
    /// The labels of the picture: class and box.
    pub fn sync_labels(&mut self, boxes: &[(i64, Roi)]) {
        for u in self.labels.iter().map(|r| r.uid).collect::<Vec<_>>() {
            self.remove_item(u);
        }
        for (i, (cls, roi)) in boxes.iter().enumerate() {
            let (colour, name) = (self.class_look)(*cls);
            let mut r = Region::of_roi(self.new_uid(), &format!("lbl{i}"), roi.map(|v| v as f64), 0.0, false);
            (r.colour, r.text, r.layer, r.cls, r.z) = (Some(colour), Some(name), Layer::Labels, *cls, 5.0);
            self.labels.push(r);
        }
        self.set_layer(self.layer);
    }
    pub fn label_boxes(&self) -> Vec<(i64, Roi)> {
        self.labels.iter().map(|r| (r.cls, r.roi())).collect()
    }
    pub fn selected_label_indices(&self) -> Vec<usize> {
        (0..self.labels.len()).filter(|i| self.labels[*i].selected).collect()
    }

    // -- selection -------------------------------------------------------
    pub fn selected_ids(&mut self) -> Vec<String> {
        self.selected_items().into_iter().filter_map(|u| self.item(u))
            .filter(|r| r.layer == Layer::Tools).map(|r| r.tool_id.clone()).collect()
    }
    pub fn select_ids(&mut self, ids: &[String]) {
        self.select(ids, false);
    }
    /// `silent`: no `SelectionChanged`.
    pub fn select(&mut self, ids: &[String], silent: bool) {
        let was = self.qt.sel_blocked;
        self.qt.sel_blocked |= silent;
        for (u, on) in self.regions.iter().map(|r| (r.uid, ids.contains(&r.tool_id))).collect::<Vec<_>>() {
            self.set_selected(u, on);
        }
        self.qt.sel_blocked = was;
    }
    pub fn select_all(&mut self) {
        for u in self.regions.iter().filter(|r| r.visible && r.selectable).map(|r| r.uid).collect::<Vec<_>>() {
            self.set_selected(u, true);
        }
    }
    pub(crate) fn selection_changed(&mut self) {
        if self.qt.sel_blocked {
            return;
        }
        let ids = self.selected_ids();
        self.n_selected = ids.len();
        self.emit(Event::SelectionChanged(ids));
    }
    pub(crate) fn commit_selection(&mut self) {
        if self.layer == Layer::Labels {
            return self.emit(Event::LabelsEdited);
        }
        for u in self.selected_items() {
            if let Some(r) = self.item(u).filter(|r| r.is_box()) {
                let e = Event::GeometryCommitted(r.tool_id.clone(), r.roi());
                self.emit(e);
            }
        }
    }
    /// Selected, not locked and free to move.
    pub fn editable_selection(&mut self) -> Vec<String> {
        self.editable().into_iter().filter_map(|u| self.item(u)).map(|r| r.tool_id.clone()).collect()
    }
    fn editable(&mut self) -> Vec<u64> {
        self.selected_items().into_iter().filter(|u| self.item(*u)
            .is_some_and(|r| r.is_box() && r.layer == Layer::Tools && !r.locked && r.movable)).collect()
    }

    // -- moving ----------------------------------------------------------
    pub(crate) fn begin_move(&mut self, mods: Mods) {
        self.moving = true;
        self.drag_mods = mods;
        self.move_start = self.selected_items().into_iter().filter_map(|u| self.item(u).map(|r| (u, r.pos))).collect();
    }
    pub(crate) fn end_move(&mut self) {
        self.moving = false;
        self.move_start.clear();
        self.hud = None;
    }
    /// Python's set_roi goes through Qt's setPos: during a drag, or after one
    /// that no release ended, the place is held or snapped as a dragged one.
    fn put_roi(&mut self, u: u64, roi: [f64; 4], angle: Option<f64>) {
        self.set_pos(u, p(roi[0], roi[1]));
        let Some(it) = self.item_mut(u) else { return };
        let at = it.pos;
        it.set_roi([at.x, at.y, roi[2], roi[3]], angle);
    }
    /// Where a dragged area may go: Shift holds it to one axis, near lines
    /// draw it (Ctrl: not), a locked one stays.
    pub(crate) fn constrain_move(&mut self, u: u64, mut v: P, seen: P) -> P {
        let Some(it) = self.item(u).filter(|_| self.moving) else { return v };
        if it.locked {
            return it.pos;
        }
        let mods = self.qt.held | self.drag_mods;
        if let Some((_, s)) = self.move_start.iter().find(|m| m.0 == u).filter(|_| mods.shift) {
            v = if (v.x - s.x).abs() >= (v.y - s.y).abs() { p(v.x, s.y) } else { p(s.x, v.y) };
        }
        if mods.ctrl || self.move_start.len() > 1 {
            self.clear_guides();
            return p(round(v.x), round(v.y));
        }
        self.snap_position(u, v, seen)
    }
    // Python measures the scene, which reaches beyond the picture: its "right
    // edge" and "middle" are not the picture's.
    fn snap_lines(&self, but: u64) -> (Vec<f64>, Vec<f64>) {
        let (w, h) = (self.qt.scene.w, self.qt.scene.h);
        let (mut xs, mut ys) = (vec![0.0, w, w / 2.0], vec![0.0, h, h / 2.0]);
        for o in self.regions.iter().filter(|o| o.uid != but && o.visible) {
            let b = o.bounds();
            xs.extend([b.left(), b.right(), b.center().x]);
            ys.extend([b.top(), b.bottom(), b.center().y]);
        }
        (xs, ys)
    }
    fn snap_reach(&self) -> f64 {
        SNAP / self.qt.k.max(0.02)
    }
    fn snap_value(&self, v: f64, lines: &[f64]) -> Option<f64> {
        let best = lines.iter().map(|c| ((c - v).abs(), *c)).min_by(|a, b| a.partial_cmp(b).expect("a number"))?;
        (best.0 < self.snap_reach()).then_some(best.1)
    }
    fn snap_position(&mut self, u: u64, to: P, seen: P) -> P {
        let Some(it) = self.item(u) else { return to };
        let off = to - it.pos + seen;
        let b = it.bounds().moved(off.x, off.y);
        let (xs, ys) = self.snap_lines(u);
        let reach = self.snap_reach();
        let near = |mine: [f64; 3], lines: &[f64]| {
            mine.iter().flat_map(|m| lines.iter().map(move |c| ((m - c).abs(), c - m, *c)))
                .min_by(|a, b| a.partial_cmp(b).expect("a number")).filter(|b| b.0 < reach)
        };
        let gx = near([b.left(), b.right(), b.center().x], &xs);
        let gy = near([b.top(), b.bottom(), b.center().y], &ys);
        self.guides = (gx.iter().map(|g| g.2).collect(), gy.iter().map(|g| g.2).collect());
        p(round(to.x + gx.map_or(0.0, |g| g.1)), round(to.y + gy.map_or(0.0, |g| g.1)))
    }
    pub(crate) fn clear_guides(&mut self) {
        self.guides = Default::default();
    }
    /// The resize of a box, from the grip held to the pointer.
    pub(crate) fn resize_to(&mut self, u: u64, at: P, mods: Mods) {
        let Some(it) = self.item(u) else { return };
        let (d, round_) = (it.drag.clone(), it.is_ellipse());
        let Some(g) = d.grab else { return };
        let (w0, h0) = (d.origin.w, d.origin.h);
        let (horiz, vert) = (g.horizontal(), g.vertical());
        let corner = horiz && vert;
        if round_ || mods.alt {
            let v = rot(at - d.centre0, -d.origin_angle);
            let mut hw = if horiz { v.x.abs().max(1.0) } else { w0 / 2.0 };
            let mut hh = if vert { v.y.abs().max(1.0) } else { h0 / 2.0 };
            if mods.shift {
                if round_ {
                    hw = if matches!(g, Grip::ML | Grip::MR) { hw } else { hh }.max(1.0);
                    hh = hw;
                } else if corner {
                    let k = (hw / (w0 / 2.0).max(1.0)).max(hh / (h0 / 2.0).max(1.0));
                    (hw, hh) = (k * w0 / 2.0, k * h0 / 2.0);
                }
            }
            self.item_mut(u).expect("held").apply_box(d.centre0, 2.0 * hw, 2.0 * hh);
            return;
        }
        let v = rot(at - d.anchor, -d.origin_angle);
        let (mut ux, mut uy) = (v.x, v.y);
        if mods.shift && corner {
            let k = (ux.abs() / w0.max(1.0)).max(uy.abs() / h0.max(1.0));
            let sign = |u: f64, plus: bool| if u != 0.0 { u } else if plus { 1.0 } else { -1.0 };
            ux = (k * w0).copysign(sign(ux, matches!(g, Grip::TR | Grip::BR)));
            uy = (k * h0).copysign(sign(uy, matches!(g, Grip::BL | Grip::BR)));
        }
        let (mut x0, mut x1) = if horiz { (ux.min(0.0), ux.max(0.0)) } else { (-w0 / 2.0, w0 / 2.0) };
        let (mut y0, mut y1) = if vert { (uy.min(0.0), uy.max(0.0)) } else { (-h0 / 2.0, h0 / 2.0) };
        if d.origin_angle.rem_euclid(360.0).abs() < 1e-6 && !mods.ctrl {
            let (ax, ay) = (d.anchor.x, d.anchor.y);
            let (xs, ys) = self.snap_lines(u);
            let sx = if horiz { self.snap_value(ax + if ux >= 0.0 { x1 } else { x0 }, &xs) } else { None };
            let sy = if vert { self.snap_value(ay + if uy >= 0.0 { y1 } else { y0 }, &ys) } else { None };
            if !(mods.shift && corner) {
                if let Some(s) = sx {
                    *if ux >= 0.0 { &mut x1 } else { &mut x0 } = s - ax;
                }
                if let Some(s) = sy {
                    *if uy >= 0.0 { &mut y1 } else { &mut y0 } = s - ay;
                }
            }
            self.guides = (sx.into_iter().collect(), sy.into_iter().collect());
        }
        let c = rot(p((x0 + x1) / 2.0, (y0 + y1) / 2.0), d.origin_angle);
        self.item_mut(u).expect("held").apply_box(d.anchor + c, x1 - x0, y1 - y0);
    }

    // -- arranging -------------------------------------------------------
    /// align_left | align_hcenter | align_right | align_top | align_vcenter |
    /// align_bottom | distribute_h | distribute_v | match_width | match_height.
    /// The ids changed.
    pub fn arrange(&mut self, op: &str) -> Vec<String> {
        let items = self.editable();
        if items.is_empty() {
            return vec![];
        }
        let boxes = |c: &Canvas, f: fn(&Region) -> Rect| -> Vec<Rect> { items.iter().filter_map(|u| c.item(*u)).map(f).collect() };
        let bounds = boxes(self, Region::bounds);
        let all = if items.len() == 1 {
            Rect::new(0.0, 0.0, self.qt.scene.w, self.qt.scene.h)
        } else {
            bounds[1..].iter().fold(bounds[0], |a, b| a.united(b))
        };
        self.emit(Event::EditBegan(op.replace('_', " ")));
        let mut moves: Vec<(usize, f64, f64)> = vec![];
        if op.starts_with("align_") {
            for (i, b) in bounds.iter().enumerate() {
                moves.push(match op {
                    "align_left" => (i, all.left() - b.left(), 0.0),
                    "align_right" => (i, all.right() - b.right(), 0.0),
                    "align_hcenter" => (i, all.center().x - b.center().x, 0.0),
                    "align_top" => (i, 0.0, all.top() - b.top()),
                    "align_bottom" => (i, 0.0, all.bottom() - b.bottom()),
                    _ => (i, 0.0, all.center().y - b.center().y),
                });
            }
        } else if op.starts_with("distribute_") && items.len() >= 3 {
            let horiz = op == "distribute_h";
            let key = |i: usize| if horiz { bounds[i].center().x } else { bounds[i].center().y };
            let mut order: Vec<usize> = (0..items.len()).collect();
            order.sort_by(|a, b| key(*a).total_cmp(&key(*b)));
            let (a, z) = (key(order[0]), key(order[order.len() - 1]));
            let step = (z - a) / (order.len() - 1) as f64;
            for (n, i) in order.into_iter().enumerate() {
                let d = a + n as f64 * step - key(i);
                moves.push(if horiz { (i, d, 0.0) } else { (i, 0.0, d) });
            }
        } else if op.starts_with("match_") && items.len() >= 2 {
            let wide = op == "match_width";
            let sizes = boxes(self, Region::local_rect);
            let most = sizes.iter().map(|r| if wide { r.w } else { r.h }).fold(0.0, f64::max);
            for (u, r) in items.iter().zip(&sizes) {
                let it = self.item_mut(*u).expect("selected");
                let (c, from) = (it.local_to_scene(r.center()), it.pos);
                it.apply_box(c, if wide { most } else { r.w }, if wide { r.h } else { most });
                let to = std::mem::replace(&mut it.pos, from);
                // Python turns the new size about its new middle only after this
                let (it, old) = (self.item(*u).expect("selected"), r.center());
                let d = old - it.local_rect().center();
                let seen = d - rot(d, it.angle);
                self.set_pos_seen(*u, to, seen);
            }
        }
        for (i, dx, dy) in moves {
            let q = self.item(items[i]).expect("selected").pos;
            self.set_pos(items[i], p(round(q.x + dx), round(q.y + dy)));
        }
        let mut changed = vec![];
        for u in items {
            let (id, roi) = self.item(u).map(|r| (r.tool_id.clone(), r.roi())).expect("selected");
            self.emit(Event::GeometryCommitted(id.clone(), roi));
            self.emit(Event::LiveGeometry(id.clone(), roi));
            changed.push(id);
        }
        self.emit(Event::Arranged(op.into()));
        changed
    }
    /// Turn the selected areas by `deg`, or to it.
    pub fn rotate_selection(&mut self, deg: f64, absolute: bool) -> Vec<String> {
        let items = self.editable();
        if items.is_empty() {
            return vec![];
        }
        self.emit(Event::EditBegan("rotate region".into()));
        let mut out = vec![];
        for u in items {
            let it = self.item_mut(u).expect("selected");
            it.angle = (if absolute { deg } else { it.angle + deg }).rem_euclid(360.0) + 0.0;
            let (id, a) = (it.tool_id.clone(), it.angle);
            self.emit(Event::AngleChanged(id.clone(), a));
            out.push(id);
        }
        self.emit(Event::Arranged("rotate".into()));
        out
    }
    /// An area is being turned with the mouse: `AngleChanged` is not final yet.
    pub fn turning(&self) -> bool {
        self.regions.iter().any(|r| r.drag.rotating)
    }
    /// Whether the checks' areas can be selected and dragged: not on a picture
    /// they are only shown on. Until the next `set_mode`.
    pub fn set_regions_free(&mut self, free: bool) {
        for u in self.regions.iter().map(|r| r.uid).collect::<Vec<_>>() {
            self.set_flags(u, free);
        }
    }
    pub fn set_locked(&mut self, ids: &[String], locked: bool) {
        for id in ids {
            let r = self.regions.iter_mut().find(|r| r.tool_id == *id);
            if let Some(r) = r.filter(|r| r.is_box() && r.locked != locked) {
                r.locked = locked;
                self.emit(Event::LockChanged(id.clone(), locked));
            }
        }
    }
    /// Exact place, size and angle for one area (the display's number fields).
    pub fn set_geometry(&mut self, id: &str, roi: Roi, angle: f64) {
        let Some(it) = self.region(id).filter(|r| r.is_box() && !r.locked) else { return };
        let (u, old, was) = (it.uid, it.roi(), it.signed_angle());
        if roi == old && (angle - was).abs() < 1e-6 {
            return;
        }
        self.emit(Event::EditBegan("resize region".into()));
        if roi != old {
            self.put_roi(u, roi.map(|v| v as f64), None);
            let now = self.item(u).expect("listed").roi();
            self.emit(Event::LiveGeometry(id.into(), now));
            self.emit(Event::GeometryCommitted(id.into(), now));
        }
        if (angle - was).abs() > 1e-6 {
            let it = self.item_mut(u).expect("listed");
            it.angle = angle.rem_euclid(360.0) + 0.0;
            let a = it.angle;
            self.emit(Event::AngleChanged(id.into(), a));
        }
    }

    // -- results ---------------------------------------------------------
    /// What each check found: the tools of a result, as the engine gives
    /// them (`tool_id`, `status`, `graphics`, `caption`).
    pub fn draw_results(&mut self, tools: &[Value]) {
        (self.graphics, self.tags, self.captions) = Default::default();
        for t in tools {
            let (tid, status) = (text(t.get("tool_id")), text(t.get("status")));
            let gs = t.get("graphics").and_then(Value::as_array).map_or(&[][..], |a| a);
            let outline = |g: &Value| g.get("role").and_then(Value::as_str) == Some("region");
            for g in gs {
                let g = Graphic { tool: tid.clone(), kind: text(g.get("kind")), points: points(g.get("points")), status: text(g.get("status")), region: outline(g) };
                if !g.points.is_empty() && (g.status != "search" || self.show_search) {
                    self.graphics.push(g);
                }
            }
            let lines: Vec<String> = t.get("caption").and_then(Value::as_array).map(|a| a.iter()
                .map(|l| l.as_str().map_or_else(|| l.to_string(), str::to_string)).collect()).unwrap_or_default();
            if lines.is_empty() || self.tags_only_failures && status == "pass" || self.label_policy == LabelPolicy::None {
                continue;
            }
            match self.captions.iter_mut().find(|c| c.0 == tid) {
                Some(c) => c.1 = lines.clone(),
                None => self.captions.push((tid.clone(), lines.clone())),
            }
            let pts = match gs.iter().find(|g| outline(g)) {
                Some(g) => points(g.get("points")),
                None => gs.iter().filter(|g| text(g.get("status")) != "search").flat_map(|g| points(g.get("points"))).collect(),
            };
            if !pts.is_empty() {
                self.tags.push(ResultTag { tool: tid, rect: Rect::around(&pts), lines, status, lift: 0.0, floor: (0.0, 0.0) });
            }
        }
        self.apply_captions();
    }
    /// How many lines, outlines and words of results there are.
    pub fn drawn_results(&self) -> usize {
        self.graphics.len() + self.tags.len()
    }
    pub(crate) fn picture_long(&self) -> f64 {
        self.scene_size.map_or(1000.0, |(w, h)| w.max(h) as f64)
    }
    /// Every check's words on its box; those on the same corner stack upward.
    fn apply_captions(&mut self) {
        let long = self.picture_long();
        let k = self.qt.k.max(1e-6);
        let floor = (self.tag_min_px / k, self.tag_max_px.max(self.tag_min_px) / k);
        for r in &mut self.regions {
            r.caption = self.captions.iter().find(|c| c.0 == r.tool_id)
                .map(|c| Caption { lines: c.1.clone(), long });
        }
        let mut placed: Vec<(f64, f64, f64)> = vec![];
        for (tid, lines) in &self.captions {
            let region = self.regions.iter_mut().find(|r| r.tool_id == *tid && r.visible);
            // the last of several results with one name carries the words
            let tag = self.tags.iter_mut().rev().find(|t| t.tool == *tid);
            let (r, lift, own) = match (region, tag) {
                (Some(r), _) => (r.bounds(), &mut r.lift, &mut r.floor),
                (None, Some(t)) => (t.rect, &mut t.lift, &mut t.floor),
                _ => continue,
            };
            *own = floor;
            let th = result_tag_height(r.h, long, floor);
            let h = th * lines.len() as f64;
            let mut top = r.top() - h;
            for _ in 0..8 {
                let hit = placed.iter().filter(|q| (q.0 - r.left()).abs() < th && top < q.1 + q.2 && q.1 < top + h)
                    .map(|q| q.1).fold(f64::INFINITY, f64::min);
                if hit.is_infinite() {
                    break;
                }
                top = hit - h;
            }
            placed.push((r.left(), top, h));
            *lift = (r.top() - h) - top;
        }
    }
    /// Every result tag as it is drawn, before its area's turn: whose, where
    /// on the picture, and its words.
    pub fn result_tags(&self) -> Vec<(String, Rect, Vec<String>)> {
        let long = self.picture_long();
        let on = self.regions.iter().filter(|r| r.visible).filter_map(|r| {
            let c = r.caption.as_ref()?;
            let t = result_tag(&r.local_rect(), &c.lines, c.long, r.floor).rect;
            Some((r.tool_id.clone(), t.moved(r.pos.x, r.pos.y - r.lift), c.lines.clone()))
        });
        let free = self.tags.iter().filter(|t| self.region(&t.tool).is_none())
            .map(|t| (t.tool.clone(), result_tag(&t.rect, &t.lines, long, t.floor).rect.moved(0.0, -t.lift), t.lines.clone()));
        on.chain(free).collect()
    }
    pub(crate) fn show_label(&self, r: &Region) -> bool {
        let bad = matches!(r.status.as_deref(), Some("fail" | "error" | "warn"));
        match self.label_policy {
            LabelPolicy::All => true,
            _ if r.selected && self.n_selected > MANY_SELECTED => bad,
            LabelPolicy::None => r.selected,
            LabelPolicy::Smart => r.selected || r.layer == Layer::Labels || bad,
        }
    }

    // -- a window's own graphics -----------------------------------------
    /// A box that can be moved, resized, turned and clicked; its id.
    pub fn add_box(&mut self, b: ExtraBox) -> u64 {
        let id = self.new_uid();
        self.extras.push(Region::new(id, "", Body::Extra(b), P::default(), 0.0));
        id
    }
    pub fn extra_box(&self, id: u64) -> Option<&ExtraBox> {
        self.extras.iter().find(|r| r.uid == id).and_then(|r| if let Body::Extra(b) = &r.body { Some(b) } else { None })
    }
    /// To change its look, place or words.
    pub fn extra_box_mut(&mut self, id: u64) -> Option<&mut ExtraBox> {
        self.extras.iter_mut().find(|r| r.uid == id).and_then(|r| if let Body::Extra(b) = &mut r.body { Some(b) } else { None })
    }
    /// A line or outline that takes no clicks; its id. Areas lie at 0, results
    /// at 20, guides at 50.
    pub fn add_shape(&mut self, shape: Shape, pen: Pen, z: f64) -> u64 {
        let id = self.new_uid();
        self.shapes.push(ExtraShape { id, shape, pen, z });
        id
    }
    /// The lines and outlines that lie on the picture now.
    pub fn shapes(&self) -> impl Iterator<Item = &Shape> {
        self.shapes.iter().map(|s| &s.shape)
    }
    pub fn remove_extra(&mut self, id: u64) {
        self.shapes.retain(|s| s.id != id);
        if self.extras.iter().any(|r| r.uid == id) {
            self.remove_item(id);
        }
    }

    // -- drawing ---------------------------------------------------------
    pub fn mode(&self) -> Mode {
        self.mode
    }
    pub fn set_mode(&mut self, mode: Mode) {
        if mode != self.mode {
            self.cancel_draw();
        }
        self.mode = mode;
        let tools = self.layer == Layer::Tools;
        for r in &mut self.regions {
            r.movable = tools && !mode.is_draw();
        }
        let (d, c) = match mode {
            m if m.is_draw() => (DragMode::None, Cursor::Cross),
            Mode::Hand => (DragMode::Hand, Cursor::OpenHand),
            _ => (DragMode::Band, Cursor::Arrow),
        };
        self.set_drag_mode(d);
        self.qt.cursor = c;
    }
    pub fn cancel_draw(&mut self) {
        self.pending.clear();
        self.draft = None;
        self.line_label = Default::default();
    }
    /// A polygon is being traced.
    pub fn tracing(&self) -> bool {
        !self.pending.is_empty()
    }
    /// How many of its points are placed.
    pub fn traced_points(&self) -> usize {
        self.pending.len()
    }
    /// Takes back the last point.
    pub fn undo_last_point(&mut self) -> bool {
        self.pending.pop().is_some()
    }
    /// Something is being drawn: call `march` every 60 ms, its dashes run.
    pub fn drawing(&self) -> bool {
        self.draft.is_some() || self.tracing()
    }
    pub fn march(&mut self) {
        if self.drawing() {
            self.ants = (self.ants - 1.0).rem_euclid(64.0);
        }
    }
    fn finish_polygon(&mut self) {
        let pts = std::mem::take(&mut self.pending);
        self.cancel_draw();
        if pts.len() >= 3 {
            self.emit(Event::ShapeDrawn(Drawn::Polygon(pts)));
        }
    }
    fn draw_press(&mut self, at: P, button: Button) -> bool {
        let q = self.to_picture(at);
        if self.mode == Mode::DrawPolygon {
            if button == Button::Right {
                self.finish_polygon();
            } else {
                self.pending.push(q);
            }
            return true;
        }
        if button != Button::Left {
            return false;
        }
        self.draft_origin = q;
        let r = Rect::between(q, q);
        self.draft = Some(match self.mode {
            Mode::DrawLine => Draft::Line(q, q),
            Mode::DrawEllipse => Draft::Ellipse(r),
            _ => Draft::Rect(r),
        });
        self.line_label = Default::default();
        true
    }
    fn line_end(&self, at: P, mods: Mods) -> P {
        let (q, o) = (self.to_picture(at), self.draft_origin);
        if !mods.shift {
            return q;
        }
        let d = q - o;
        let eighth = std::f64::consts::FRAC_PI_4;
        let (s, c) = (round(d.y.atan2(d.x) / eighth) * eighth).sin_cos();
        p(o.x + d.x.hypot(d.y) * c, o.y + d.x.hypot(d.y) * s)
    }

    // -- the pointer (places in the viewport, window pixels) -------------
    /// `buttons`: all held now, this one included.
    pub fn press(&mut self, at: P, button: Button, buttons: &[Button], mods: Mods) {
        self.qt.held = mods;
        if self.mode.is_draw() && self.draw_press(at, button) {
            return;
        }
        if button == Button::Middle {
            self.pan = Some(at);
            self.qt.cursor = Cursor::ClosedHand;
            return;
        }
        let q = self.to_picture(at);
        let (left, select, k) = (button == Button::Left, self.mode == Mode::Select, self.qt.k);
        // Shift on an area adds it: the marquee must not follow this press
        if left && select && self.layer == Layer::Tools && mods.shift
            && self.regions.iter().any(|r| r.extent(k).contains(q)) {
            self.suppress_band = true;
            self.set_drag_mode(DragMode::None);
        }
        if self.layer == Layer::Labels && select && left && !self.space
            && !self.labels.iter().any(|r| r.selected && r.extent(k).contains(q)) {
            self.draft_origin = q;
            self.draft = Some(Draft::Label(Rect::between(q, q)));
            return;
        }
        // on the picture itself the pointer is the hand
        if left && select && !self.space && !mods.shift && !mods.ctrl && self.items_at(whole(at)).is_empty() {
            self.left_pan = true;
            self.pan = Some(at);
            self.pan_from = at;
            self.qt.cursor = Cursor::ClosedHand;
            return;
        }
        self.view_press(at, button, buttons, mods);
    }
    pub fn double_click(&mut self, at: P, button: Button, buttons: &[Button], mods: Mods) {
        self.qt.held = mods;
        if self.double_click_opens && button == Button::Left {
            return self.emit(Event::DoubleClicked);
        }
        self.view_double(at, button, buttons, mods);
    }
    /// `buttons`: those held.
    pub fn moved(&mut self, at: P, buttons: &[Button], mods: Mods) {
        self.qt.held = mods;
        if self.draft.is_some() {
            let o = self.draft_origin;
            if self.mode == Mode::DrawLine {
                let q = self.line_end(at, mods);
                self.draft = Some(Draft::Line(o, q));
                let words = self.line_text.as_ref().and_then(|f| f(o, q))
                    .unwrap_or_else(|| format!("{:.1} px", (q.x - o.x).hypot(q.y - o.y)));
                self.line_label = (words, p(q.x + 8.0 / self.qt.k.max(1e-6), q.y));
                return;
            }
            let now = Rect::between(o, self.to_picture(at));
            if let Some(Draft::Rect(r) | Draft::Ellipse(r) | Draft::Label(r)) = &mut self.draft {
                *r = now;
            }
            return;
        }
        if let Some(from) = self.pan {
            let d = at - from;
            self.pan = Some(at);
            self.scroll_h((self.qt.h.val as f64 - d.x) as i64);
            self.scroll_v((self.qt.v.val as f64 - d.y) as i64);
            return;
        }
        let info = self.pixel_at(self.to_picture(at));
        self.emit(Event::PixelInfo(info.clone()));
        if let Some(i) = info {
            self.emit(Event::StatusText(format!("X {}  Y {}     {}     Zoom {:.0}%", i.x, i.y, i.value, self.qt.k * 100.0)));
        }
        self.view_move(at, buttons, mods);
    }
    /// `buttons`: those still held.
    pub fn release(&mut self, at: P, button: Button, buttons: &[Button], mods: Mods) {
        self.qt.held = mods;
        let cut = |r: Rect| [r.x as i64, r.y as i64, r.w as i64, r.h as i64];
        match (self.draft.clone(), self.mode) {
            (Some(Draft::Line(o, _)), _) => {
                let q = self.line_end(at, mods);
                self.cancel_draw();
                if (q.x - o.x).hypot(q.y - o.y) > 3.0 {
                    self.emit(Event::ShapeDrawn(Drawn::Line(o, q)));
                }
                return;
            }
            (Some(Draft::Rect(r) | Draft::Ellipse(r)), m) => {
                self.draft = None;
                if r.w > 5.0 && r.h > 5.0 {
                    self.emit(Event::ShapeDrawn(if m == Mode::DrawEllipse { Drawn::Ellipse(cut(r)) } else { Drawn::Rect(cut(r)) }));
                }
                return;
            }
            _ => {}
        }
        if self.suppress_band {
            self.suppress_band = false;
            self.view_release(at, button, buttons, mods);
            self.set_drag_mode(DragMode::Band);
            return self.clear_guides();
        }
        if let Some(Draft::Label(r)) = self.draft.take() {
            if r.w > 4.0 && r.h > 4.0 {
                self.emit(Event::LabelAdded(self.new_class, cut(r)));
            } else {
                self.clear_selection();
            }
            return;
        }
        if button == Button::Middle {
            self.pan = None;
            return self.rest_cursor();
        }
        if button == Button::Left && self.left_pan {
            self.left_pan = false;
            self.pan = None;
            let d = at - self.pan_from;
            if d.x.abs() + d.y.abs() < DRAG_DISTANCE as f64 {
                self.clear_selection();
            }
            return self.rest_cursor();
        }
        self.view_release(at, button, buttons, mods);
        self.clear_guides();
    }
    fn rest_cursor(&mut self) {
        self.qt.cursor = if self.mode.is_draw() {
            Cursor::Cross
        } else if self.mode == Mode::Hand || self.space {
            Cursor::OpenHand
        } else {
            Cursor::Arrow
        };
    }
    /// The pointer left the canvas.
    pub fn left(&mut self) {
        self.view_left();
    }
    /// One notch is 120; a touchpad sends less.
    pub fn wheel(&mut self, delta: f64, at: P, mods: Mods) {
        self.qt.held = mods;
        if delta != 0.0 {
            self.zoom(1.16f64.powf((delta / 120.0).clamp(-4.0, 4.0)), Some(at));
        }
    }
    pub fn cursor(&self) -> Cursor {
        self.qt.cursor
    }
    /// The hint for what is under this place.
    pub fn tooltip_at(&self, at: P) -> String {
        self.items_at(whole(at)).into_iter().filter_map(|u| self.item(u))
            .map(|r| if let Body::Extra(b) = &r.body { b.tooltip.clone() } else { r.tooltip.clone() })
            .find(|t| !t.is_empty()).unwrap_or_else(|| self.tooltip.clone())
    }
    pub fn pixel_at(&self, at: P) -> Option<Pixel> {
        let m = self.img.as_ref()?;
        let (x, y) = (at.x.floor() as i64, at.y.floor() as i64);
        if x < 0 || y < 0 || x >= m.cols() as i64 || y >= m.rows() as i64 {
            return None;
        }
        let n = m.channels();
        let v = &m.row::<u8>(y as usize)[x as usize * n..][..n];
        let value = if n >= 3 { format!("R {}  G {}  B {}", v[2], v[1], v[0]) } else { v[0].to_string() };
        Some(Pixel { x, y, value })
    }

    // -- keys ------------------------------------------------------------
    /// Shift, Ctrl or Alt went down or up by itself.
    pub fn set_modifiers(&mut self, mods: Mods) {
        self.qt.held = mods;
    }
    /// True: the canvas used it; false: it is the window's.
    pub fn key_press(&mut self, key: Key, mods: Mods) -> bool {
        self.qt.held = mods;
        let tools = self.layer == Layer::Tools;
        if key == Key::Space && !self.space {
            self.space = true;
            self.set_drag_mode(DragMode::Hand);
            self.qt.cursor = Cursor::OpenHand;
            return true;
        }
        let step = if mods.shift { 10.0 } else { 1.0 };
        let by = match key {
            Key::Left => Some(p(-step, 0.0)),
            Key::Right => Some(p(step, 0.0)),
            Key::Up => Some(p(0.0, -step)),
            Key::Down => Some(p(0.0, step)),
            _ => None,
        };
        if let Some(d) = by {
            if tools && !self.selected_ids().is_empty() {
                self.emit(Event::EditBegan("nudge region".into()));
            }
            let mut any = false;
            for u in self.selected_items() {
                let Some(r) = self.item(u).filter(|r| r.is_box() && !r.locked && r.movable) else { continue };
                self.set_pos(u, r.pos + d);
                let r = self.item(u).expect("selected");
                if r.layer == Layer::Tools {
                    let e = Event::LiveGeometry(r.tool_id.clone(), r.roi());
                    self.emit(e);
                }
                any = true;
            }
            if any {
                self.commit_selection();
                return true;
            }
        }
        match key {
            Key::Char('Z') if mods.ctrl && self.tracing() => return self.undo_last_point(),
            Key::Return if self.tracing() => {
                self.finish_polygon();
                return true;
            }
            Key::Escape => {
                if self.drawing() {
                    self.cancel_draw();
                } else {
                    self.clear_selection();
                    self.emit(Event::Escaped);
                }
                return true;
            }
            Key::Delete | Key::Backspace => {
                if !tools {
                    for u in self.labels.iter().filter(|r| r.selected).map(|r| r.uid).collect::<Vec<_>>() {
                        self.remove_item(u);
                    }
                    self.emit(Event::LabelsEdited);
                    return true;
                }
                let ids = self.selected_ids();
                if ids.is_empty() || self.allow_delete {
                    self.emit(if ids.is_empty() { Event::DeleteNothing } else { Event::DeleteRequested(ids) });
                    return true;
                }
            }
            _ => {}
        }
        if let (Key::Char(c), true) = (key, mods.ctrl && tools) {
            match c {
                'A' => self.select_all(),
                'D' => {
                    let ids = self.selected_ids();
                    if !ids.is_empty() && self.allow_duplicate {
                        self.emit(Event::DuplicateRequested(ids));
                    }
                }
                '0' => self.fit(),
                '1' => self.zoom_100(),
                '2' => self.zoom_to_selection(),
                '=' | '+' => self.zoom(1.25, None),
                '-' => self.zoom(0.8, None),
                _ => {}
            }
            if "AD012=+-".contains(c) {
                return true;
            }
        }
        if let (Key::Char(c @ ('[' | ']')), true) = (key, tools) {
            let step = if mods.shift { 15.0 } else { 1.0 };
            self.rotate_selection(if c == '[' { -step } else { step }, false);
            return true;
        }
        if !mods.ctrl {
            let to = match key {
                Key::Char('V' | 'H') => Some(Mode::Select),
                Key::Char('R') if self.draw_keys => Some(Mode::DrawRect),
                Key::Char('E') if self.draw_keys => Some(Mode::DrawEllipse),
                Key::Char('P') if self.draw_keys => Some(Mode::DrawPolygon),
                _ => None,
            };
            if let Some(m) = to {
                self.set_mode(m);
                self.emit(Event::ModeChanged(m));
                return true;
            }
        }
        self.scroll_key(key, mods == Mods::default())
    }
    pub fn key_release(&mut self, key: Key, mods: Mods) -> bool {
        self.qt.held = mods;
        if key == Key::Space {
            self.space = false;
            self.set_mode(self.mode);
        }
        key == Key::Space
    }

    // -- right click -----------------------------------------------------
    /// The menu for what is under this place, which is selected first. None:
    /// no menu now (labels, drawing).
    pub fn context_menu(&mut self, at: P) -> Option<Vec<MenuItem>> {
        if self.layer != Layer::Tools || self.mode.is_draw() {
            return None;
        }
        let hit = self.items_at(whole(at)).into_iter().filter_map(|u| self.item(u)).find(|r| r.selectable)
            .filter(|r| !r.selected).map(|r| r.uid);
        if let Some(u) = hit {
            self.clear_selection();
            self.set_selected(u, true);
        }
        let ids = self.selected_ids();
        let n = self.editable().len();
        let item = |text: &str, icon, enabled, c| {
            let (t, s) = text.split_once('\t').unwrap_or((text, ""));
            MenuItem { text: t.into(), shortcut: s.into(), icon, enabled, command: Some(c), children: vec![] }
        };
        let mut m = vec![];
        if ids.is_empty() {
            m.push(item("Select all regions\tCtrl+A", "", true, Command::SelectAll));
        } else {
            if self.allow_duplicate {
                m.push(item("Duplicate\tCtrl+D", "duplicate", true, Command::Duplicate));
            }
            if self.allow_delete {
                m.push(item("Delete\tDel", "delete", true, Command::Delete));
            }
            if !m.is_empty() {
                m.push(MenuItem::separator());
            }
            m.push(item("Rotate 90° clockwise\t]", "rotate_cw", n > 0, Command::Rotate(90.0)));
            m.push(item("Rotate 90° anticlockwise\t[", "rotate_ccw", n > 0, Command::Rotate(-90.0)));
            m.push(item("Straighten (0°)", "rotate_zero", n > 0, Command::Straighten));
            let al = [
                ("Align left", "align_left", 1), ("Align centres horizontally", "align_hcenter", 1), ("Align right", "align_right", 1), ("", "", 0),
                ("Align top", "align_top", 1), ("Align centres vertically", "align_vcenter", 1), ("Align bottom", "align_bottom", 1), ("", "", 0),
                ("Distribute horizontally", "distribute_h", 3), ("Distribute vertically", "distribute_v", 3), ("", "", 0),
                ("Make the same width", "match_width", 2), ("Make the same height", "match_height", 2),
            ].map(|(text, op, least)| if op.is_empty() { MenuItem::separator() } else { item(text, op, n >= least, Command::Arrange(op)) });
            m.push(MenuItem { text: "Align and distribute".into(), shortcut: String::new(), icon: "align_left", enabled: n > 0, command: None, children: al.into() });
            let boxes: Vec<bool> = ids.iter().filter_map(|i| self.region(i)).filter(|r| r.is_box()).map(|r| r.locked).collect();
            if !boxes.is_empty() {
                let locked = boxes.iter().all(|l| *l);
                m.push(item(if locked { "Unlock" } else { "Lock position" }, if locked { "unlock" } else { "lock" }, true, Command::Lock(!locked)));
            }
            m.push(MenuItem::separator());
            m.push(item("Zoom to selection\tCtrl+2", "zoom_selection", true, Command::ZoomToSelection));
        }
        m.push(item("Fit to window\tCtrl+0", "fit", true, Command::Fit));
        m.push(item("Actual size\tCtrl+1", "actual", true, Command::ActualSize));
        Some(m)
    }
    /// A line of the menu was chosen.
    pub fn run(&mut self, c: Command) {
        let ids = self.selected_ids();
        match c {
            Command::Duplicate => self.emit(Event::DuplicateRequested(ids)),
            Command::Delete => self.emit(Event::DeleteRequested(ids)),
            Command::Rotate(d) => drop(self.rotate_selection(d, false)),
            Command::Straighten => drop(self.rotate_selection(0.0, true)),
            Command::Arrange(op) => drop(self.arrange(op)),
            Command::Lock(l) => self.set_locked(&ids, l),
            Command::ZoomToSelection => self.zoom_to_selection(),
            Command::SelectAll => self.select_all(),
            Command::Fit => self.fit(),
            Command::ActualSize => self.zoom_100(),
        }
    }
}
