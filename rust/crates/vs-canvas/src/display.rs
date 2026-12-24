//! The one display every window uses (display.py), without its window: the
//! canvas with its records, the state of the bars round it and where they go.
use crate::canvas::Canvas;
use crate::geom::{p, round, P};
use crate::region::Region;
use crate::types::*;
use serde_json::Value;
use vs_cv::Mat;

/// Python's `VisionDisplay(records=, toolbar=)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Options {
    /// the record selector
    pub records: bool,
    /// the tool rail, the zoom bar and the transform bar
    pub toolbar: bool,
    /// position and pixel value, bottom left (Python hides it with statusRow.hide())
    pub status: bool,
}
impl Default for Options {
    fn default() -> Self {
        Options { records: true, toolbar: true, status: true }
    }
}
impl Options {
    /// Only the picture: a plain ImageCanvas.
    pub fn bare() -> Options {
        Options { records: false, toolbar: false, status: false }
    }
}

/// One picture the display can show, with what the checks found on it.
#[derive(Debug, Clone, Default)]
pub struct Record {
    pub name: String,
    pub image: Option<Mat>,
    /// `result["tools"]`
    pub results: Vec<Value>,
}
impl Record {
    pub fn new(name: &str, image: Option<Mat>, results: Vec<Value>) -> Record {
        Record { name: name.into(), image, results }
    }
}
/// What the selector says for a record's name.
pub fn record_label(name: &str) -> &str {
    match name {
        "Reference" => "Teach picture",
        "Current.InputImage" => "Next picture",
        "LastRun.InputImage" => "Last inspection",
        n => n,
    }
}

/// The transform bar: what is selected and what can be done with it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Transform {
    pub shown: bool,
    /// one area: its exact numbers
    pub single: bool,
    /// several: align, distribute, match
    pub multi: bool,
    pub locked: bool,
    /// not locked and movable
    pub movable: usize,
    pub roi: Roi,
    pub angle: f64,
}

/// Widths and heights of the bars as they want to be, window pixels.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct BarSizes {
    pub rail: (f64, f64),
    pub record: (f64, f64),
    pub status: (f64, f64),
    pub zoom: (f64, f64),
    pub note: (f64, f64),
    /// the transform bar: whole, without its numbers, without the turning buttons too
    pub transform: [f64; 3],
}
/// Where everything goes.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Places {
    /// the band kept free: left, top, bottom
    pub margins: (f64, f64, f64),
    pub rail: P,
    pub record: P,
    pub status: P,
    pub zoom: P,
    pub note: P,
    pub note_width: f64,
    pub transform: P,
    /// 0 whole, 1 without its numbers, 2 without the turning buttons too, 3 no room
    pub transform_as: usize,
}

pub struct Display {
    pub canvas: Canvas,
    options: Options,
    records: Vec<Record>,
    shown: String,
    drawing: bool,
    /// the tool lit on the rail
    tool: Mode,
    graphics: bool,
    note: String,
    action: Option<String>,
    spaces: Vec<(String, Option<[[f64; 3]; 2]>)>,
    space: usize,
    pixel: Option<Pixel>,
    pub(crate) position: String,
    pub(crate) value: String,
    pub(crate) zoom: String,
    transform: Transform,
    /// something was selected when the bars were placed last (`_place`)
    band: bool,
    size: (f64, f64),
    out: Vec<Event>,
}

impl Display {
    pub fn new(options: Options) -> Display {
        Display {
            canvas: Canvas::new(), options, records: vec![], shown: String::new(), drawing: false, tool: Mode::Select, graphics: true,
            note: String::new(), action: None, spaces: vec![("#".into(), None)], space: 0, pixel: None, position: String::new(),
            value: String::new(), zoom: "100%".into(), transform: Transform::default(), band: false, size: (0.0, 0.0), out: vec![],
        }
    }
    pub fn options(&self) -> Options {
        self.options
    }

    // -- events ----------------------------------------------------------
    /// What the canvas and the bars sent since the last call, in order; the
    /// bars follow what the canvas did.
    pub fn take_events(&mut self) -> Vec<Event> {
        loop {
            let new = self.canvas.take_events();
            if new.is_empty() {
                return std::mem::take(&mut self.out);
            }
            for e in new {
                match &e {
                    Event::PixelInfo(i) => self.show_pixel(i.clone()),
                    Event::ZoomChanged(k) => self.zoom = format!("{:.0}%", round(k * 100.0)),
                    Event::ModeChanged(m) => {
                        let m = *m;
                        if m.is_draw() {
                            self.out.push(Event::BeforeDraw);
                        }
                        self.out.push(Event::ModeSet(m));
                        if !m.is_draw() || self.drawing && m != Mode::DrawLine {
                            self.tool = if m.is_draw() { m } else { Mode::Select };
                        }
                    }
                    // sync_regions sends one in passing, while an area changes its kind
                    Event::SelectionChanged(ids) => self.sync_selected(&ids.clone()),
                    Event::LiveGeometry(..) | Event::AngleChanged(..) | Event::LockChanged(..) => self.sync_transform(),
                    Event::ShapeDrawn(_) => self.after_draw(),
                    _ => {}
                }
                self.out.push(e);
            }
        }
    }

    // -- records ---------------------------------------------------------
    /// The pictures to choose from. The chosen one stays if it is still there,
    /// unless `prefer` is.
    pub fn set_records(&mut self, records: Vec<Record>, prefer: Option<&str>) {
        self.records = records;
        let has = |n: &str| self.records.iter().any(|r| r.name == n);
        let want = match prefer.filter(|n| has(n)) {
            Some(n) => n.to_string(),
            None if has(&self.shown) => self.shown.clone(),
            None => self.records.first().map(|r| r.name.clone()).unwrap_or_default(),
        };
        self.shown = want;
        self.show();
        self.settle_band();
    }
    pub fn records(&self) -> &[Record] {
        &self.records
    }
    pub fn record(&self, name: &str) -> Option<&Record> {
        self.records.iter().find(|r| r.name == name)
    }
    pub fn current_record(&self) -> &str {
        &self.shown
    }
    /// Python's `record.setCurrentText`: as if it were chosen in the selector.
    pub fn choose_record(&mut self, name: &str) {
        if self.shown == name || self.record(name).is_none() {
            return;
        }
        self.shown = name.into();
        self.show();
        self.out.push(Event::RecordChanged(name.into()));
    }
    fn show(&mut self) {
        let r = self.record(&self.shown).cloned().unwrap_or_default();
        self.canvas.set_image(r.image.as_ref(), true);
        self.canvas.draw_results(if self.graphics { &r.results } else { &[] });
    }
    fn redraw_results(&mut self) {
        let r = self.records.iter().find(|r| r.name == self.shown).filter(|_| self.graphics);
        self.canvas.draw_results(r.map_or(&[], |r| &r.results));
    }

    // -- the rail --------------------------------------------------------
    /// The drawing tools, on the rail and with R, E and P.
    pub fn enable_drawing(&mut self, on: bool) {
        self.drawing = on;
        self.canvas.draw_keys = on;
        self.settle_band();
    }
    pub fn drawing_enabled(&self) -> bool {
        self.drawing
    }
    /// The tool lit on the rail.
    pub fn tool(&self) -> Mode {
        self.tool
    }
    /// Python's `_set_mode`: take up a tool from the program (or, with
    /// `light_tool`, from the rail). Nothing calls `BeforeDraw` here.
    pub fn choose_tool(&mut self, mode: Mode) {
        self.canvas.set_mode(mode);
        self.out.push(Event::ModeSet(mode));
    }
    /// Which button of the rail is lit.
    pub fn light_tool(&mut self, mode: Mode) {
        self.tool = mode;
    }
    /// One area drawn: back to the pointer to adjust it.
    pub fn after_draw(&mut self) {
        self.canvas.set_mode(Mode::Select);
        self.tool = Mode::Select;
    }
    pub fn graphics_shown(&self) -> bool {
        self.graphics
    }
    pub fn show_graphics(&mut self, on: bool) {
        self.graphics = on;
        self.redraw_results();
    }
    pub fn show_search(&mut self, on: bool) {
        self.canvas.show_search = on;
        self.redraw_results();
    }

    // -- a note over the picture -----------------------------------------
    /// A short note with a button (`Event::NoteAction`); no text: none.
    pub fn set_note(&mut self, text: &str, action: Option<&str>) {
        self.note = text.into();
        if !text.is_empty() {
            self.action = action.map(str::to_string);
            self.settle_band();
        }
    }
    pub fn note(&self) -> (&str, Option<&str>) {
        (&self.note, self.action.as_deref())
    }

    // -- the transform bar -----------------------------------------------
    fn chosen(&mut self) -> Vec<Region> {
        let ids = self.canvas.selected_ids();
        self.boxes(&ids)
    }
    fn boxes(&mut self, ids: &[String]) -> Vec<Region> {
        ids.iter().filter_map(|i| self.canvas.region(i)).filter(|r| r.is_box()).cloned().collect()
    }
    /// Read the selection again (Python's `_sync_transform`): after the window
    /// itself changed an area.
    pub fn sync_transform(&mut self) {
        let ids = self.canvas.selected_ids();
        self.sync_selected(&ids);
    }
    fn sync_selected(&mut self, ids: &[String]) {
        if !self.options.toolbar {
            return;
        }
        self.band = !ids.is_empty();
        let items = self.boxes(ids);
        let free = items.iter().filter(|r| r.movable).count();
        if free == 0 {
            self.transform.shown = false;
            return;
        }
        let was = (self.transform.roi, self.transform.angle);
        let (roi, angle) = if let [r] = &items[..] { (r.roi(), round(r.signed_angle() * 10.0) / 10.0) } else { was };
        self.transform = Transform {
            shown: true, single: items.len() == 1, multi: free > 1, locked: items.iter().all(|r| r.locked),
            movable: items.iter().filter(|r| r.movable && !r.locked).count(), roi, angle,
        };
    }
    pub fn transform(&self) -> &Transform {
        &self.transform
    }
    /// A number was typed: all five as they stand in the fields.
    pub fn fields_edited(&mut self, roi: Roi, angle: f64) {
        if let [it] = &self.chosen()[..] {
            self.canvas.set_geometry(&it.tool_id, roi, angle);
        }
    }
    /// The padlock was pressed.
    pub fn toggle_lock(&mut self) {
        let ids: Vec<String> = self.chosen().into_iter().map(|r| r.tool_id).collect();
        self.transform.locked = !self.transform.locked;
        self.canvas.set_locked(&ids, self.transform.locked);
    }

    // -- position and value ----------------------------------------------
    /// Coordinate spaces: a name and its 2 x 3 matrix from the teach picture
    /// to this one. "#", the picture's pixels, is always there.
    pub fn set_spaces(&mut self, spaces: &[(String, [[f64; 3]; 2])]) {
        let cur = self.spaces[self.space].0.clone();
        self.spaces = vec![("#".into(), None)];
        for (name, m) in spaces {
            match self.spaces.iter_mut().find(|s| s.0 == *name) {
                Some(s) => s.1 = Some(*m),
                None => self.spaces.push((name.clone(), Some(*m))),
            }
        }
        self.space = self.spaces.iter().position(|s| s.0 == cur).unwrap_or(0);
    }
    pub fn spaces(&self) -> Vec<&str> {
        self.spaces.iter().map(|s| s.0.as_str()).collect()
    }
    pub fn space(&self) -> &str {
        &self.spaces[self.space].0
    }
    pub(crate) fn space_index(&self) -> usize {
        self.space
    }
    pub fn choose_space(&mut self, name: &str) {
        let Some(i) = self.spaces.iter().position(|s| s.0 == name) else { return };
        if i != self.space {
            self.space = i;
            self.show_pixel(self.pixel.clone());
        }
    }
    /// A place on the picture in a space (None: the one shown).
    pub fn to_space(&self, x: f64, y: f64, space: Option<&str>) -> P {
        let name = space.unwrap_or(self.space());
        let Some([[a, b, tx], [c, d, ty]]) = self.spaces.iter().find(|s| s.0 == name).and_then(|s| s.1) else { return p(x, y) };
        let (det, u, v) = (a * d - b * c, x - tx, y - ty);
        p((d * u - b * v) / det, (a * v - c * u) / det)
    }
    fn show_pixel(&mut self, i: Option<Pixel>) {
        (self.position, self.value) = match &i {
            None => ("x -   y -".into(), String::new()),
            Some(i) if self.space() == "#" => (format!("x {}   y {}", i.x, i.y), i.value.clone()),
            Some(i) => {
                let q = self.to_space(i.x as f64 + 0.5, i.y as f64 + 0.5, None);
                (format!("x {:.1}   y {:.1}", q.x, q.y), i.value.clone())
            }
        };
        self.pixel = i;
    }
    /// The words bottom left (position, value) and bottom right (zoom).
    pub fn readout(&self) -> (&str, &str, &str) {
        (&self.position, &self.value, &self.zoom)
    }

    // -- where the bars go -----------------------------------------------
    /// The band on top comes and goes only where Python calls `_place`.
    fn settle_band(&mut self) {
        self.band = !self.canvas.selected_ids().is_empty();
    }
    pub(crate) fn band(&self) -> bool {
        self.band
    }
    /// In a band round the picture, never over it. The transform bar goes
    /// between the rail and the record selector, whole if it fits, else with
    /// less on it.
    pub fn place(&mut self, w: f64, h: f64, b: &BarSizes) -> Places {
        const GAP: f64 = 6.0;
        if self.size != (w, h) {
            self.size = (w, h);
            self.settle_band();
        }
        let (rail, record, status, zoom) = (self.options.toolbar, self.options.records, self.options.status, self.options.toolbar);
        let top_on = record || self.options.toolbar && self.band;
        let left = if rail { b.rail.0 + 2.0 * GAP } else { 0.0 };
        let top = if top_on { (if record { b.record.1 } else { 0.0 }).max(38.0) + 2.0 * GAP } else { 0.0 };
        let bottom = if status || zoom {
            (if status { b.status.1 } else { 0.0 }).max(if zoom { b.zoom.1 } else { 0.0 }) + 2.0 * GAP
        } else {
            0.0
        };
        let below = if top > 0.0 { top + GAP } else { GAP };
        let rec = p(w - b.record.0 - GAP, GAP);
        let x0 = GAP + left;
        let x1 = if record { rec.x - GAP } else { w - GAP };
        let mid = |bar: f64| x0 + ((x1 - x0 - bar) / 2.0).floor().max(0.0);
        let note = b.note.0.min((x1 - x0).max(160.0));
        let t = &self.transform;
        let transform_as = if b.transform[0] <= x1 - x0 {
            0
        } else if t.single {
            if b.transform[1] <= x1 - x0 { 1 } else { 3 }
        } else if t.multi && b.transform[2] <= x1 - x0 {
            2
        } else {
            3
        };
        Places {
            margins: (left, top, bottom), rail: p(GAP, below), record: rec, status: p(left + GAP, h - b.status.1 - GAP),
            zoom: p(w - b.zoom.0 - GAP, h - b.zoom.1 - GAP), note: p(mid(note), below), note_width: note,
            transform: p(mid(b.transform.get(transform_as).copied().unwrap_or(0.0)), GAP), transform_as,
        }
    }
}
