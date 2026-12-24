//! A check's settings and its group's bar, put into a window's `SheetView` and
//! `GroupView`; what both editors do alike.
use crate::sheet::{Field, Region, Row, Sheet, FAR, SHAPES};
use crate::tree::Group;
use crate::ui::{Cell as Words, CheckRow, GroupView, Setting, SettingKind, SheetView, TableRow};
use serde_json::{json, Value};
use slint::{Model, ModelRc, SharedString, VecModel};
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use vs_station::recipe::{self, Affine};
use vs_station::words::Tone;
use vs_station::{Controller, Settings};

pub fn words<S: AsRef<str>>(v: impl IntoIterator<Item = S>) -> ModelRc<SharedString> {
    ModelRc::new(VecModel::from_iter(v.into_iter().map(|s| SharedString::from(s.as_ref()))))
}
pub fn model<T: Clone + 'static>(v: Vec<T>) -> ModelRc<T> {
    ModelRc::new(VecModel::from(v))
}
/// Rows of a two-column table.
pub fn table(rows: &[(String, String)]) -> ModelRc<TableRow> {
    let cell = |t: &str| Words { text: t.into(), ..Default::default() };
    model(rows.iter().map(|(k, v)| TableRow { cells: model(vec![cell(k), cell(v)]), ..Default::default() }).collect())
}
pub fn dot(t: Tone) -> SharedString {
    t.name().into()
}
/// The keys of the Region page's rows start with it: a check may have a
/// setting of the same name.
const REGION: &str = "region:";

fn setting(r: &Row) -> Setting {
    let s = Setting { key: (&r.key).into(), label: (&r.label).into(), help: r.help.into(), tip: r.tip.into(), disabled: !r.enabled, ..Default::default() };
    match &r.field {
        Field::Check { text, on } => Setting { kind: SettingKind::Check, text: text.into(), on: *on, ..s },
        Field::Number { value, min, max, step, decimals } => Setting {
            kind: SettingKind::Number, value: *value as f32, minimum: *min as f32, maximum: *max as f32, step: *step as f32, decimals: *decimals, ..s
        },
        Field::Choice { choices, index } => Setting { kind: SettingKind::Choice, choices: words(choices), index: *index as i32, ..s },
        Field::Text { text, placeholder, problem } => Setting {
            kind: SettingKind::Text, text: text.into(), placeholder: (*placeholder).into(), problem: problem.into(), ..s
        },
        Field::Link(text) => Setting { kind: SettingKind::Link, text: text.into(), ..s },
    }
}
fn region_rows(r: &Region) -> Vec<Row> {
    let row = |key: &str, label: &str, field, tip| Row { key: format!("{REGION}{key}"), label: label.into(), field, help: "", tip, enabled: true };
    let whole = |i: usize| Field::Number { value: r.roi[i] as f64, min: 0.0, max: FAR as f64, step: 1.0, decimals: 0 };
    vec![
        row("capture", "Reads image", Field::Choice { choices: r.captures.clone(), index: r.capture },
            "The image this tool reads: a camera capture, or the output of an image-processing tool before it."),
        row("shape", "Shape", Field::Choice { choices: SHAPES.iter().map(|s| s.0.into()).collect(), index: r.shape }, ""),
        row("x", "X", whole(0), ""),
        row("y", "Y", whole(1), ""),
        row("w", "W", whole(2), ""),
        row("h", "H", whole(3), ""),
        row("angle", "Angle", Field::Number { value: r.angle, min: -180.0, max: 180.0, step: 1.0, decimals: 2 }, ""),
    ]
}

/// The rows the window has, to change only those that differ: a field being
/// typed into stays.
#[derive(Default)]
struct Form {
    rows: RefCell<Vec<Row>>,
    model: Rc<VecModel<Setting>>,
}
impl Form {
    fn put(&self, new: &[Row]) {
        let old = self.rows.replace(new.to_vec());
        if old.len() != new.len() || old.iter().zip(new).any(|(a, b)| a.key != b.key || a.label != b.label) {
            return self.model.set_vec(new.iter().map(setting).collect::<Vec<_>>());
        }
        for (i, (a, b)) in old.iter().zip(new).enumerate() {
            if a != b {
                let mut s = setting(b);
                s.unit = self.model.row_data(i).map(|s| s.unit).unwrap_or_default();
                self.model.set_row_data(i, s);
            }
        }
    }
}
#[derive(Default)]
pub struct Shown {
    settings: Form,
    region: Form,
    readings: RefCell<Vec<(String, String)>>,
}
impl Shown {
    pub fn new(g: &SheetView) -> Shown {
        let s = Shown::default();
        g.set_settings(s.settings.model.clone().into());
        g.set_region(s.region.model.clone().into());
        s
    }
    /// `none`: title and words when no check is shown.
    pub fn put(&self, g: &SheetView, s: &Sheet, none: (&str, &str)) {
        let on = s.tool().is_some();
        g.set_loaded(on);
        g.set_title(if on { (&s.title).into() } else { none.0.into() });
        g.set_about(if on { (&s.about).into() } else { none.1.into() });
        self.settings.put(s.rows());
        self.region.put(&if on { region_rows(&s.region) } else { vec![] });
        if let Some(n) = self.region.model.row_count().checked_sub(1) {
            let mut a = self.region.model.row_data(n).expect("counted");
            if a.unit.is_empty() {
                a.unit = " deg".into();
                self.region.model.set_row_data(n, a);
            }
        }
        if *self.readings.borrow() != s.readings {
            g.set_readings(table(&s.readings));
            self.readings.replace(s.readings.clone());
        }
    }
}

/// An entry in a sheet's window: true when the check changed.
pub enum Entry<'a> {
    Number(&'a str, f64),
    Toggled(&'a str, bool),
    Chosen(&'a str, usize),
    Text(&'a str, &'a str),
    Clicked,
}
pub fn enter(s: &mut Sheet, e: Entry) -> bool {
    let of = |k: &str| k.strip_prefix(REGION).map(str::to_string);
    match e {
        Entry::Number(k, v) => match of(k) {
            Some(k) => s.typed(|r| match k.as_str() {
                "x" => r.roi[0] = v as i64,
                "y" => r.roi[1] = v as i64,
                "w" => r.roi[2] = v as i64,
                "h" => r.roi[3] = v as i64,
                _ => r.angle = v,
            }),
            None => s.number(k, v),
        },
        Entry::Chosen(k, i) => match of(k) {
            Some(k) => s.typed(|r| if k == "shape" { r.shape = i } else { r.capture = i }),
            None => s.choose(k, i),
        },
        Entry::Toggled(k, on) => s.toggle(k, on),
        Entry::Text(k, t) => s.enter(k, t),
        Entry::Clicked => {
            s.toggle_all();
            false
        }
    }
}
/// `SheetView`'s callbacks of a window to `f`.
pub fn listen(g: &SheetView, f: impl Fn(Entry) + 'static) {
    let f = Rc::new(f);
    g.on_number({ let f = f.clone(); move |k, v| f(Entry::Number(&k, vs_ui::exact(v))) });
    g.on_toggled({ let f = f.clone(); move |k, on| f(Entry::Toggled(&k, on)) });
    g.on_chosen({ let f = f.clone(); move |k, i| f(Entry::Chosen(&k, i.max(0) as usize)) });
    g.on_text({ let f = f.clone(); move |k, t| f(Entry::Text(&k, &t)) });
    g.on_clicked(move |_| f(Entry::Clicked));
}

pub fn group(g: &GroupView, b: Option<&Group>) {
    g.set_shown(b.is_some());
    let Some(b) = b else { return };
    g.set_title((&b.title).into());
    g.set_keyed(b.threshold.is_some());
    if let Some((v, label)) = &b.threshold {
        g.set_threshold(*v as f32);
        g.set_threshold_label(label.into());
    }
    g.set_reads(b.reads);
    g.set_scores((&b.scores).into());
    g.set_on(b.on == Some(true));
    g.set_partly(b.on.is_none());
}

/// A `CheckRow` from its line. `top`: where the row starts.
pub fn check_row(l: &crate::tree::Line, top: f32, parent: bool, open: bool) -> CheckRow {
    use vs_canvas::paint::status_colour;
    let end = l.terminal.is_some();
    let source = l.id == crate::tree::SOURCE;
    let (pill, st) = match l.status.as_str() {
        "PASS" => ("OK", "pass"),
        "FAIL" => ("NG", "fail"),
        "ERROR" => ("ERROR", "error"),
        "WARN" => ("WARN", "warn"),
        s => (s, ""),
    };
    let [r, g, b] = status_colour(st);
    let icon = if end { String::new() } else if source { "image_source".into() } else { format!("tool:{}", l.ty) };
    let tint = vs_ui::icons::art(&icon).filter(|_| !source).map(|a| a.colour.unwrap_or(0xFF47_5569));
    CheckRow {
        text: (&l.text).into(), pill: pill.into(), pill_colour: slint::Color::from_rgb_u8(r, g, b), plain_pill: st.is_empty(),
        time: (&l.time).into(), tip: (&l.tip).into(), icon: icon.into(),
        tile: tint.map_or_else(Default::default, |c| slint::Color::from_argb_encoded(c & 0x00FF_FFFF | if l.off { 18 } else { 40 } << 24)),
        end, output: l.terminal.as_ref().is_some_and(|t| t.output), parent, open, off: l.off, top, tall: tall(l),
    }
}
pub fn tall(l: &crate::tree::Line) -> f32 {
    if l.terminal.is_none() { 36.0 } else { 28.0 }
}

/// A line in a window's status bar that goes away by itself.
#[derive(Default)]
pub struct Fading(slint::Timer);
impl Fading {
    pub fn say(&self, ms: u32, clear: impl FnOnce() + 'static) {
        self.0.stop();
        if ms > 0 {
            let clear = Cell::new(Some(clear));
            self.0.start(slint::TimerMode::SingleShot, std::time::Duration::from_millis(ms.into()), move || if let Some(f) = clear.take() { f() });
        }
    }
}

/// Coordinate spaces as the display takes them.
pub fn spaces(result: Option<&Value>) -> Vec<(String, Affine)> {
    recipe::spaces_for(result.unwrap_or(&Value::Null)).into_iter().filter_map(|(n, m)| Some((n, recipe::affine(&m)?))).collect()
}
pub fn advanced(c: &Controller) -> bool {
    c.settings().yes(vs_station::settings::ADVANCED, false)
}
/// How a pane was divided, as Python kept a splitter's two sizes.
pub fn split(s: &Settings, key: &str, which: usize) -> Option<f32> {
    let v = s.get(key)?;
    let v: Vec<f64> = v.as_array()?.iter().map(|x| vs_engine::py::float(x).ok()).collect::<Option<_>>()?;
    (v.len() == 2 && v.iter().all(|x| *x >= 0.0) && v[0] + v[1] > 0.0).then(|| v[which] as f32)
}
pub fn save_split(s: &Settings, key: &str, sizes: [f32; 2]) {
    s.set(key, json!(sizes.map(|v| v.max(0.0).round() as i64)));
}
