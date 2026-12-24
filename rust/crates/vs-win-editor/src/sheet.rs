//! The settings of one check (PropertySheet of classic_window.py): the rows
//! from the engine's table, what an entry does to the check, its region and
//! its last readings. No window in here: `glue` shows it.
use serde_json::{json, Value};
use vs_core::py::{equal, get_str, strip, to_str, truthy, Dict};
use vs_core::{pyjson, schema};
use vs_engine::py::{float, int, str_of};
use vs_station::words::text;

/// What a row is edited with.
#[derive(Debug, Clone, PartialEq)]
pub enum Field {
    /// words beside the box, or none
    Check { text: String, on: bool },
    Number { value: f64, min: f64, max: f64, step: f64, decimals: i32 },
    Choice { choices: Vec<String>, index: usize },
    /// `problem`: the entry is not used, and why
    Text { text: String, placeholder: &'static str, problem: String },
    /// "Show all settings"
    Link(String),
}
#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    pub key: String,
    pub label: String,
    pub field: Field,
    /// a sentence under it, in the simple view
    pub help: &'static str,
    pub tip: &'static str,
    pub enabled: bool,
}
/// The Region page.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Region {
    /// x, y, width, height
    pub roi: [i64; 4],
    pub angle: f64,
    /// of `SHAPES`
    pub shape: usize,
    pub captures: Vec<String>,
    pub capture: usize,
}
pub const SHAPES: [(&str, &str); 3] = [("Rectangle", "rect"), ("Ellipse / circle", "ellipse"), ("Polygon", "polygon")];
pub const MORE: &str = "+more";
/// The largest number a place or size can have.
pub const FAR: i64 = 100_000;
const FEATURES: &str = "Features found by Find line / Find circle tools that run before this one";

#[derive(Debug, Clone, Default)]
pub struct Sheet {
    /// a copy of the check shown, with every entry already in it
    tool: Option<Value>,
    pub simple: bool,
    pub show_all: bool,
    /// the job's checks, for lists of earlier ones
    recipe: Vec<Value>,
    pub title: String,
    pub about: String,
    rows: Vec<Row>,
    pub region: Region,
    /// what the check measured last: (value, reading)
    pub readings: Vec<(String, String)>,
}

fn kind(row: &Value) -> &str {
    row[2].as_str().unwrap_or("")
}
fn number(v: &Value) -> f64 {
    v.as_f64().unwrap_or(0.0)
}
/// Python's `max(2, digits of "%.10f" % step)`.
fn decimals(step: f64) -> i32 {
    let s = format!("{step:.10}");
    s.trim_end_matches('0').split('.').next_back().map_or(0, str::len).max(2) as i32
}
fn cut(v: f64, decimals: i32) -> f64 {
    format!("{v:.*}", decimals as usize).parse().unwrap_or(v)
}

impl Sheet {
    pub fn tool(&self) -> Option<&Value> {
        self.tool.as_ref()
    }
    pub fn id(&self) -> &str {
        self.tool.as_ref().map_or("", |t| text(t, "id"))
    }
    /// The check's settings as they are now.
    pub fn params(&self) -> Dict {
        self.tool.as_ref().and_then(|t| t.get("params")?.as_object().cloned()).unwrap_or_default()
    }
    pub fn rows(&self) -> &[Row] {
        &self.rows
    }
    pub fn set_recipe(&mut self, tools: &[Value]) {
        self.recipe = tools.to_vec();
    }
    /// The job's own check is this one already, every entry included.
    pub fn shows(&self, tool: &Value) -> bool {
        self.tool.as_ref().is_some_and(|t| equal(t, tool))
    }
    pub fn set_simple(&mut self, on: bool) {
        if on != self.simple {
            self.simple = on;
            self.again();
        }
    }
    pub fn toggle_all(&mut self) {
        self.show_all = !self.show_all;
        self.again();
    }
    fn again(&mut self) {
        if let Some(t) = self.tool.take() {
            self.load(Some(&t), 0);
        }
    }

    /// Shows this check, or nothing (`many`: several areas are selected).
    pub fn load(&mut self, tool: Option<&Value>, many: usize) {
        self.rows.clear();
        let Some(tool) = tool else {
            self.tool = None;
            (self.title, self.about) = if many > 1 {
                (format!("{many} regions selected"), "Move them together with the mouse or the arrow keys.".into())
            } else {
                ("Nothing selected".into(), String::new())
            };
            return;
        };
        let ty = text(tool, "type");
        let label = &schema::tables()["labels"][ty];
        self.title = format!("{}    \u{2014}  {}", text(tool, "id"), label[0].as_str().unwrap_or(ty));
        self.about = label[1].as_str().unwrap_or("").into();
        let mut tool = tool.clone();
        if !tool["params"].is_object() {
            tool["params"] = json!({});
        }
        let p = tool["params"].as_object().expect("made above");

        let noun = if self.simple { "check" } else { "tool" };
        for (words, key) in [(format!("Run this {noun}"), "enabled"), ("A failure rejects the part".into(), "critical")] {
            let on = p.get(key).is_none_or(|v| truthy(Some(v)));
            self.rows.push(Row { key: key.into(), label: String::new(), field: Field::Check { text: words, on }, help: "", tip: "", enabled: true });
        }
        let all = schema::rows(ty);
        let essential = schema::tables()["essential"].get(ty).and_then(Value::as_array);
        let few: Vec<&Value> = match essential.filter(|_| self.simple && !self.show_all) {
            Some(keys) => keys.iter().filter_map(|k| all.iter().find(|r| r[0] == *k)).collect(),
            None => all.iter().collect(),
        };
        for r in few {
            let key = r[0].as_str().unwrap_or("");
            let val = p.get(key).unwrap_or(&r[3]);
            let row = Row {
                key: key.into(),
                label: r[1].as_str().unwrap_or("").into(),
                field: field(r, val, &self.recipe, text(&tool, "id")),
                help: if self.simple { schema::help_for(ty, key) } else { "" },
                tip: if kind(r) == "toolref" { FEATURES } else { "" },
                enabled: true,
            };
            self.rows.push(row);
        }
        // a recipe with both on: the first wins
        for (a, b) in exclusive() {
            if self.on(a) == Some(true) && self.on(b) == Some(true) {
                self.tick(b, false);
            }
        }
        self.sync_exclusive();
        if self.simple && essential.is_some_and(|e| e.len() < all.len()) {
            let words = if self.show_all { "Show fewer settings".into() } else { format!("Show all settings  ({})", all.len()) };
            self.rows.push(Row { key: MORE.into(), label: String::new(), field: Field::Link(words), help: "", tip: "", enabled: true });
        }

        let whole = |v: &Value| int(v).unwrap_or(0).clamp(0, FAR);
        let roi = p.get("roi").and_then(Value::as_array).filter(|r| !r.is_empty());
        self.region.roi = [0, 0, 0, 0];
        for (to, v) in self.region.roi.iter_mut().zip(roi.into_iter().flatten()) {
            *to = whole(v);
        }
        self.set_angle(p.get("angle").map_or(0.0, |a| float(a).unwrap_or(0.0)));
        let shape = get_str(p, "shape");
        self.region.shape = SHAPES.iter().position(|s| s.1 == shape).unwrap_or(0);
        let want = match get_str(p, "capture") { "" => "default", c => c };
        let r = &mut self.region;
        if !r.captures.is_empty() && !r.captures.iter().any(|c| c == want) {
            r.captures.push(want.into());
        }
        r.capture = r.captures.iter().position(|c| c == want).unwrap_or(0);
        self.tool = Some(tool);
    }

    fn row(&mut self, key: &str) -> Option<&mut Row> {
        self.rows.iter_mut().find(|r| r.key == key)
    }
    fn on(&self, key: &str) -> Option<bool> {
        self.rows.iter().find(|r| r.key == key).and_then(|r| match r.field {
            Field::Check { on, .. } => Some(on),
            _ => None,
        })
    }
    fn tick(&mut self, key: &str, to: bool) {
        if let Some(Field::Check { on, .. }) = self.row(key).map(|r| &mut r.field) {
            *on = to;
        }
    }
    /// One of a pair ticked greys the other out.
    fn sync_exclusive(&mut self) {
        for (a, b) in exclusive() {
            if let (Some(x), Some(y)) = (self.on(a), self.on(b)) {
                self.row(a).expect("found").enabled = !y;
                self.row(b).expect("found").enabled = !x;
            }
        }
    }
    fn write(&mut self, key: &str, v: Value) -> bool {
        let Some(p) = self.tool.as_mut().and_then(|t| t["params"].as_object_mut()) else { return false };
        p.insert(key.into(), v);
        true
    }

    // -- entries: true when the check changed ----------------------------
    pub fn toggle(&mut self, key: &str, to: bool) -> bool {
        if self.on(key).is_none_or(|on| on == to) {
            return false;
        }
        self.tick(key, to);
        self.sync_exclusive();
        self.write(key, json!(to))
    }
    pub fn number(&mut self, key: &str, v: f64) -> bool {
        let whole = schema::rows(self.tool.as_ref().map_or("", |t| text(t, "type"))).iter().any(|r| r[0] == key && kind(r) == "int");
        let Some(Field::Number { value, min, max, decimals, .. }) = self.row(key).map(|r| &mut r.field) else { return false };
        let v = cut(v.clamp(*min, *max), *decimals);
        if v == *value {
            return false;
        }
        *value = v;
        self.write(key, if whole { json!(v as i64) } else { json!(v) })
    }
    pub fn choose(&mut self, key: &str, i: usize) -> bool {
        let refers = self.row(key).is_some_and(|r| !r.tip.is_empty());
        let Some(Field::Choice { choices, index }) = self.row(key).map(|r| &mut r.field) else { return false };
        if i == *index || i >= choices.len() {
            return false;
        }
        *index = i;
        let mut word = choices[i].clone();
        if refers {
            word = word.strip_suffix(NOT_EARLIER).unwrap_or(&word).into();
        }
        self.write(key, json!(word))
    }
    /// Enter, or the field was left. What the check cannot use is marked on
    /// the field and not applied.
    pub fn enter(&mut self, key: &str, words: &str) -> bool {
        let ty = self.tool.as_ref().map_or("", |t| text(t, "type"));
        let list = schema::rows(ty).iter().any(|r| r[0] == key && matches!(kind(r), "intlist" | "strlist" | "boollist"));
        let Some(Field::Text { text, placeholder, problem }) = self.row(key).map(|r| &mut r.field) else { return false };
        *text = words.into();
        let words = strip(words);
        let val = if !list {
            json!(words)
        } else if words.is_empty() {
            json!([])
        } else {
            match serde_json::from_str::<Value>(words) {
                Ok(v) if v.is_array() => v,
                _ => {
                    // marked once: the reason stays the first one until it is right
                    if problem.is_empty() {
                        *problem = format!("'{words}' is not a list - not applied. Use square brackets and commas, like {placeholder}");
                    }
                    return false;
                }
            }
        };
        problem.clear();
        if self.params().get(key).is_some_and(|old| equal(old, &val)) {
            return false;
        }
        self.write(key, val)
    }

    // -- region ------------------------------------------------------------
    /// The images the check can read; the one shown stays when it is there.
    pub fn set_captures(&mut self, names: Vec<String>) {
        let r = &mut self.region;
        let shown = r.captures.get(r.capture).cloned().unwrap_or_default();
        r.capture = names.iter().position(|n| *n == shown).unwrap_or(0);
        r.captures = names;
    }
    /// A number, shape or image entered on the Region page: all of it is
    /// written, as shown.
    pub fn typed(&mut self, change: impl FnOnce(&mut Region)) -> bool {
        let old = self.region.clone();
        change(&mut self.region);
        let r = &mut self.region;
        r.roi = r.roi.map(|v| v.clamp(0, FAR));
        r.angle = cut(r.angle.clamp(-180.0, 180.0), 2);
        if self.region == old || self.tool.is_none() {
            return false;
        }
        let r = self.region.clone();
        self.write("roi", json!(r.roi));
        self.write("angle", json!(r.angle));
        self.write("shape", json!(SHAPES[r.shape].1));
        if let Some(c) = r.captures.get(r.capture) {
            self.write("capture", json!(c));
        }
        true
    }
    /// The area follows the mouse: shown here, written by the canvas.
    pub fn follow_roi(&mut self, roi: [i64; 4]) {
        self.region.roi = roi.map(|v| v.clamp(0, FAR));
        self.write("roi", json!(roi));
    }
    pub fn follow_angle(&mut self, deg: f64) {
        self.set_angle(deg);
        self.write("angle", json!(deg));
    }
    fn set_angle(&mut self, deg: f64) {
        self.region.angle = cut(deg.clamp(-180.0, 180.0), 2);
    }

    /// Every reading of the check's last result.
    pub fn show_result(&mut self, result: Option<&Value>) {
        self.readings = readings(result);
    }
}

const NOT_EARLIER: &str = "  (not found earlier)";

fn exclusive() -> impl Iterator<Item = (&'static str, &'static str)> {
    schema::tables()["exclusive"].as_array().into_iter().flatten().filter_map(|p| Some((p[0].as_str()?, p[1].as_str()?)))
}

fn field(r: &Value, val: &Value, recipe: &[Value], id: &str) -> Field {
    let extra = &r[4];
    match kind(r) {
        "int" => {
            let (min, max) = (number(&extra[0]), number(&extra[1]));
            let v = int(val).unwrap_or(0) as f64;
            Field::Number { value: v.clamp(min, max), min, max, step: number(&extra[2]), decimals: 0 }
        }
        "float" => {
            let step = number(&extra[2]);
            let n = decimals(step);
            // the box rounds its limits like its value
            let (min, max) = (cut(number(&extra[0]), n), cut(number(&extra[1]), n));
            Field::Number { value: cut(float(val).unwrap_or(0.0).clamp(min, max), n), min, max, step, decimals: n }
        }
        "bool" => Field::Check { text: String::new(), on: truthy(Some(val)) },
        "choice" => {
            let choices: Vec<String> = extra.as_array().into_iter().flatten().map(str_of).collect();
            let now = str_of(val);
            Field::Choice { index: choices.iter().position(|c| *c == now).unwrap_or(0), choices }
        }
        // only the features found before this check runs: a later one's do not
        // exist yet
        "toolref" => {
            let mut choices = vec![String::new()];
            choices.extend(recipe.iter().take_while(|t| text(t, "id") != id).filter(|t| matches!(text(t, "type"), "find_line" | "find_circle")).map(|t| text(t, "id").to_string()));
            let now = if truthy(Some(val)) { str_of(val) } else { String::new() };
            let index = choices.iter().position(|c| *c == now).unwrap_or_else(|| {
                choices.push(format!("{now}{NOT_EARLIER}"));
                choices.len() - 1
            });
            Field::Choice { choices, index }
        }
        k => {
            let text = match val {
                Value::Null => String::new(),
                Value::Array(_) | Value::Object(_) => pyjson::dumps(val, None),
                v => to_str(v),
            };
            let placeholder = match k {
                "strlist" => "[\"red\",\"green\",\"blue\"]",
                "boollist" => "[true,true,false]",
                "intlist" => "[-5,5]",
                _ => "",
            };
            Field::Text { text, placeholder, problem: String::new() }
        }
    }
}

/// (value, reading): a list of plain values gives one row for each.
pub fn readings(result: Option<&Value>) -> Vec<(String, String)> {
    let mut rows = vec![];
    for (k, v) in result.and_then(|r| r.get("values")).and_then(Value::as_object).into_iter().flatten() {
        match v {
            Value::Object(_) => {}
            Value::Array(a) => {
                if a.iter().any(|x| x.is_array() || x.is_object() || x.is_null()) {
                    continue;
                }
                let many = a.len() > 1;
                let name = k.strip_suffix('s').filter(|_| many).unwrap_or(k);
                rows.extend(a.iter().enumerate().map(|(i, x)| (if many { format!("{name} {}", i + 1) } else { name.into() }, str_of(x))));
            }
            v => rows.push((k.clone(), str_of(v))),
        }
    }
    rows.into_iter().map(|(k, v)| (k.replace('_', " "), v)).collect()
}
