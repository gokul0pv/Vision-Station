//! A page of settings as data: groups of rows of controls, each with what Qt's
//! control of that kind would hold. The pages work on these; `window.rs` shows
//! them, the comparison with Python reads them.
use serde_json::Value;
use vs_ui::picker::Pair;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind { Switch, Number, Choice, Text, Area, Button, Radio, Words, Colour }
/// How words look.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Look { #[default] Plain, Status, Help, Mono }

#[derive(Clone, Debug, PartialEq)]
pub struct Cell {
    /// Python's name of the control
    pub id: &'static str,
    pub kind: Kind,
    pub text: String,
    pub on: bool,
    pub value: f64,
    ends: (f64, f64),
    pub least: f64,
    pub most: f64,
    pub decimals: i32,
    pub step: f64,
    pub unit: &'static str,
    /// shown instead of the least value
    pub special: &'static str,
    /// text and what it stands for
    pub choices: Vec<(String, Value)>,
    pub index: i32,
    /// a list that also takes typed text, which is then in `text`
    pub editable: bool,
    pub enabled: bool,
    pub width: f32,
    pub tip: &'static str,
    pub placeholder: &'static str,
    pub tone: &'static str,
    pub look: Look,
    /// small words over the control
    pub caption: &'static str,
}

impl Cell {
    fn new(id: &'static str, kind: Kind) -> Cell {
        Cell { id, kind, text: String::new(), on: false, value: 0.0, ends: (0.0, 0.0), least: 0.0, most: 0.0, decimals: 0, step: 1.0, unit: "",
               special: "", choices: vec![], index: -1, editable: false, enabled: true, width: 0.0, tip: "", placeholder: "",
               tone: "", look: Look::Plain, caption: "" }
    }
    pub fn tip(self, tip: &'static str) -> Cell {
        Cell { tip, ..self }
    }
    pub fn special(self, special: &'static str) -> Cell {
        Cell { special, ..self }
    }
    pub fn holder(self, placeholder: &'static str) -> Cell {
        Cell { placeholder, ..self }
    }
    pub fn caption(self, caption: &'static str) -> Cell {
        Cell { caption, ..self }
    }
    pub fn look(self, look: Look) -> Cell {
        Cell { look, ..self }
    }
    pub fn wide(self, width: f32) -> Cell {
        Cell { width, ..self }
    }
    pub fn off(self) -> Cell {
        Cell { enabled: false, ..self }
    }
    pub fn editable(self) -> Cell {
        let text = self.choices.get(self.index.max(0) as usize).map_or(String::new(), |c| c.0.clone());
        Cell { editable: true, text, ..self }
    }

    // what Qt's own controls do with a value
    fn set_ends(&mut self, lo: f64, hi: f64) {
        self.ends = (lo, hi);
        self.least = qt_round(lo, self.decimals);
        self.most = qt_round(hi, self.decimals).max(self.least);
        self.value = self.value.clamp(self.least, self.most);
    }
    fn set_value(&mut self, v: f64) {
        self.value = qt_round(v, self.decimals).clamp(self.least, self.most);
    }
    fn set_index(&mut self, i: i32) {
        self.index = if i >= 0 && (i as usize) < self.choices.len() { i } else { -1 };
        if self.editable {
            self.text = if self.index < 0 { String::new() } else { self.choices[i as usize].0.clone() };
        }
    }
    fn find(&self, v: &Value) -> i32 {
        self.choices.iter().position(|c| vs_core::py::equal(&c.1, v)).map_or(-1, |i| i as i32)
    }
    pub fn data(&self) -> &Value {
        self.choices.get(self.index as usize).map_or(&Value::Null, |c| &c.1)
    }
    /// The words in a drop-down list's field.
    pub fn current(&self) -> String {
        if self.editable { self.text.clone() } else { self.choices.get(self.index as usize).map_or(String::new(), |c| c.0.clone()) }
    }
}

/// `v` with so many decimals, as Qt's number fields round: a tie goes away from zero.
pub fn qt_round(v: f64, decimals: i32) -> f64 {
    let d = decimals.max(0) as usize;
    // every double ends within 1100 decimals; those that matter for a tie do within 60
    let all = format!("{:.*}", d + 60, v.abs());
    let cut = all.len() - 60;
    let head = all[..cut].trim_end_matches('.').to_string();
    let up = all.as_bytes()[cut] >= b'5';
    let mut n: Vec<u8> = head.into_bytes();
    if up {
        let mut i = n.len();
        loop {
            if i == 0 {
                n.insert(0, b'1');
                break;
            }
            i -= 1;
            match n[i] {
                b'.' => {}
                b'9' => n[i] = b'0',
                _ => {
                    n[i] += 1;
                    break;
                }
            }
        }
    }
    let r: f64 = std::str::from_utf8(&n).unwrap_or("0").parse().unwrap_or(0.0);
    if v < 0.0 && r != 0.0 { -r } else { r }
}

pub fn switch(id: &'static str, on: bool) -> Cell {
    Cell { on, ..Cell::new(id, Kind::Switch) }
}
pub fn number(id: &'static str, lo: f64, hi: f64, decimals: i32, step: f64, unit: &'static str) -> Cell {
    let mut c = Cell { decimals, step, unit, width: 130.0, ..Cell::new(id, Kind::Number) };
    c.set_ends(lo, hi);
    c
}
pub fn choice(id: &'static str, items: impl IntoIterator<Item = (impl Into<String>, impl Into<Value>)>, width: f32) -> Cell {
    let choices: Vec<_> = items.into_iter().map(|(t, v)| (t.into(), v.into())).collect();
    Cell { index: if choices.is_empty() { -1 } else { 0 }, choices, width, ..Cell::new(id, Kind::Choice) }
}
pub fn field(id: &'static str, width: f32) -> Cell {
    Cell { width, ..Cell::new(id, Kind::Text) }
}
pub fn button(id: &'static str, text: &str) -> Cell {
    Cell { text: text.into(), ..Cell::new(id, Kind::Button) }
}
pub fn radio(id: &'static str, text: &str, on: bool) -> Cell {
    Cell { text: text.into(), on, ..Cell::new(id, Kind::Radio) }
}
pub fn words(id: &'static str, text: &str, look: Look) -> Cell {
    Cell { text: text.into(), look, ..Cell::new(id, Kind::Words) }
}
pub fn area(id: &'static str) -> Cell {
    Cell { look: Look::Mono, ..Cell::new(id, Kind::Area) }
}
pub fn colour(id: &'static str) -> Cell {
    Cell::new(id, Kind::Colour)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    /// the label at the left, the controls at the right
    Row,
    /// the controls over the whole width, side by side or one below the other
    Wide,
    Stack,
}
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub label: String,
    pub help: String,
    pub shape: Shape,
    pub cells: Vec<Cell>,
    pub shown: bool,
}
#[derive(Clone, Debug, PartialEq)]
pub struct Group {
    pub title: String,
    pub footer: String,
    pub rows: Vec<Row>,
}
impl Group {
    pub fn new(title: &str, footer: &str) -> Group {
        Group { title: title.into(), footer: footer.into(), rows: vec![] }
    }
    fn push(mut self, label: &str, help: &str, shape: Shape, cells: impl IntoIterator<Item = Cell>) -> Group {
        self.rows.push(Row { label: label.into(), help: help.into(), shape, cells: cells.into_iter().collect(), shown: true });
        self
    }
    pub fn row(self, label: &str, help: &str, cells: impl IntoIterator<Item = Cell>) -> Group {
        self.push(label, help, Shape::Row, cells)
    }
    pub fn wide(self, cells: impl IntoIterator<Item = Cell>) -> Group {
        self.push("", "", Shape::Wide, cells)
    }
    pub fn stack(self, cells: impl IntoIterator<Item = Cell>) -> Group {
        self.push("", "", Shape::Stack, cells)
    }
}

#[derive(Clone, Debug, PartialEq, Default)]
pub struct Form {
    pub title: &'static str,
    pub subtitle: &'static str,
    /// what Restore defaults leaves alone
    pub keeps: &'static str,
    /// changes take effect at once, not on Apply or Done
    pub now: bool,
    pub can_restore: bool,
    pub groups: Vec<Group>,
    /// OK and NG, for the cells of `Kind::Colour`
    pub colours: Option<Pair>,
}
impl Form {
    pub fn new(title: &'static str, subtitle: &'static str, groups: Vec<Group>) -> Form {
        Form { title, subtitle, can_restore: true, groups, ..Default::default() }
    }
    pub fn cells(&self) -> impl Iterator<Item = &Cell> {
        self.groups.iter().flat_map(|g| &g.rows).flat_map(|r| &r.cells)
    }
    pub fn has(&self, id: &str) -> bool {
        self.cells().any(|c| c.id == id)
    }
    pub fn at(&self, id: &str) -> &Cell {
        self.cells().find(|c| c.id == id).unwrap_or_else(|| panic!("no control {id:?} on the page {:?}", self.title))
    }
    pub fn at_mut(&mut self, id: &str) -> &mut Cell {
        let title = self.title;
        self.groups.iter_mut().flat_map(|g| &mut g.rows).flat_map(|r| &mut r.cells).find(|c| c.id == id)
            .unwrap_or_else(|| panic!("no control {id:?} on the page {title:?}"))
    }
    /// The row a control is in is shown or hidden.
    pub fn show_row(&mut self, id: &str, on: bool) {
        for r in self.groups.iter_mut().flat_map(|g| &mut g.rows) {
            if r.cells.iter().any(|c| c.id == id) {
                r.shown = on;
            }
        }
    }

    pub fn on(&self, id: &str) -> bool {
        self.at(id).on
    }
    pub fn set_on(&mut self, id: &str, on: bool) {
        self.at_mut(id).on = on;
    }
    pub fn num(&self, id: &str) -> f64 {
        self.at(id).value
    }
    pub fn set_num(&mut self, id: &str, v: f64) {
        self.at_mut(id).set_value(v);
    }
    pub fn set_range(&mut self, id: &str, lo: f64, hi: f64) {
        self.at_mut(id).set_ends(lo, hi);
    }
    pub fn set_most(&mut self, id: &str, hi: f64) {
        let c = self.at_mut(id);
        // QDoubleSpinBox.setMaximum
        let lo = c.ends.0.min(hi);
        c.set_ends(lo, hi);
    }
    pub fn set_decimals(&mut self, id: &str, d: i32) {
        let c = self.at_mut(id);
        c.decimals = d;
        c.set_ends(c.ends.0, c.ends.1);
        c.set_value(c.value);
    }
    pub fn text(&self, id: &str) -> &str {
        &self.at(id).text
    }
    pub fn trimmed(&self, id: &str) -> String {
        vs_core::py::strip(self.text(id)).to_string()
    }
    pub fn set_text(&mut self, id: &str, t: impl Into<String>) {
        self.at_mut(id).text = t.into();
    }
    pub fn data(&self, id: &str) -> &Value {
        self.at(id).data()
    }
    pub fn data_str(&self, id: &str) -> String {
        self.data(id).as_str().unwrap_or("").into()
    }
    pub fn pick(&mut self, id: &str, i: i32) {
        self.at_mut(id).set_index(i);
    }
    /// The entry that stands for `v`; false when there is none.
    pub fn pick_data(&mut self, id: &str, v: &Value) -> bool {
        let c = self.at_mut(id);
        let i = c.find(v);
        if i >= 0 {
            c.set_index(i);
        }
        i >= 0
    }
    /// ...else the first.
    pub fn pick_or_first(&mut self, id: &str, v: &Value) {
        let c = self.at_mut(id);
        c.set_index(c.find(v).max(0));
    }
    /// ...else it is added.
    pub fn pick_or_add(&mut self, id: &str, v: &str) {
        let c = self.at_mut(id);
        if c.find(&v.into()) < 0 {
            c.choices.push((v.into(), v.into()));
        }
        c.set_index(c.find(&v.into()));
    }
    pub fn say(&mut self, id: &str, text: impl Into<String>, tone: &'static str) {
        let c = self.at_mut(id);
        c.text = text.into();
        c.tone = tone;
    }
    pub fn enable(&mut self, id: &str, on: bool) {
        self.at_mut(id).enabled = on;
    }
}
