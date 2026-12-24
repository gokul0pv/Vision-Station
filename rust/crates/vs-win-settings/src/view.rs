//! From the pages' data to what Slint shows. A row or control is written into
//! the models only when it differs, so the field being typed in stays.
use crate::form::{Cell, Form, Kind, Look, Row, Shape};
use crate::ui::{CellKind, CellView, ColourView, GroupView, Look as Shown, RowView, Swatch};
use slint::{Model, ModelRc, SharedString, VecModel};
use std::rc::Rc;
use vs_ui::design::from_hex;
use vs_ui::picker::{Pair, Picker, WINDOWS_COLOURS};

/// The models of one page.
#[derive(Clone, Default)]
pub struct Models {
    pub groups: Rc<VecModel<GroupView>>,
    pub colours: Rc<VecModel<ColourView>>,
}

fn cell(c: &Cell, label: &str, old: Option<&CellView>) -> CellView {
    let same = |m: &ModelRc<SharedString>| m.row_count() == c.choices.len() && m.iter().zip(&c.choices).all(|(a, b)| a == b.0);
    CellView {
        id: c.id.into(),
        kind: match c.kind {
            Kind::Switch => CellKind::Switch,
            Kind::Number => CellKind::Number,
            Kind::Choice => CellKind::Choice,
            Kind::Text => CellKind::Text,
            Kind::Area => CellKind::Area,
            Kind::Button => CellKind::Button,
            Kind::Radio => CellKind::Radio,
            Kind::Words => CellKind::Words,
            Kind::Colour => CellKind::Colour,
        },
        look: match c.look {
            Look::Plain => Shown::Plain,
            Look::Status => Shown::Status,
            Look::Help => Shown::Help,
            Look::Mono => Shown::Mono,
        },
        text: c.text.as_str().into(), on: c.on, value: c.value as f32, minimum: c.least as f32, maximum: c.most as f32, step: c.step as f32,
        decimals: c.decimals, unit: c.unit.into(), special: c.special.into(),
        choices: match old {
            Some(o) if same(&o.choices) => o.choices.clone(),
            _ => ModelRc::new(c.choices.iter().map(|c| SharedString::from(&c.0)).collect::<VecModel<_>>()),
        },
        index: c.index, editable: c.editable, enabled: c.enabled, wide: c.width, tip: c.tip.into(), placeholder: c.placeholder.into(),
        tone: c.tone.into(), caption: c.caption.into(), label: if label.is_empty() { c.caption } else { label }.into(),
    }
}
fn row(r: &Row, first: bool, old: Option<&RowView>) -> RowView {
    let cells = match old {
        Some(o) => o.cells.clone(),
        None => ModelRc::new(VecModel::<CellView>::default()),
    };
    let m = cells.as_any().downcast_ref::<VecModel<CellView>>().expect("made here");
    for (i, c) in r.cells.iter().enumerate() {
        let was = m.row_data(i);
        let new = cell(c, &r.label, was.as_ref());
        match was {
            None => m.push(new),
            Some(w) if w != new => m.set_row_data(i, new),
            _ => {}
        }
    }
    let stretches = |c: &Cell| match c.kind {
        Kind::Words => c.look != Look::Plain,
        Kind::Text => c.width == 0.0,
        k => k == Kind::Area,
    };
    let fill = !r.cells.iter().any(stretches);
    let tall = r.cells.iter().any(|c| c.kind == Kind::Colour);
    RowView { label: r.label.as_str().into(), help: r.help.as_str().into(), wide: r.shape != Shape::Row, stack: r.shape == Shape::Stack, shown: r.shown,
              first, tall, fill, cells }
}
fn put<T: Clone + PartialEq + 'static>(m: &VecModel<T>, i: usize, new: T) {
    match m.row_data(i) {
        None => m.push(new),
        Some(w) if w != new => m.set_row_data(i, new),
        _ => {}
    }
}
fn colour(p: &Picker) -> ColourView {
    let (taken, by) = p.blocked();
    let swatch = |hex: &str| Swatch {
        colour: from_hex(hex), hex: hex.into(), ink: vs_ui::design::ink_on(from_hex(hex)),
        blocked_by: if taken == Some(hex) { if by.is_empty() { "the other result" } else { by } } else { "" }.into(),
    };
    ColourView {
        colour: from_hex(p.colour()), hex: p.colour().into(), ink: vs_ui::design::ink_on(from_hex(p.colour())), name: p.name.as_str().into(),
        recent: ModelRc::new(p.recent().iter().map(|c| swatch(c)).collect::<VecModel<_>>()),
        swatches: ModelRc::new(WINDOWS_COLOURS.iter().map(|c| swatch(c)).collect::<VecModel<_>>()),
    }
}

impl Models {
    /// `was`: what `f` was the last time, for the colours.
    pub fn show(&self, f: &Form, was: Option<&Pair>) {
        for (i, g) in f.groups.iter().enumerate() {
            let old = self.groups.row_data(i);
            let rows = old.map_or_else(|| ModelRc::new(VecModel::<RowView>::default()), |g| g.rows);
            let m = rows.as_any().downcast_ref::<VecModel<RowView>>().expect("made here");
            // the first row that is seen has no line above it
            let top = g.rows.iter().position(|r| r.shown);
            for (k, r) in g.rows.iter().enumerate() {
                put(m, k, row(r, Some(k) == top, m.row_data(k).as_ref()));
            }
            put(&self.groups, i, GroupView { title: g.title.as_str().into(), footer: g.footer.as_str().into(), rows });
        }
        if let Some(p) = f.colours.as_ref().filter(|p| Some(*p) != was) {
            self.colours.set_vec(vec![colour(&p.0), colour(&p.1)]);
        }
    }
}
