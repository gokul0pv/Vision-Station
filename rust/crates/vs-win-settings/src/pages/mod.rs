//! The pages of settings_dialog.py without a window: their controls, what
//! they load and save, their words and which controls can be used.
mod barcode;
mod camera;
mod general;
mod light;
mod line;
mod results;
mod security;
mod xml;

pub use barcode::BarcodePage;
pub use camera::CameraPage;
pub use general::{GeneralNow, GeneralPage};
pub use light::{LightNow, LightPage};
pub use line::LinePage;
pub use results::ResultsPage;
pub use security::SecurityPage;
pub use xml::XmlPage;

use crate::form::*;
use serde_json::{json, Value};
use vs_core::py::Dict;

/// What the user did to a control.
#[derive(Clone, Debug, PartialEq)]
pub enum Edit {
    On(bool),
    Number(f64),
    Pick(i32),
    Text(String),
    Click,
    /// a colour, #RRGGBB
    Colour(String),
}
/// What a page needs done outside itself: the window does it.
#[derive(Clone, Debug, PartialEq)]
pub enum Do {
    Theme(String),
    Glass(bool),
    Advanced(bool),
    Parallel(bool),
    Training(bool),
    TrainingSize(String),
    Vivid(bool),
    CheckInstallation,
    LoadCamera(i64),
    FindCameras,
    Connect,
    Live,
    AllowFirewall,
    KeepAddress,
    /// measure white; also save the gains
    Balance { save: bool },
    FindLight,
    TestLight(bool),
    /// a moment after the last change
    SendLevel,
    /// a folder for this field
    Browse(&'static str),
    Open(String),
    /// any colour, for this picker
    MixColour(&'static str),
    OperatorMode,
    Password,
}

/// Puts what the user did into the control itself, as Qt has done before it
/// tells anyone. False when nothing changed.
pub fn put(f: &mut Form, id: &str, e: &Edit) -> bool {
    let before = f.at(id).clone();
    match e {
        Edit::On(on) if f.at(id).kind == Kind::Radio => {
            if *on {
                let others: Vec<_> = f.groups.iter().flat_map(|g| &g.rows).find(|r| r.cells.iter().any(|c| c.id == id)).unwrap().cells.iter()
                    .filter(|c| c.kind == Kind::Radio).map(|c| c.id).collect();
                for o in others {
                    f.set_on(o, o == id);
                }
            }
        }
        Edit::On(on) => f.set_on(id, *on),
        Edit::Number(v) => f.set_num(id, *v),
        Edit::Pick(i) => f.pick(id, *i),
        Edit::Text(t) => f.set_text(id, t.as_str()),
        Edit::Colour(c) => {
            let second = id.starts_with("ng");
            return f.colours.as_mut().is_some_and(|p| p.pick(second, c));
        }
        Edit::Click => return true,
    }
    *f.at(id) != before
}

fn yes(d: &Dict, k: &str, default: bool) -> bool {
    d.get(k).map_or(default, |v| vs_core::py::truthy(Some(v)))
}
fn string(d: &Dict, k: &str) -> String {
    vs_core::py::str_or_empty(d.get(k))
}
fn whole(d: &Dict, k: &str, or: i64) -> i64 {
    vs_core::py::int_or(d.get(k), or).unwrap_or(or)
}
fn dict(v: Value) -> Dict {
    match v {
        Value::Object(o) => o,
        _ => Dict::new(),
    }
}
fn list(items: &[(&str, &str)]) -> Vec<(String, Value)> {
    items.iter().map(|(t, v)| (t.to_string(), json!(v))).collect()
}
