//! Words for someone who did not build the job: the steps of setting up an
//! inspection (GuidePanel) and the question a check answers (CheckPicker).
use serde_json::Value;
use vs_core::schema;
use vs_station::words::text;

const STEPS: [(&str, &str); 5] = [
    ("Reference picture", "This is a picture of a good part. Every check is drawn on it."),
    ("Locate the part", "Add the 'Locate part' check and drag its box around something that never changes - a corner, a logo, a hole. The other checks follow it."),
    ("Add checks", "Press Add a check. Drag the blue box over the feature, then say what to expect on the right."),
    ("Test it", "Press Run (F5). Each check shows PASS or FAIL in the list; click one to see why."),
    ("Save, then switch to Run", "Press Ctrl+S to save. The Run view inspects parts from the camera or a folder of pictures."),
];

#[derive(Debug, Clone, PartialEq)]
pub struct Step {
    pub text: String,
    /// "done", "now" or "todo"
    pub state: &'static str,
}
#[derive(Debug, Clone, PartialEq)]
pub struct Guide {
    pub title: String,
    /// the steps that show
    pub steps: Vec<Step>,
    pub hint: &'static str,
    /// "add", "run" or "save", and the button's words
    pub action: Option<(&'static str, &'static str)>,
}
/// Read from the job: a step is ticked when the job shows it done.
pub fn guide(tools: &[Value], ran: bool, dirty: bool) -> Guide {
    let locate = tools.iter().any(|t| text(t, "type") == "align");
    let checks = tools.iter().filter(|t| text(t, "type") != "align").count();
    let done = [true, locate, checks > 0, ran, ran && !dirty];
    let now = done.iter().position(|d| !d);
    // once there are checks only the step in hand shows: their list needs the room
    let compact = checks > 0;
    let steps = STEPS.iter().enumerate().filter(|(i, _)| !compact || Some(*i) == now).map(|(i, (name, _))| {
        if done[i] {
            Step { text: format!("\u{2713}   {name}"), state: "done" }
        } else if Some(i) == now {
            Step { text: format!("\u{2192}   {}.  {name}", i + 1), state: "now" }
        } else {
            Step { text: format!("{}.  {name}", i + 1), state: "todo" }
        }
    }).collect();
    Guide {
        title: match now {
            Some(i) if compact => format!("Setting up: step {} of 5", i + 1),
            _ if compact => "Inspection set up".into(),
            _ => "Setting up this inspection".into(),
        },
        steps,
        hint: now.map_or("All set. Switch to Run to inspect parts - or add more checks.", |i| STEPS[i].1),
        action: match now {
            Some(1 | 2) => Some(("add", "Add a check")),
            Some(3) => Some(("run", "Run now  (F5)")),
            Some(4) => Some(("save", "Save  (Ctrl+S)")),
            _ => None,
        },
    }
}

/// A check to choose.
#[derive(Debug, Clone, PartialEq)]
pub struct Card {
    pub ty: String,
    pub name: String,
    pub why: String,
}
#[derive(Debug, Clone, PartialEq)]
pub struct Question {
    pub ask: String,
    pub about: String,
    pub cards: Vec<Card>,
}
fn list(v: &Value) -> impl Iterator<Item = &Value> {
    v.as_array().into_iter().flatten()
}
fn st(v: &Value) -> &str {
    v.as_str().unwrap_or("")
}
fn card(ty: &str) -> Option<Card> {
    let l = schema::tables()["labels"].get(ty)?;
    Some(Card { ty: ty.into(), name: st(&l[0]).into(), why: st(&l[1]).into() })
}
/// The questions with the checks that fit the words typed; those left empty
/// are gone. An advanced check shows when asked for, or found by its name.
pub fn questions(typed: &str, advanced: bool) -> Vec<Question> {
    let words = vs_core::py::strip(typed).to_lowercase();
    let rare = &schema::tables()["advanced_types"];
    list(&schema::tables()["questions"]).map(|q| Question {
        ask: st(&q[0]).into(),
        about: st(&q[1]).into(),
        cards: list(&q[2]).filter_map(|ty| card(st(ty))).filter(|c| {
            let named = c.name.to_lowercase().contains(&words);
            if !advanced && list(rare).any(|r| r == c.ty.as_str()) {
                return !words.is_empty() && named;
            }
            named || c.why.to_lowercase().contains(&words) || c.ty.contains(&words)
        }).collect(),
    }).filter(|q| !q.cards.is_empty()).collect()
}
/// What Enter takes: the first whose name has the words, else the first.
pub fn first(shown: &[Question], typed: &str) -> Option<String> {
    let words = vs_core::py::strip(typed).to_lowercase();
    let all = || shown.iter().flat_map(|q| &q.cards);
    all().find(|c| !words.is_empty() && c.name.to_lowercase().contains(&words)).or_else(|| all().next()).map(|c| c.ty.clone())
}
/// Every check by category, for the Add Tool menu: (group, checks).
pub fn catalogue() -> Vec<(String, Vec<Card>)> {
    list(&schema::tables()["groups"]).map(|g| (st(&g[0]).to_string(), list(&g[1]).filter_map(|t| card(st(t))).collect())).collect()
}
