//! What the station tells a window, and what it asks one.
use crate::view::View;
use crate::words::Tone;
use serde_json::Value;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use vs_core::py::Dict;
use vs_cv::Mat;
use vs_engine::Inspection;

/// One inspection of one job.
#[derive(Default)]
pub struct RunResult {
    /// Python's result dictionary: id, verdict, total_ms, tools, barcode,
    /// barcode_ng, aborted, saved_paths...
    pub json: Arc<Value>,
    /// the picture inspected, corrected for the lens
    pub input: Option<Mat>,
    /// each check's own picture, by its name
    pub images: HashMap<String, Mat>,
    /// each check's further pictures: (record name, picture)
    pub records: HashMap<String, Vec<(String, Mat)>>,
}
impl RunResult {
    pub fn of(i: Inspection) -> RunResult {
        RunResult { json: Arc::new(i.json), input: Some(i.input), images: i.images, records: i.records }
    }
    pub fn passed(&self) -> bool {
        self.json["verdict"] == "PASS"
    }
    pub fn total_ms(&self) -> f64 {
        self.json["total_ms"].as_f64().unwrap_or(0.0)
    }
    pub fn tools(&self) -> &[Value] {
        self.json["tools"].as_array().map_or(&[], Vec::as_slice)
    }
    pub fn text(&self, k: &str) -> &str {
        crate::words::text(&self.json, k)
    }
}

/// Sent from any thread, one at a time and in order, never with a lock held:
/// a listener may call the controller.
#[derive(Clone)]
pub enum Event {
    /// something on the screen changed: the whole of it, as `Controller::view()`
    Changed(Arc<View>),
    /// the status bar's line, for so many ms (0: until the next)
    Status { text: String, ms: u32 },
    /// a box with one button; `Tone::Idle` information, `Tone::Warn` a warning
    Message { tone: Tone, title: String, text: String },
    Beep,
    /// a job was inspected
    Result { pid: String, result: Arc<RunResult> },
    /// a job was not inspected: neither a pass nor a fail
    NotInspected { pid: String, why: String },
    RunFinished,
    /// every check run on the job's own teach picture, while it is edited
    Preview { pid: String, result: Arc<RunResult> },
    /// another application is open, or this one was read again
    Opened { app: String },
    /// a job's recipe, picture or source changed: its editors show it again.
    /// Unsaved or not is in the view.
    JobChanged { pid: String },
    /// close these jobs' editors; all when None
    CloseEditors { pids: Option<Vec<String>> },
    /// this part's code was read by the camera
    CodeRead { code: String },
    /// Windows Firewall keeps the camera's pictures out: ask, then
    /// `Controller::allow_firewall()`
    AskFirewall,
    /// settings of this group were changed by the program itself:
    /// "light", "camera", "barcode"
    Settings(&'static str),
    /// how the scanner's search goes, for the settings page
    Scanner(String),
}

/// Something only a person can say. The command that returned it has done
/// nothing yet: call it again with the answer added to `Said`; closing the
/// question without an answer means not calling it again.
#[derive(Debug, Clone, PartialEq)]
pub struct Ask {
    pub q: Q,
    pub title: String,
    pub text: String,
    pub kind: AskKind,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Q {
    /// unsaved edits: `Save` or `Discard`
    Unsaved,
    /// a board not finished yet would be dropped: `Yes`
    DropBoard,
    /// a draft from before a crash: `Yes` restores it, `No` deletes it
    Draft,
    /// really do it: `Yes`
    Sure,
    /// a name: `Text`
    Name,
    /// `Text`
    Password,
}
#[derive(Debug, Clone, PartialEq)]
pub enum AskKind {
    /// Yes and No; No is the default
    YesNo,
    /// Yes, No and Cancel; Cancel is the default
    YesNoCancel,
    /// Save, Discard and Cancel; Save is the default
    SaveDiscard,
    /// a line of text, this to begin with
    Text { value: String, secret: bool },
}
#[derive(Debug, Clone, PartialEq)]
pub enum Answer {
    Yes,
    No,
    Save,
    Discard,
    Text(String),
}
/// The answers given so far.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Said(Vec<(Q, Answer)>);
impl Said {
    pub fn nothing() -> Said {
        Said::default()
    }
    pub fn with(mut self, q: Q, a: Answer) -> Said {
        self.0.retain(|x| x.0 != q);
        self.0.push((q, a));
        self
    }
    pub fn yes(self, q: Q) -> Said {
        self.with(q, Answer::Yes)
    }
    pub fn text(self, q: Q, t: &str) -> Said {
        self.with(q, Answer::Text(t.into()))
    }
    pub fn get(&self, q: Q) -> Option<&Answer> {
        self.0.iter().find(|x| x.0 == q).map(|x| &x.1)
    }
    pub(crate) fn text_of(&self, q: Q) -> Option<String> {
        match self.get(q)? {
            Answer::Text(t) => Some(t.clone()),
            _ => None,
        }
    }
}
pub type Asked<T> = Result<T, Ask>;
impl Ask {
    pub(crate) fn new(q: Q, kind: AskKind, title: &str, text: impl Into<String>) -> Ask {
        Ask { q, kind, title: title.into(), text: text.into() }
    }
}

/// The first picture of a good part, for a new application or job.
#[derive(Clone)]
pub struct FirstPicture {
    pub image: Mat,
    /// recipe keys that come with it: image source, light level, exposure
    pub extra: Dict,
    /// said in the status bar once it is used
    pub message: String,
}
/// What a check added to a recipe is called, and what it learned.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Added {
    pub id: String,
    pub message: String,
}
/// A job as it is now, unsaved edits included. Cheap to get: pictures and
/// recipe are shared, not copied.
#[derive(Clone)]
pub struct JobNow {
    pub pid: String,
    pub name: String,
    pub folder: PathBuf,
    pub spec: Arc<Dict>,
    pub reference: Option<Mat>,
    pub dirty: bool,
    /// the last run, None before the first
    pub last: Option<Arc<RunResult>>,
    /// the newest run on its teach picture
    pub preview: Option<Arc<RunResult>>,
    /// where its pictures come from, as `ImageSource::to_spec`
    pub source: Value,
    /// ...in words
    pub source_text: String,
    /// the picture taken last, inspected or not
    pub current: Option<Mat>,
    /// its own trained network confirms the checks
    pub trained: bool,
}
