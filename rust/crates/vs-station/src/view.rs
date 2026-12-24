//! Everything a window shows, as plain values with Python's texts.
use crate::words::{Reason, Tone};
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct View {
    /// the window's title
    pub title: String,
    pub app: Option<String>,
    pub app_name: String,
    /// several jobs in one folder; else a single model
    pub is_job_app: bool,
    pub jobs: Vec<JobRow>,
    pub banner: Banner,
    /// the failed checks, lowest value first, and the panel's title
    pub failed: Vec<Reason>,
    pub failed_title: String,
    pub counts: Counts,
    pub queue: Queue,
    /// the board panel; None when it is hidden
    pub board: Option<Board>,
    pub barcode: Barcode,
    /// what became of the last board's XML
    pub xml: Xml,
    /// the line connection in the status bar, empty when it is off
    pub line: String,
    pub line_tone: Tone,
    pub running: bool,
    pub continuous: bool,
    pub parallel: bool,
    /// engines and networks are still being made ready
    pub warming: bool,
    /// the status bar's words about that
    pub engine: String,
    /// Run teaches the model instead of inspecting
    pub teach_mode: bool,
    pub operator_mode: bool,
    pub operator: String,
    /// any job has unsaved edits
    pub dirty: bool,
    /// the running board's light, scanner and cameras
    pub devices: Vec<Device>,
}
#[derive(Debug, Clone, Default, PartialEq)]
pub struct JobRow {
    pub pid: String,
    pub name: String,
    pub dirty: bool,
    /// "Accept", "Reject" or empty
    pub result: &'static str,
    pub tone: Tone,
    pub cycle: String,
    pub tip: String,
    pub tile: Tile,
    /// what Undo and Redo would do ("add ocv_1"); None when nothing
    pub undo: Option<String>,
    pub redo: Option<String>,
    pub uses_camera: bool,
    /// its editors or the Run view label only the failures
    pub tags_only_failures: bool,
}
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Tile {
    pub tone: Tone,
    pub badge: String,
    pub status: String,
}
/// The verdict in words.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Banner {
    pub tone: Tone,
    pub word: String,
    pub text: String,
    pub sub: String,
    pub cycle_ms: Option<f64>,
}
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Counts {
    pub accept: u64,
    pub reject: u64,
    /// "98.5%" or "-", and its colour (None: plain)
    pub yield_text: String,
    pub yield_tone: Option<Tone>,
    /// the last cycle, "85 ms" or "-"
    pub cycle: String,
    /// the status bar's line
    pub line: String,
}
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Queue {
    /// the columns: Time, Inspection, Result, Cycle, Failed checks, (Barcode), posted items
    pub heads: Vec<String>,
    /// the same for `failures`: Barcode only when one of its rows has a code
    pub failure_heads: Vec<String>,
    /// posted items by their full name, for the headings' hints
    pub posted: Vec<String>,
    /// newest first
    pub all: Arc<Vec<QueueRow>>,
    pub failures: Arc<Vec<QueueRow>>,
}
#[derive(Debug, Clone, Default, PartialEq)]
pub struct QueueRow {
    /// stays with its run, for a selection that follows it and for
    /// `Controller::queue_picture`
    pub key: u64,
    pub pid: String,
    pub passed: bool,
    /// one text for each heading
    pub cells: Vec<String>,
}
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Board {
    pub title: String,
    pub count: String,
    pub done: usize,
    pub of: usize,
    pub tone: Tone,
    /// what comes next, or the board's verdict
    pub next: String,
    /// waiting or inspecting: the ring turns
    pub spin: bool,
    pub chips: Vec<Chip>,
    /// the three buttons; hidden once the board is done
    pub open: bool,
    pub capture: String,
    pub can_capture: bool,
    pub undo: String,
    pub can_undo: bool,
    pub can_cancel: bool,
}
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Chip {
    pub name: String,
    /// "todo", "now", "busy", "pass" or "fail", as `BoardCycle::state_of`
    pub state: &'static str,
}
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Barcode {
    pub visible: bool,
    pub enabled: bool,
    /// a job reads the code with the camera: no scan is asked for
    pub camera: bool,
    pub field: String,
    pub text: String,
    pub tone: Tone,
    /// "Rule: ..."
    pub rule: String,
    /// the last code's picture folder, empty when there is none
    pub folder: String,
    pub at: Loop,
}
/// Where the board loop is: Read code, Take jobs, Result, Next board.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Loop {
    /// off, camera, finding, error, wait, scanning, held, board or busy
    pub stage: &'static str,
    /// the step, from 0; None: none of them
    pub step: Option<usize>,
    pub text: String,
    pub held: Option<String>,
    pub auto: bool,
    /// the Scan button is shown, and can be pressed
    pub button: bool,
    pub can_scan: bool,
    pub can_read_again: bool,
}
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Xml {
    pub code: String,
    /// "written", "failed", "off", or empty before the first board
    pub state: &'static str,
    pub paths: Vec<PathBuf>,
    pub error: String,
}
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Device {
    /// "cam0", "light" or "scanner"
    pub key: String,
    pub icon: &'static str,
    pub label: String,
    /// "ok", "error" or "idle"
    pub state: &'static str,
    pub detail: String,
}
/// The production history for the period shown, as the page's two tables.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct History {
    pub jobs: Vec<HistoryJob>,
    /// job, check, how often it failed: most first
    pub failing: Vec<(String, String, i64)>,
}
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HistoryJob {
    pub name: String,
    pub total: i64,
    pub passed: i64,
    /// "98.5%" or "-"
    pub yield_text: String,
    /// the average cycle or "-"
    pub cycle: String,
}
