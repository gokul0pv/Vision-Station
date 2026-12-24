//! Undo/redo for the recipe, by snapshot; edits of one gesture are one step.
//! Port of `core/history.py`. The clock is passed in, in seconds.
pub const COALESCE_SEC: f64 = 0.9;
pub const LIMIT: usize = 100;

pub struct History<T> {
    limit: usize,
    undo: Vec<(String, T)>,
    redo: Vec<(String, T)>,
    last_label: Option<String>,
    last_time: f64,
    muted: bool,
}

impl<T> History<T> {
    pub fn new(limit: usize) -> Self {
        History { limit, undo: vec![], redo: vec![], last_label: None, last_time: 0.0, muted: false }
    }
    pub fn reset(&mut self) {
        self.undo.clear();
        self.redo.clear();
        self.last_label = None;
        self.last_time = 0.0;
    }
    pub fn mute(&mut self, on: bool) {
        self.muted = on;
    }
    /// Call before changing anything, with the state as it is.
    pub fn push(&mut self, label: &str, snapshot: T, now: f64) {
        if self.muted {
            return;
        }
        let same = self.last_label.as_deref() == Some(label);
        if !self.undo.is_empty() && same && now - self.last_time < COALESCE_SEC {
            self.last_time = now;
            return;
        }
        self.undo.push((label.into(), snapshot));
        if self.undo.len() > self.limit {
            self.undo.remove(0);
        }
        self.redo.clear();
        self.last_label = Some(label.into());
        self.last_time = now;
    }
    pub fn break_coalesce(&mut self) {
        self.last_label = None;
    }
    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }
    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }
    pub fn undo_label(&self) -> &str {
        self.undo.last().map_or("", |u| &u.0)
    }
    pub fn redo_label(&self) -> &str {
        self.redo.last().map_or("", |u| &u.0)
    }
    pub fn undo(&mut self, current: T) -> Option<(T, String)> {
        let (label, snap) = self.undo.pop()?;
        self.redo.push((label.clone(), current));
        self.last_label = None;
        Some((snap, label))
    }
    pub fn redo(&mut self, current: T) -> Option<(T, String)> {
        let (label, snap) = self.redo.pop()?;
        self.undo.push((label.clone(), current));
        self.last_label = None;
        Some((snap, label))
    }
}
