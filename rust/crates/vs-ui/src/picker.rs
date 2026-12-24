//! The rules of ui/accent_picker.py: recent colours, and two pickers (OK and
//! NG) of which neither may take the other's colour. The control is
//! ColourPicker in slint/picker.slint; `bind_colours!` joins the two.
use crate::design::solid_hex;
use slint::Color;

/// Windows' own accent colours, 8 per row, as Settings shows them.
#[rustfmt::skip]
pub const WINDOWS_COLOURS: [&str; 48] = [
    "#FFB900", "#FF8C00", "#F7630C", "#CA5010", "#DA3B01", "#EF6950", "#D13438", "#FF4343",
    "#E74856", "#E81123", "#EA005E", "#C30052", "#E3008C", "#BF0077", "#C239B3", "#9A0089",
    "#0078D7", "#0063B1", "#8E8CD8", "#6B69D6", "#8764B8", "#744DA9", "#B146C2", "#881798",
    "#0099BC", "#2D7D9A", "#00B7C3", "#038387", "#00B294", "#018574", "#00CC6A", "#10893E",
    "#7A7574", "#5D5A58", "#68768A", "#515C6B", "#567C73", "#486860", "#498205", "#107C10",
    "#767676", "#4C4A48", "#69797E", "#4A5459", "#647C64", "#525E54", "#847545", "#7E735F",
];
pub const RECENT_MAX: usize = 6;

#[derive(Clone, Debug, PartialEq)]
pub struct Picker {
    /// "OK" / "NG": named in the other picker's hints
    pub name: String,
    colour: String,
    recent: Vec<String>,
    blocked: Option<String>,
    blocked_by: String,
}

impl Picker {
    pub fn new(colour: &str, defaults: &[&str], name: &str) -> Picker {
        let colour = solid_hex(colour).unwrap_or_else(|| WINDOWS_COLOURS[16].into());
        let mut p = Picker { name: name.into(), colour: colour.clone(), recent: vec![], blocked: None, blocked_by: String::new() };
        for c in defaults.iter().filter_map(|c| solid_hex(c)).chain([colour]) {
            p.remember(c);
        }
        p
    }
    fn remember(&mut self, c: String) {
        self.recent.retain(|r| *r != c);
        self.recent.insert(0, c);
        self.recent.truncate(RECENT_MAX);
    }
    pub fn colour(&self) -> &str {
        &self.colour
    }
    pub fn recent(&self) -> &[String] {
        &self.recent
    }
    pub fn blocked(&self) -> (Option<&str>, &str) {
        (self.blocked.as_deref(), &self.blocked_by)
    }
    fn take(&mut self, c: &str) -> Option<bool> {
        let c = solid_hex(c).filter(|c| Some(c) != self.blocked.as_ref())?;
        let moved = c != self.colour;
        self.colour = c.clone();
        if !self.recent.contains(&c) {
            self.remember(c);
        }
        Some(moved)
    }
    /// The user picks a colour. True when it changed.
    pub fn pick(&mut self, c: &str) -> bool {
        self.take(c).unwrap_or(false)
    }
    /// Shows `c` as chosen. False when it is not a solid colour or the other
    /// picker has it.
    pub fn set_colour(&mut self, c: &str) -> bool {
        self.take(c).is_some()
    }
    /// Greys out a colour: the other picker has taken it.
    pub fn block(&mut self, c: Option<&str>, by: &str) {
        self.blocked = c.and_then(solid_hex);
        self.blocked_by = by.into();
    }
}

/// Two pickers of which each greys out the other's colour.
#[derive(Clone, Debug, PartialEq)]
pub struct Pair(pub Picker, pub Picker);

impl Pair {
    pub fn new(a: Picker, b: Picker) -> Pair {
        let mut p = Pair(a, b);
        p.join();
        p
    }
    fn join(&mut self) {
        let (a, b) = (self.0.clone(), self.1.clone());
        self.0.block(Some(&b.colour), &b.name);
        self.1.block(Some(&a.colour), &a.name);
    }
    fn of(&mut self, second: bool) -> &mut Picker {
        if second { &mut self.1 } else { &mut self.0 }
    }
    pub fn pick(&mut self, second: bool, c: &str) -> bool {
        let changed = self.of(second).pick(c);
        self.join();
        changed
    }
    pub fn set_colour(&mut self, second: bool, c: &str) -> bool {
        let ok = self.of(second).set_colour(c);
        self.join();
        ok
    }
    /// Both at once (saved settings), so that swapped colours load; the second
    /// takes `fallback_b` when both are the same.
    pub fn set_pair(&mut self, ca: &str, cb: &str, fallback_b: &str) {
        let ca = solid_hex(ca).unwrap_or_else(|| self.0.colour.clone());
        let mut cb = solid_hex(cb).unwrap_or_else(|| self.1.colour.clone());
        if cb == ca {
            cb = solid_hex(fallback_b).into_iter().chain([self.1.colour.clone()]).chain(WINDOWS_COLOURS.map(String::from)).find(|c| *c != ca).unwrap();
        }
        self.0.block(None, "");
        self.1.block(None, "");
        self.0.set_colour(&ca);
        self.1.set_colour(&cb);
        self.join();
    }
}

pub fn windows_colours() -> Vec<Color> {
    WINDOWS_COLOURS.iter().map(|c| crate::design::from_hex(c)).collect()
}
