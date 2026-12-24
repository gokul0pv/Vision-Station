//! The icons of ui/icons.py as outlines (assets/icons.tsv, made by
//! tools/record_design.py): Phosphor, MIT licence, and three drawn ones.
use std::collections::HashMap;
use std::sync::OnceLock;

pub struct Art {
    /// of `fill`. None: the ink; else this colour
    pub colour: Option<u32>,
    pub fill: &'static str,
    /// width of the lines on the 24 x 24 grid
    pub line: f32,
    pub ink_stroke: &'static str,
    pub accent_stroke: &'static str,
    pub accent_fill: &'static str,
    /// the ink's lines lie over the accent's
    pub ink_on_top: bool,
}

fn all() -> &'static HashMap<&'static str, Art> {
    static ALL: OnceLock<HashMap<&'static str, Art>> = OnceLock::new();
    ALL.get_or_init(|| {
        let mut m = HashMap::new();
        for line in include_str!("../assets/icons.tsv").lines() {
            let f: Vec<&str> = line.split('\t').collect();
            let colour = f[1].strip_prefix('#').and_then(|h| u32::from_str_radix(h, 16).ok()).map(|c| c | 0xFF00_0000);
            // "accent": the whole glyph follows the theme's accent
            let (fill, accent_fill) = if f[1] == "accent" { ("", f[2]) } else { (f[2], f[5]) };
            m.insert(f[0], Art { colour, fill, line: f.get(6).and_then(|w| w.parse().ok()).unwrap_or(1.7), ink_stroke: f[3], accent_stroke: f[4], accent_fill, ink_on_top: f.get(7).is_some_and(|t| !t.is_empty()) });
        }
        m
    })
}

/// An action's icon ("save") or a tool type's ("tool:find_circle"; a type
/// without one gets a plain box). None for any other name.
pub fn art(name: &str) -> Option<&'static Art> {
    all().get(name).or_else(|| if name.starts_with("tool:") { all().get("tool:") } else { None })
}

pub fn names() -> Vec<&'static str> {
    let mut v: Vec<_> = all().keys().copied().collect();
    v.sort_unstable();
    v
}
