//! Colours, sizes and typefaces of vision_station/ui/design.py for code that
//! draws; the windows read the same values from slint/theme.slint
//! (tests/design.rs compares both with Python).
use slint::Color;

/// name, light, dark, and with the glass effect light, dark: 0xAARRGGBB.
#[rustfmt::skip]
pub const PALETTE: [(&str, u32, u32, u32, u32); 43] = [
    ("bg", 0xFFE9EFF4, 0xFF0D1822, 0x00000000, 0x00000000),
    ("bg_alt", 0xFFE1E8EE, 0xFF0A131B, 0x00000000, 0x00000000),
    ("sidebar", 0xFFE9EFF4, 0xFF0D1822, 0x00000000, 0x00000000),
    ("layer", 0xFFFFFFFF, 0xFF12212E, 0xB3FFFFFF, 0x0DFFFFFF),
    ("layer_alt", 0xFFF4F7FA, 0xFF152635, 0x80FFFFFF, 0x4D12212E),
    ("flyout", 0xFFFFFFFF, 0xFF182B3A, 0xBFFFFFFF, 0xB3182B3A),
    ("float", 0xF0FFFFFF, 0xF012212E, 0xE0FFFFFF, 0xD1182B3A),
    ("canvas", 0xFF07090C, 0xFF07090C, 0xFF07090C, 0xFF07090C),
    ("control", 0x0F0E1A24, 0xFF182B3A, 0xB3FFFFFF, 0x0FFFFFFF),
    ("control_hover", 0x170E1A24, 0xFF1E3446, 0x80F9F9F9, 0x14FFFFFF),
    ("control_pressed", 0x210E1A24, 0xFF243D52, 0x4DF9F9F9, 0x08FFFFFF),
    ("control_disabled", 0x080E1A24, 0x0AFFFFFF, 0x4DF9F9F9, 0x0AFFFFFF),
    ("subtle_hover", 0x0D0E1A24, 0x0FFFFFFF, 0x0D0E1A24, 0x0FFFFFFF),
    ("subtle_pressed", 0x170E1A24, 0x1AFFFFFF, 0x170E1A24, 0x1AFFFFFF),
    ("selected", 0x1F0973A8, 0x3822A6E0, 0x1F0973A8, 0x3822A6E0),
    ("segment_bg", 0x120E1A24, 0xFF182B3A, 0x0A000000, 0x0AFFFFFF),
    ("stroke", 0xFFC9D6E2, 0xFF22394C, 0x0F000000, 0x14FFFFFF),
    ("stroke_strong", 0xFFAFC0CF, 0xFF2D4A61, 0x1A000000, 0x1FFFFFFF),
    ("divider", 0xFFD6E0E9, 0xFF1C3142, 0x14000000, 0x14FFFFFF),
    ("input_bottom", 0xFF9DB0C1, 0xFF3E5A72, 0xFF9DB0C1, 0xFF3E5A72),
    ("text", 0xFF0E1A24, 0xFFE8F0F7, 0xFF0E1A24, 0xFFE8F0F7),
    ("text2", 0xFF3E5366, 0xFFA6B8C8, 0xFF3E5366, 0xFFA6B8C8),
    ("text3", 0xFF5C7083, 0xFF6F8597, 0xFF5C7083, 0xFF6F8597),
    ("text_disabled", 0xFFA3B3C1, 0xFF4A6073, 0xFFA3B3C1, 0xFF4A6073),
    ("accent", 0xFF0973A8, 0xFF22A6E0, 0xFF0973A8, 0xFF22A6E0),
    ("accent_hover", 0xFF0B82BE, 0xFF3DB4EA, 0xFF0B82BE, 0xFF3DB4EA),
    ("accent_pressed", 0xFF075D88, 0xFF1A8DC0, 0xFF075D88, 0xFF1A8DC0),
    ("on_accent", 0xFFFFFFFF, 0xFF04121C, 0xFFFFFFFF, 0xFF04121C),
    ("accent_subtle", 0x1F0973A8, 0x2E22A6E0, 0x1F0973A8, 0x2E22A6E0),
    ("accent_text", 0xFF0A6FA1, 0xFF5CC3F0, 0xFF0A6FA1, 0xFF5CC3F0),
    ("ink", 0xFF2A3C4C, 0xFFC9D8E5, 0xFF2A3C4C, 0xFFC9D8E5),
    ("tooltip", 0xFFFFFFFF, 0xFF182B3A, 0xD9FFFFFF, 0xCC182B3A),
    ("scroll", 0x400E1A24, 0x38FFFFFF, 0x400E1A24, 0x38FFFFFF),
    ("scroll_hover", 0x6B0E1A24, 0x66FFFFFF, 0x6B0E1A24, 0x66FFFFFF),
    ("success_bg", 0x242FD46B, 0x242FD46B, 0x242FD46B, 0x242FD46B),
    ("success_text", 0xFF167A3C, 0xFF5BE58C, 0xFF167A3C, 0xFF5BE58C),
    ("critical_bg", 0x1FFF4D4F, 0x29FF4D4F, 0x1FFF4D4F, 0x29FF4D4F),
    ("critical_text", 0xFFC0262A, 0xFFFF7B7C, 0xFFC0262A, 0xFFFF7B7C),
    ("caution_bg", 0x29FFB020, 0x26FFB020, 0x29FFB020, 0x26FFB020),
    ("caution_text", 0xFF8A5700, 0xFFFFC757, 0xFF8A5700, 0xFFFFC757),
    ("success_solid", 0xFF16833A, 0xFF16833A, 0xFF16833A, 0xFF16833A),
    ("critical_solid", 0xFFC42B1C, 0xFFC42B1C, 0xFFC42B1C, 0xFFC42B1C),
    ("caution_solid", 0xFFB35C00, 0xFFB35C00, 0xFFB35C00, 0xFFB35C00),
];
/// Results keep one colour in both modes: dots and outlines, not words.
pub const STATUS: [(&str, u32); 4] = [("pass", 0xFF2FD46B), ("fail", 0xFFFF4D4F), ("warn", 0xFFFFB020), ("idle", 0xFF6F8597)];
/// Text sizes in points.
pub const TYPE: [(&str, f32); 9] = [("caption", 8.0), ("small", 8.75), ("body", 9.75), ("callout", 10.5), ("title3", 12.0), ("title2", 14.0), ("title1", 17.0), ("figure", 14.0), ("verdict", 30.0)];
pub const R_CONTROL: f32 = 5.0;
pub const R_CARD: f32 = 8.0;
pub const R_LARGE: f32 = 10.0;
pub const CONTROL_MIN_H: f32 = 20.0;
pub const ROW_H: f32 = 30.0;
pub const SIDEBAR_ROW_H: f32 = 32.0;
pub const STRIP: f32 = 4.0;
pub const FONTS: [&str; 5] = ["Inter", "SF Pro Text", "SF Pro", "Segoe UI Variable Text", "Segoe UI"];
pub const MONO_FONTS: [&str; 3] = ["SF Mono", "Cascadia Mono", "Consolas"];
/// Milliseconds of a fade, a window opening, a glide, a switch.
pub const MOTION_MS: [u32; 4] = [110, 100, 200, 150];

pub fn argb(v: u32) -> Color {
    Color::from_argb_encoded(v)
}

/// A colour of design.py by its Python name ("critical_text"; "pass" and the
/// other three result markers too). Panics on a name that does not exist.
pub fn colour_of(name: &str, dark: bool, glass: bool) -> Color {
    if let Some(s) = STATUS.iter().find(|s| s.0 == name) {
        return argb(s.1);
    }
    let p = PALETTE.iter().find(|p| p.0 == name).unwrap_or_else(|| panic!("no colour {name:?} in design.rs"));
    argb([p.1, p.2, p.3, p.4][dark as usize + 2 * glass as usize])
}

/// The palette name of a result written as text: tone pass, fail, warn, else idle.
pub fn tone_text(tone: &str) -> &'static str {
    match tone {
        "pass" => "success_text",
        "fail" => "critical_text",
        "warn" => "caution_text",
        _ => "text2",
    }
}

/// Text size in logical pixels.
pub fn type_px(style: &str) -> f32 {
    TYPE.iter().find(|t| t.0 == style).map_or(9.75, |t| t.1) * 96.0 / 72.0
}

/// '#RRGGBB' upper case for a solid colour (#RGB, RRGGBB accepted), else None.
pub fn solid_hex(c: &str) -> Option<String> {
    let h: Vec<char> = c.trim().trim_start_matches('#').chars().collect();
    let h: String = if h.len() == 3 { h.iter().flat_map(|c| [*c, *c]).collect() } else { h.iter().collect() };
    (h.chars().count() == 6 && h.chars().all(|c| c.is_ascii_hexdigit())).then(|| format!("#{}", h.to_uppercase()))
}

/// '#RRGGBB' as a colour; black when it is none.
pub fn from_hex(c: &str) -> Color {
    argb(0xFF00_0000 | solid_hex(c).and_then(|h| u32::from_str_radix(&h[1..], 16).ok()).unwrap_or(0))
}

pub fn to_hex(c: Color) -> String {
    format!("#{:02X}{:02X}{:02X}", c.red(), c.green(), c.blue())
}

/// WCAG contrast ratio of two '#RRGGBB' colours (1.0 to 21.0).
pub fn contrast(fg: &str, bg: &str) -> f64 {
    let lum = |h: &str| {
        let c = from_hex(h);
        let f = |v: u8| {
            let x = v as f64 / 255.0;
            if x <= 0.03928 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) }
        };
        0.2126 * f(c.red()) + 0.7152 * f(c.green()) + 0.0722 * f(c.blue())
    };
    let (a, b) = (lum(fg), lum(bg));
    (a.max(b) + 0.05) / (a.min(b) + 0.05)
}

/// Black or white, whichever reads on `c`.
pub fn ink_on(c: Color) -> Color {
    let y = 0.299 * c.red() as f64 + 0.587 * c.green() as f64 + 0.114 * c.blue() as f64;
    if y > 160.0 { argb(0xFF00_0000) } else { argb(0xFFFF_FFFF) }
}
