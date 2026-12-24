//! Words on the picture: Inter, the application's own typeface, and the PC's
//! fonts for signs it does not have.
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::OnceLock;
use swash::shape::ShapeContext;
use swash::FontRef;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Weight {
    Regular,
    SemiBold,
    Bold,
}
static REGULAR: &[u8] = include_bytes!("../../vs-ui/assets/fonts/Inter-Regular.ttf");
static SEMI: &[u8] = include_bytes!("../../vs-ui/assets/fonts/Inter-SemiBold.ttf");
static BOLD: &[u8] = include_bytes!("../../vs-ui/assets/fonts/Inter-Bold.ttf");

/// Other fonts for signs Inter lacks (Chinese, Japanese, Korean words read
/// from a part, symbols): read when first needed.
fn others() -> &'static [Vec<u8>] {
    static F: OnceLock<Vec<Vec<u8>>> = OnceLock::new();
    F.get_or_init(|| {
        let win = std::env::var("WINDIR").unwrap_or("C:\\Windows".into());
        let names: Vec<String> = if cfg!(windows) {
            ["segoeui.ttf", "seguisym.ttf", "msyh.ttc", "malgun.ttf", "YuGothM.ttc", "tahoma.ttf"].iter()
                .map(|n| format!("{win}\\Fonts\\{n}")).collect()
        } else {
            ["/System/Library/Fonts/Apple Symbols.ttf", "/System/Library/Fonts/Hiragino Sans GB.ttc",
             "/System/Library/Fonts/Supplemental/Arial Unicode.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
                .iter().map(|s| s.to_string()).collect()
        };
        names.iter().filter_map(|n| std::fs::read(n).ok()).filter(|d| FontRef::from_index(d, 0).is_some()).collect()
    })
}
fn font(n: usize) -> FontRef<'static> {
    let data = match n {
        0 => REGULAR,
        1 => SEMI,
        2 => BOLD,
        _ => &others()[n - 3],
    };
    FontRef::from_index(data, 0).expect("a readable font")
}
/// The font that has this sign.
fn font_for(c: char, w: Weight) -> usize {
    let own = w as usize;
    if c.is_control() || c.is_whitespace() || font(own).charmap().map(c) != 0 {
        return own;
    }
    (0..others().len()).find(|i| font(i + 3).charmap().map(c) != 0).map_or(own, |i| i + 3)
}

#[derive(Debug, Clone, Copy)]
pub struct Glyph {
    pub font: usize,
    pub id: u16,
    pub x: f32,
    pub y: f32,
}
#[derive(Debug, Clone, Default)]
pub struct Line {
    pub glyphs: Vec<Glyph>,
    pub width: f32,
    /// each letter's own width and what kerning adds, in letter heights
    steps: Vec<(f64, f64)>,
}
const EM: f32 = 1000.0;

/// The words set in one line, at 1000 pixels a letter; scale it.
fn line(t: &str, w: Weight) -> std::rc::Rc<Line> {
    thread_local! {
        static SHAPE: RefCell<ShapeContext> = RefCell::new(ShapeContext::new());
        static KEPT: RefCell<HashMap<(String, Weight), std::rc::Rc<Line>>> = RefCell::default();
    }
    let key = (t.to_string(), w);
    if let Some(l) = KEPT.with(|k| k.borrow().get(&key).cloned()) {
        return l;
    }
    let mut out = Line::default();
    let mut run = String::new();
    let mut set = |f: usize, run: &mut String| {
        let own = font(f).glyph_metrics(&[]);
        let upem = own.units_per_em() as f64;
        SHAPE.with(|c| {
            let mut c = c.borrow_mut();
            let mut s = c.builder(font(f)).size(EM).build();
            s.add_str(run);
            s.shape_with(|c| {
                for g in c.glyphs {
                    out.glyphs.push(Glyph { font: f, id: g.id, x: out.width + g.x, y: g.y });
                    out.width += g.advance;
                    let w = own.advance_width(g.id) as f64;
                    out.steps.push((w / upem, ((g.advance as f64 * upem / EM as f64).round() - w) / upem));
                }
            });
        });
        run.clear();
    };
    let mut cur = w as usize;
    for c in t.chars() {
        let f = font_for(c, w);
        if f != cur && !run.is_empty() {
            set(cur, &mut run);
        }
        cur = f;
        run.push(c);
    }
    if !run.is_empty() {
        set(cur, &mut run);
    }
    let l = std::rc::Rc::new(out);
    KEPT.with(|k| {
        let mut k = k.borrow_mut();
        if k.len() > 4000 {
            k.clear();
        }
        k.insert(key, l.clone());
    });
    l
}
/// As Qt measures it: letters cut to 1/64 pixel, kerning rounded to it.
pub fn width(t: &str, w: Weight, px: f64) -> f64 {
    line(t, w).steps.iter().map(|s| (s.0 * px * 64.0).floor() + (s.1 * px * 64.0 + 0.5).floor()).sum::<f64>() / 64.0
}
/// How far letters reach above and below the line, for a letter size.
pub fn ascent_descent(px: f64) -> (f64, f64) {
    static M: OnceLock<(f64, f64)> = OnceLock::new();
    let (a, d) = *M.get_or_init(|| {
        let m = font(1).metrics(&[]);
        (m.ascent as f64 / m.units_per_em as f64, m.descent as f64 / m.units_per_em as f64)
    });
    (a * px, d * px)
}

/// The letters' outlines: `f` gets them placed from (x, baseline).
pub fn outline(t: &str, w: Weight, px: f32, x: f32, baseline: f32) -> Option<tiny_skia::Path> {
    use swash::scale::ScaleContext;
    use swash::zeno::{PathData, Verb};
    type Kept = HashMap<(usize, u16), std::rc::Rc<Vec<(Verb, Vec<(f32, f32)>)>>>;
    thread_local! {
        static SCALE: RefCell<ScaleContext> = RefCell::new(ScaleContext::new());
        static KEPT: RefCell<Kept> = RefCell::default();
    }
    let l = line(t, w);
    let k = px / EM;
    let mut b = tiny_skia::PathBuilder::new();
    for g in &l.glyphs {
        let shape = KEPT.with(|kept| {
            kept.borrow_mut().entry((g.font, g.id)).or_insert_with(|| SCALE.with(|s| {
                let mut s = s.borrow_mut();
                let mut sc = s.builder(font(g.font)).size(EM).hint(false).build();
                let mut v = Vec::new();
                if let Some(o) = sc.scale_outline(g.id) {
                    for c in o.path().commands() {
                        use swash::zeno::Command as C;
                        let q = |p: swash::zeno::Vector| (p.x, p.y);
                        v.push(match c {
                            C::MoveTo(a) => (Verb::MoveTo, vec![q(a)]),
                            C::LineTo(a) => (Verb::LineTo, vec![q(a)]),
                            C::QuadTo(a, b) => (Verb::QuadTo, vec![q(a), q(b)]),
                            C::CurveTo(a, b, c) => (Verb::CurveTo, vec![q(a), q(b), q(c)]),
                            C::Close => (Verb::Close, vec![]),
                        });
                    }
                }
                std::rc::Rc::new(v)
            })).clone()
        });
        let at = |p: (f32, f32)| (x + (g.x + p.0) * k, baseline - (g.y + p.1) * k);
        for (v, p) in shape.iter() {
            match v {
                Verb::MoveTo => { let a = at(p[0]); b.move_to(a.0, a.1) }
                Verb::LineTo => { let a = at(p[0]); b.line_to(a.0, a.1) }
                Verb::QuadTo => { let (a, c) = (at(p[0]), at(p[1])); b.quad_to(a.0, a.1, c.0, c.1) }
                Verb::CurveTo => { let (a, c, d) = (at(p[0]), at(p[1]), at(p[2])); b.cubic_to(a.0, a.1, c.0, c.1, d.0, d.1) }
                Verb::Close => b.close(),
            }
        }
    }
    b.finish()
}
