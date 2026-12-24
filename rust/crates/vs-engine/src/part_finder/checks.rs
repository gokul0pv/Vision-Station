//! The checks made for the parts and the print the user keeps.
use super::{type_name, Part};
use crate::base::{Ctx, Tool};
use crate::py::{rf, ri, strip};
use crate::{tools, PyResult};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap, HashSet};
use vs_core::schema;
use vs_cv::{ops, Mat};
use vs_store::result_images::alnum;

/// A name for each type of part.
pub type Names = BTreeMap<usize, String>;

/// Ids numbered per name, none used twice.
struct Ids {
    used: HashSet<String>,
    count: HashMap<String, usize>,
}
impl Ids {
    fn new(used: &[String]) -> Ids {
        Ids { used: used.iter().cloned().collect(), count: HashMap::new() }
    }
    fn next(&mut self, base: &str) -> String {
        let n = self.count.entry(base.into()).or_insert(0);
        loop {
            *n += 1;
            let id = format!("{base}_{n:02}");
            if self.used.insert(id.clone()) {
                return id;
            }
        }
    }
}
fn plain(name: &str) -> String {
    strip(name).chars().map(|c| if alnum(c) || "-_".contains(c) { c } else { '_' }).collect()
}
fn named(p: &Part, names: &Names) -> String {
    let t = p.kind.unwrap_or(0);
    names.get(&t).filter(|n| !n.is_empty()).cloned().unwrap_or_else(|| format!("part_{}", type_name(t).to_lowercase()))
}
fn base_of(p: &Part, names: &Names) -> String {
    Some(plain(&named(p, names))).filter(|n| !n.is_empty()).unwrap_or_else(|| "part".into())
}
/// A region round a box, kept inside the picture unless it is turned: cutting
/// a turned one would move its middle, and so the turn.
fn place([x, y, w, h]: [i64; 4], mx: i64, my: i64, angle: f64, size: Option<(i64, i64)>) -> [i64; 4] {
    let (mut x0, mut y0, mut x1, mut y1) = (x - mx, y - my, x + w + mx, y + h + my);
    if let Some((iw, ih)) = size.filter(|_| angle == 0.0) {
        (x0, y0, x1, y1) = (x0.max(0), y0.max(0), x1.min(iw), y1.min(ih));
    }
    [x0, y0, x1 - x0, y1 - y0]
}
fn reach(w: i64, h: i64) -> i64 {
    (0.15 * w.max(h) as f64).clamp(8.0, 60.0) as i64
}

/// "Part present" for each part, with a small margin of board, as the check
/// compares the part's outline too. `least` is the pass mark per type.
pub fn presence(parts: &[Part], names: &Names, used: &[String], size: Option<(i64, i64)>, least: &BTreeMap<usize, f64>, seated: bool) -> Vec<Value> {
    let mut ids = Ids::new(used);
    parts.iter().map(|p| {
        let base = base_of(p, names);
        let [_, _, w, h] = p.rect;
        let margin = |v: i64| ri(v as f64 * 0.08) + 2;
        let mut s = json!({"roi": place(p.rect, margin(w), margin(h), p.angle, size),
                           "min_score": rf(least.get(&p.kind.unwrap_or(0)).copied().unwrap_or(0.65), 3),
                           "search_pad": reach(w, h), "group": base});
        if p.angle != 0.0 {
            s["angle"] = json!(p.angle);
        }
        if seated {
            s["check_seated"] = json!(true);
        }
        json!({"id": ids.next(&base), "type": "presence", "params": s})
    }).collect()
}
/// "Dents and scratches" over each part's body. Small marks are ignored in
/// proportion to the part: a changed date code is not a defect.
pub fn damage(parts: &[Part], names: &Names, used: &[String], size: Option<(i64, i64)>) -> PyResult<Vec<Value>> {
    let mut ids = Ids::new(used);
    parts.iter().map(|p| {
        let base = base_of(p, names) + "_damage";
        let mut q = p.rect;
        if p.angle != 0.0 {
            // this check's region is upright
            let c = super::turned::corners(p.rect.map(|v| v as f64), p.angle)?;
            let side = |k: usize, f: fn(f32, f32) -> f32| c.iter().map(|p| p[k]).reduce(f).unwrap_or(0.0);
            let (x0, y0, x1, y1) = (side(0, f32::min), side(1, f32::min), side(0, f32::max), side(1, f32::max));
            q = [x0 as i64, y0 as i64, ri((x1 - x0) as f64), ri((y1 - y0) as f64)];
        }
        let [_, _, w, h] = q;
        Ok(json!({"id": ids.next(&base), "type": "defect_diff", "params": {
            "roi": place(q, 0, 0, 0.0, size), "threshold": 30, "min_area": (0.015 * w as f64 * h as f64).max(25.0) as i64,
            "search_pad": reach(w, h), "group": base}}))
    }).collect()
}
/// Print to make a check for: where, what it says, and a name.
#[derive(Debug, Clone, Default)]
pub struct Print {
    pub rect: [i64; 4],
    pub text: String,
    pub angle: f64,
    pub name: String,
}
/// "Verify text", which expects exactly this text, or "Read text". A read
/// check expects the line it was made from as well: on its own it passes
/// whatever can be read, a scribble too.
pub fn text(items: &[Print], verify: bool, used: &[String], size: Option<(i64, i64)>, base: &str, least: Option<f64>) -> Vec<Value> {
    let kind = if verify { "ocv" } else { "ocr" };
    let mut ids = Ids::new(used);
    items.iter().map(|i| {
        let name = Some(plain(if i.name.is_empty() { base } else { &i.name })).filter(|n| !n.is_empty()).unwrap_or_else(|| base.into());
        // Enough background for the reader, not the edges of what the print is
        // on: with an inductor's body in it, "R15" was read as "IR15".
        let m = |f: f64| ri(f * i.rect[3] as f64) + 2;
        let mut p = schema::defaults(kind);
        p.insert("roi".into(), json!(place(i.rect, m(0.15), m(0.22), i.angle, size)));
        p.insert("angle".into(), json!(i.angle));
        p.insert("group".into(), json!(name));
        if let Some(l) = least {
            p.insert("min_confidence".into(), json!(rf(l, 3)));
        }
        if verify {
            p.insert("expect_text".into(), json!(i.text));
        } else if !i.text.is_empty() {
            p.insert("expect_contains".into(), json!(i.text));
        }
        json!({"id": ids.next(&name), "type": kind, "params": p})
    }).collect()
}
/// The print read on the kept parts, one item a line, named after the part.
pub fn print_on(parts: &[Part], names: &Names, least: f64) -> Vec<Print> {
    parts.iter().flat_map(|p| p.lines.iter().filter_map(move |l| {
        let text = strip(l.text.as_deref().unwrap_or(""));
        (text.chars().count() >= 2 && l.score >= least).then(|| Print { rect: l.rect, text: text.into(), angle: l.angle, name: named(p, names) + "_text" })
    })).collect()
}
/// The checks that pass on the good picture, and on it moved two pixels each
/// way: a board never lies exactly where it was taught. One that fails a good
/// part only stops the line.
pub fn passing(img: &Mat, checks: Vec<Value>) -> PyResult<Vec<Value>> {
    let mut views = vec![img.clone()];
    for (dx, dy) in [(2.0, 2.0), (-2.0, -2.0), (2.0, -2.0), (-2.0, 2.0)] {
        views.push(ops::warp_affine(img, &[[1.0, 0.0, dx], [0.0, 1.0, dy]], img.cols() as i32, img.rows() as i32, ops::LINEAR, ops::BORDER_REPLICATE)?);
    }
    let good = |c: &Value| Tool::new(c).is_ok_and(|t| views.iter().all(|v| {
        let mut ctx = Ctx { reference: Some(img.clone()), ..Default::default() };
        tools::run(&t, v, &mut ctx).is_ok_and(|r| r.status == "pass")
    }));
    Ok(checks.into_iter().filter(good).collect())
}
/// Every check for the kept parts at once: present and sitting right, dents
/// and scratches, and the print on them. With the good picture, only print
/// that reads back on it.
pub fn all(parts: &[Part], names: &Names, used: &[String], size: Option<(i64, i64)>, least: &BTreeMap<usize, f64>, seated: bool, text_least: f64, good: Option<&Mat>) -> PyResult<Vec<Value>> {
    let mut used = used.to_vec();
    let mut out = presence(parts, names, &used, size, least, seated);
    let add = |used: &mut Vec<String>, new: &[Value]| used.extend(new.iter().filter_map(|t| t["id"].as_str().map(String::from)));
    add(&mut used, &out);
    let marks = damage(parts, names, &used, size)?;
    add(&mut used, &marks);
    let mut print = text(&print_on(parts, names, text_least), true, &used, size, "text", Some(text_least));
    if let Some(img) = good {
        print = passing(img, print)?;
    }
    out.extend(marks);
    out.extend(print);
    Ok(out)
}
