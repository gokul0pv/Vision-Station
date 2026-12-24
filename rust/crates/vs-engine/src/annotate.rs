//! How a result is written on the picture: every check's outline, OK in blue
//! and NG in red, and what it found in words.
use crate::base::P64;
use crate::py::{self, str_of, truthy, Dict, PyResult};
use serde_json::Value;
use std::sync::RwLock;
use vs_cv::ops::{self, Colour, IPt, LINE_AA};
use vs_cv::Mat;

pub const DEFAULT_OK: &str = "#1F6FFF";
pub const DEFAULT_NG: &str = "#FF2A2A";
const WARN: &str = "#FF9F0A";
const SEARCH: &str = "#38BDF8";
pub const DEFAULT_LINE_SCREEN_PX: f64 = 3.0;
const LINE_PICTURE: f64 = 1.0 / 520.0;

#[derive(Debug, Clone, PartialEq)]
pub struct Look {
    pub ok: String,
    pub ng: String,
    /// line thickness, 1 as delivered
    pub scale: f64,
}
static LOOK: RwLock<Option<Look>> = RwLock::new(None);

pub fn look() -> Look {
    LOOK.read().unwrap_or_else(|e| e.into_inner()).clone()
        .unwrap_or(Look { ok: DEFAULT_OK.into(), ng: DEFAULT_NG.into(), scale: 1.0 })
}
/// `#RRGGBB` for a solid colour; a see-through one is refused.
pub fn solid_hex(c: &str) -> Option<String> {
    let mut h: String = py::strip(c).trim_start_matches('#').into();
    if h.chars().count() == 3 {
        h = h.chars().flat_map(|c| [c, c]).collect();
    }
    (h.len() == 6 && h.bytes().all(|b| b.is_ascii_hexdigit())).then(|| format!("#{}", h.to_uppercase()))
}
pub fn line_scale(v: Option<&Value>) -> f64 {
    let v = v.and_then(|v| py::float(v).ok()).filter(|v| !v.is_nan()).unwrap_or(1.0);
    v.clamp(0.5, 3.0)
}
/// The user's colours and thickness; true when anything changed. OK and NG
/// are never the same colour.
pub fn set_look(ok: Option<&str>, ng: Option<&str>, scale: Option<&Value>) -> bool {
    let ok = ok.and_then(solid_hex).unwrap_or(DEFAULT_OK.into());
    let mut ng = ng.and_then(solid_hex).unwrap_or(DEFAULT_NG.into());
    if ng == ok {
        ng = if ok != DEFAULT_NG { DEFAULT_NG } else { DEFAULT_OK }.into();
    }
    let new = Look { ok, ng, scale: line_scale(scale) };
    let changed = look() != new;
    *LOOK.write().unwrap_or_else(|e| e.into_inner()) = Some(new);
    changed
}
pub fn colour_hex(status: &str) -> String {
    let l = look();
    match status {
        "fail" => l.ng,
        "warn" | "error" => WARN.into(),
        "search" => SEARCH.into(),
        _ => l.ok,
    }
}
fn bgr(status: &str) -> Colour {
    let h = colour_hex(status);
    let v = |i: usize| u8::from_str_radix(&h[i..i + 2], 16).unwrap_or(0) as f64;
    [v(5), v(3), v(1)]
}
fn ink_for(c: Colour) -> Colour {
    if 0.114 * c[0] + 0.587 * c[1] + 0.299 * c[2] > 160.0 { [0.0; 3] } else { [255.0; 3] }
}

// ---------------------------------------------------------------- captions
fn cut(s: String) -> String {
    s.trim_end_matches('0').trim_end_matches('.').into()
}
fn num(v: f64, digits: usize) -> String {
    cut(format!("{v:.digits$}"))
}
fn given<'a>(v: &'a Dict, k: &str) -> Option<&'a Value> {
    v.get(k).filter(|x| !x.is_null())
}
fn size(v: &Dict, mm: &str, px: &str) -> PyResult<String> {
    Ok(match (given(v, mm), given(v, px)) {
        (Some(m), _) => format!("{} mm", num(py::float(m)?, 3)),
        (_, Some(p)) => format!("{} px", num(py::float(p)?, 1)),
        _ => String::new(),
    })
}
fn text_of(v: &Dict) -> String {
    let lines = [v.get("lines"), v.get("texts")].into_iter().find(|x| truthy(*x)).flatten();
    if let Some(Value::Array(a)) = lines {
        return a.iter().map(str_of).filter(|s| !py::strip(s).is_empty()).collect::<Vec<_>>().join(" / ");
    }
    [v.get("text"), v.get("data")].into_iter().find(|x| truthy(*x)).flatten().map(str_of).unwrap_or_default()
}
fn first_part(m: &str) -> String {
    m.split(';').next().unwrap_or("").chars().take(48).collect()
}

/// What a check found, as one or two short lines.
pub fn caption(ty: &str, status: &str, v: &Dict, message: &str, p: &Dict) -> PyResult<Vec<String>> {
    let word = match status {
        "pass" => "OK".to_string(),
        "fail" => "NG".into(),
        "warn" => "CHECK".into(),
        "error" => "ERROR".into(),
        s => s.to_uppercase(),
    };
    let ok = status == "pass";
    let one = |s: String| Ok(vec![s]);
    let has = |k: &str| given(v, k);
    let f = |k: &str| py::float(&v[k]);
    let with = |m: String| if m.is_empty() { vec![] } else { vec![m] };
    if status == "error" {
        return Ok([vec!["ERROR".into()], with(first_part(message))].concat());
    }
    let word2 = |s: String| one(if s.is_empty() { word.clone() } else { format!("{word}  {s}") });
    let set = |k: &str| p.get(k).filter(|x| truthy(Some(x))).map(str_of);
    match ty {
        "ocv" | "ocr" | "ocr_auto" | "text_detect" => {
            let read = text_of(v);
            let shown = if read.is_empty() { "nothing read".to_string() } else { read.clone() };
            if ok {
                let t = v.get("text").filter(|x| ty == "ocv" && truthy(Some(x))).map(str_of);
                return one(t.unwrap_or(shown));
            }
            let want = if ty == "ocv" {
                set("expect_text").or_else(|| set("expect_regex").map(|r| format!("pattern {r}")))
                    .or_else(|| v.get("expected").filter(|x| truthy(Some(x))).map(str_of))
            } else {
                set("expect_contains")
            };
            let head = if read.is_empty() { "NG  nothing read".into() } else { format!("NG  read: {read}") };
            Ok([vec![head], with(want.map_or(String::new(), |w| format!("expected: {w}")))].concat())
        }
        "code_read" => {
            let d = text_of(v);
            Ok(if ok && !d.is_empty() { vec![d] } else { [vec![word.clone()], with(d)].concat() })
        }
        "measure_length" => {
            let mut s = size(v, "length_mm", "length_px")?;
            if has("deviation_mm").is_some() && !ok {
                s += &format!("  ({:+.3} mm)", f("deviation_mm")?);
            }
            word2(s)
        }
        "distance" => match has("value") {
            Some(_) => one(format!("{word}  {} {}", num(f("value")?, 3), v.get("unit").map(str_of).unwrap_or_default())),
            None => one(word),
        },
        "find_circle" => word2(if has("diameter_mm").is_some() {
            format!("Ø {} mm", num(f("diameter_mm")?, 3))
        } else if has("radius_px").is_some() {
            format!("Ø {} px", num(2.0 * f("radius_px")?, 1))
        } else {
            String::new()
        }),
        "find_ellipse" if has("major_px").is_some() => {
            one(format!("{word}  {} x {} px", num(f("major_px")?, 1), num(f("minor_px")?, 1)))
        }
        "caliper" => match has("count") {
            Some(n) => {
                let mut s = format!("{word}  {} found", py::int(n)?);
                if truthy(v.get("pitch")) {
                    s += &format!(", pitch {} {}", num(f("pitch")?, 3), v.get("unit").map_or("px".into(), str_of));
                }
                one(s)
            }
            None => one(word),
        },
        "count_blob" | "count_template" | "yolo_detect" | "yolo_defect" => match has("count") {
            Some(n) => {
                let e = given(v, "expected").map(str_of).filter(|e| !e.is_empty());
                one(format!("{word}  {}{}", str_of(n), e.map_or(String::new(), |e| format!(" / {e}"))))
            }
            None => one(word),
        },
        "led_glow" if has("lit_count").is_some() => one(format!("{word}  {} lit", str_of(&v["lit_count"]))),
        "color_match" if has("delta_e").is_some() => one(format!("{word}  ΔE {}", num(f("delta_e")?, 1))),
        "color_segment" if has("percent").is_some() => one(format!("{word}  {}%", num(f("percent")?, 1))),
        "classify" if truthy(v.get("class")) => one(format!("{word}  {}", str_of(&v["class"]))),
        "defect_diff" if !ok && truthy(v.get("defect_count")) => {
            let n = py::int(&v["defect_count"])?;
            one(format!("NG  {n} defect{}", if n == 1 { "" } else { "s" }))
        }
        "calibrate_scale" if truthy(v.get("mm_per_px")) => one(format!("{} mm/px", num(f("mm_per_px")?, 4))),
        "align" => one(if ok { "located" } else { "NG  part not found" }.into()),
        "color_classify" if !ok => Ok([vec!["NG".into()], with(first_part(message))].concat()),
        _ => one(word),
    }
}

// ---------------------------------------------------------------- saved pictures
fn points(g: &Value) -> Vec<P64> {
    let f = |v: Option<&Value>| v.and_then(Value::as_f64).unwrap_or(0.0);
    g["points"].as_array().into_iter().flatten().map(|q| [f(q.get(0)), f(q.get(1))]).collect()
}
fn graphics(t: &Value) -> impl Iterator<Item = &Value> {
    t["graphics"].as_array().into_iter().flatten()
}
fn word<'a>(v: &'a Value, k: &str) -> &'a str {
    v[k].as_str().unwrap_or("")
}
/// The box round a check's outline, or round everything it drew.
fn extent(t: &Value) -> Option<[f64; 4]> {
    let p: Vec<P64> = match graphics(t).find(|g| word(g, "role") == "region") {
        Some(g) => points(g),
        None => graphics(t).filter(|g| word(g, "status") != "search").flat_map(points).collect(),
    };
    let f = |k: usize, g: fn(f32, f32) -> f32| p.iter().map(|q| q[k] as f32).reduce(g).map(|v| v as f64);
    Some([f(0, f32::min)?, f(1, f32::min)?, f(0, f32::max)?, f(1, f32::max)?])
}
/// Where a check's caption goes: the top left, or bottom left, of its outline.
pub fn anchor(t: &Value, bottom: bool) -> Option<P64> {
    extent(t).map(|[x, y0, _, y1]| [x, if bottom { y1 } else { y0 }])
}
/// One line of a tag: a third of its box, between 1/220 and 1/60 of the
/// picture's long side.
pub fn tag_height(box_h: f64, long: f64) -> f64 {
    (box_h * 0.32).min(long / 60.0).max(long / 220.0)
}

fn tag(out: &mut Mat, lines: &[String], b: [f64; 4], col: Colour, long: f64, taken: &mut Vec<[i64; 4]>) -> PyResult<()> {
    let [x0, y0, _, y1] = b;
    let th = tag_height(y1 - y0, long);
    let ref_h = ops::text_size("Hg", 1.0, 1)?[1].max(1);
    let scale = th * 0.52 / ref_h as f64;
    let thick = py::ri(th / 16.0).max(1) as i32;
    let pad = py::ri(th * 0.25);
    let mut wide = 0;
    for t in lines {
        wide = wide.max(ops::text_size(t, scale, thick)?[0] as i64);
    }
    let (w, h) = (wide + 2 * pad, py::ri(th * lines.len() as f64));
    let (ph, pw) = (out.rows() as i64, out.cols() as i64);
    let left = x0.max(0.0).min((pw - w).max(0) as f64) as i64;
    let mut top = py::ri(y0) - h;
    for _ in 0..6 {
        // another tag on the same corner: this one goes above it
        let hit = taken.iter().filter(|r| ((r[0] - left).abs() as f64) < th && top < r[3] && r[1] < top + h)
            .map(|r| r[1]).min();
        match hit {
            Some(t) => top = t - h,
            None => break,
        }
    }
    if top < 0 {
        top = py::ri(y0);
    }
    top = top.max(0).min((ph - h).max(0));
    taken.push([left, top, left + w, top + h]);
    let region = out.slice(top, top + h, left, left + w);
    if !region.is_empty() {
        let tint = Mat::full(region.rows(), region.cols(), col.map(|v| v as u8));
        let mixed = ops::add_weighted(&tint, 0.92, &region, 0.08, 0.0)?;
        drop(region);
        for y in 0..mixed.rows() {
            let row = &mut out.row_mut::<u8>(top as usize + y)[left as usize * 3..];
            row[..mixed.cols() * 3].copy_from_slice(mixed.row::<u8>(y));
        }
    }
    for (i, t) in lines.iter().enumerate() {
        let tall = ops::text_size(t, scale, thick)?[1] as f64;
        let base = py::ri(top as f64 + i as f64 * th + (th + tall) / 2.0);
        ops::put_text(out, t, [(left + pad) as i32, base as i32], scale, ink_for(col), thick)?;
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Labels {
    All,
    Failed,
    None,
}
pub struct Draw<'a> {
    pub banner: bool,
    pub title: &'a str,
    pub labels: Labels,
    pub only_failures: bool,
    pub search: bool,
}
impl Default for Draw<'_> {
    fn default() -> Self {
        Draw { banner: true, title: "", labels: Labels::All, only_failures: false, search: false }
    }
}

/// The result picture: `raw` is `Inspection::json`.
pub fn draw(image: &Mat, raw: &Value, o: &Draw) -> PyResult<Mat> {
    let mut out = if image.is_colour() { image.deep() } else { ops::cvt(image, ops::GRAY2BGR)? };
    let (h, w) = (out.rows(), out.cols());
    let long = h.max(w) as f64;
    let factory = long * LINE_PICTURE;
    // as the Python app takes it: the set width over the factory's
    let scale = LINE_PICTURE * look().scale / LINE_PICTURE;
    let lw = py::ri(factory.max(2.0) * scale).max(1) as i32;
    let thin = (lw / 2).max(1);
    let mut taken = vec![];
    let tools = raw["tools"].as_array().map(Vec::as_slice).unwrap_or(&[]);
    for t in tools {
        let st = word(t, "status");
        if o.only_failures && st == "pass" {
            continue;
        }
        let col = bgr(st);
        for g in graphics(t) {
            let gs = g["status"].as_str().unwrap_or(st);
            if gs == "search" && !o.search {
                continue;
            }
            let p32: Vec<[f32; 2]> = points(g).iter().map(|q| [q[0] as f32, q[1] as f32]).collect();
            if p32.is_empty() {
                continue;
            }
            let region = word(g, "role") == "region";
            let c = if region { col } else { bgr(gs) };
            let width = if region { lw } else { thin };
            let p: Vec<IPt> = p32.iter().map(|q| q.map(|v| v.round_ties_even() as i32)).collect();
            match word(g, "kind") {
                "rect" if p.len() >= 2 => ops::rectangle(&mut out, p[0], p[1], c, width, LINE_AA)?,
                "poly" => ops::polylines(&mut out, &p, true, c, width, LINE_AA)?,
                "line" if p.len() >= 2 => ops::line(&mut out, p[0], p[p.len() - 1], c, width, LINE_AA)?,
                "circle" if p.len() >= 2 => {
                    let r = (p32[1][0] - p32[0][0]).hypot(p32[1][1] - p32[0][1]);
                    ops::circle(&mut out, p[0], py::ri(r as f64) as i32, c, width, LINE_AA)?
                }
                "point" => ops::marker(&mut out, p[0], c, 6 * lw, thin)?,
                _ => {}
            }
        }
        let named = o.labels == Labels::All || (o.labels == Labels::Failed && st != "pass");
        if !named {
            continue;
        }
        let mut lines: Vec<String> = t["caption"].as_array().into_iter().flatten().map(str_of).collect();
        if lines.is_empty() {
            let v = t["values"].as_object().cloned().unwrap_or_default();
            lines = caption(word(t, "type"), st, &v, word(t, "message"), &Dict::new())?;
        }
        if let Some(b) = extent(t) {
            tag(&mut out, &lines, b, col, long, &mut taken)?;
        }
    }
    if !o.banner {
        return Ok(out);
    }
    let ok = word(raw, "verdict") == "PASS";
    let fs = (long / 1600.0).max(0.4);
    let bh = (28.0 * fs * 1.6) as usize;
    let fill = bgr(if ok { "pass" } else { "fail" });
    let failed: Vec<&str> = tools.iter().filter(|t| word(t, "status") != "pass").map(|t| word(t, "tool_id")).collect();
    let txt = format!(
        "{}{}   {:.0} ms{}",
        if o.title.is_empty() { String::new() } else { format!("{}   ", o.title) },
        if ok { "OK" } else { "NG" },
        raw["total_ms"].as_f64().unwrap_or(0.0),
        if failed.is_empty() { String::new() } else { format!("   NG: {}", failed.join(", ")) }
    );
    let mut all = Mat::full(bh + h, w, fill.map(|v| v as u8));
    let mut strip = all.slice(0, bh as i64, 0, w as i64).deep();
    let weight = (py::ri(factory) / 2).max(1) as i32;
    ops::put_text(&mut strip, &txt, [(10.0 * fs) as i32, (bh as f64 * 0.72) as i32], fs, ink_for(fill), weight)?;
    for y in 0..bh + h {
        let from = if y < bh { strip.row::<u8>(y) } else { out.row::<u8>(y - bh) };
        all.row_mut::<u8>(y).copy_from_slice(from);
    }
    Ok(all)
}
