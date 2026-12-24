//! Print and codes. `ocr` reads whatever is there; `ocv` checks it against
//! what it should say; `code_read` decodes QR, DataMatrix and bar codes.
use crate::base::{verdict, Ctx, Cut, Graphic, Tool, ToolResult};
use crate::py::{is_space, quoted, r, rf, strip, Dict, PyErr, Settings};
use crate::reader::{self, Line};
use crate::{paths, PyResult};
use fancy_regex::Regex;
use serde_json::{json, Value};
use std::time::Instant;
use vs_core::barcode::{code_matches, look_alike};
use vs_cv::{np, ops, Mat};

/// `p.get(k) or ""`
fn words<'a>(p: &'a Dict, k: &str) -> &'a str {
    p.word(k, "")
}
fn min_conf(p: &Dict) -> PyResult<f64> {
    match p.raw("min_confidence") {
        None => Ok(0.5),
        Some(_) => p.num_or0("min_confidence"),
    }
}
/// The recogniser knows 18,000 characters, most of them Chinese, and reads a
/// speck on a board as one now and then.
fn latin_only(t: &str) -> String {
    strip(&t.chars().filter(|c| (*c as u32) < 0x250 || "\u{2103}\u{2126}\u{b5}\u{2122}".contains(*c)).collect::<String>()).into()
}
/// The allowed letters. A list of capitals alone means the marking is in
/// capitals: a small letter read is taken as its capital, not dropped.
fn fit_charset(t: String, allowed: &str) -> String {
    if allowed.is_empty() {
        return t;
    }
    let t = if !allowed.chars().any(char::is_lowercase) {
        t.to_uppercase()
    } else if !allowed.chars().any(char::is_uppercase) {
        t.to_lowercase()
    } else {
        t
    };
    strip(&t.chars().filter(|c| *c == ' ' || allowed.contains(*c)).collect::<String>()).into()
}
/// What a check keeps of a reading.
struct Fit<'a> {
    latin: bool,
    charset: &'a str,
}
impl<'a> Fit<'a> {
    fn of(p: &'a Dict) -> Fit<'a> {
        let script = words(p, "script");
        Fit { latin: script != "any", charset: words(p, "charset") }
    }
    fn text(&self, t: &str) -> String {
        fit_charset(if self.latin { latin_only(t) } else { t.into() }, self.charset)
    }
}
/// What a speck beside a marking is read as.
const SPECKS: &str = ".,:;'\"`´‘’“”_-~^°";
/// A letter read less surely than this is a stray mark.
const STRAY_CUT: f64 = 0.7;
/// A reading this sure, of every letter, stands.
const SURE_LINE: f64 = 0.95;

/// The line with specks taken off its ends, and its confidence worked out
/// again. Inside the line they stay: 1.5 is not 15.
fn without_end_specks(l: &Line, specks: &str) -> Line {
    let text: Vec<char> = l.text.chars().collect();
    let mut out = l.clone();
    let speck = |c: char| specks.contains(c) || c == ' ';
    if specks.is_empty() || text.is_empty() {
        return out;
    }
    let lo = text.iter().take_while(|c| speck(**c)).count();
    let hi = text.len() - text[lo..].iter().rev().take_while(|c| speck(**c)).count();
    if (lo, hi) == (0, text.len()) {
        return out;
    }
    out.text = text[lo..hi].iter().collect();
    if l.char_conf.len() == text.len() {
        out.char_conf = l.char_conf[lo..hi].to_vec();
        let mut left: Vec<f64> = text[lo..hi].iter().zip(&out.char_conf).filter(|q| *q.0 != ' ').map(|q| *q.1).collect();
        if left.is_empty() {
            left.push(0.0);
        }
        out.confidence = rf(np::mean(&left), 4);
    }
    out.core = out.core.map(|c| c.trim_matches(speck).to_string()).filter(|c| !c.is_empty());
    out
}

struct Region {
    lines: Vec<Line>,
    /// seen, but read less surely than asked
    unsure: Vec<Line>,
    ox: i64,
    oy: i64,
    cut: Cut,
}
/// Every line in the check's region. `specks`: letters to take off line ends;
/// `by_core`: a line whose reading without stray end marks is sure is sure.
fn read_region(t: &Tool, img: &Mat, c: &Ctx, specks: &str, by_core: bool) -> PyResult<Region> {
    let cut = t.crop(img, c.fx())?;
    if cut.patch.is_empty() {
        return Err(PyErr::value("empty region"));
    }
    let p = &t.p;
    let crop = cut.patch.clone();
    let (mut big, mut scale) = (crop.clone(), 1i64);
    if p.yes("ai_upscale", false) {
        if let Some(b) = upscaled(&crop)? {
            (big, scale) = (b, 2);
        }
    }
    let detail = Some(words(p, "detail")).filter(|d| !d.is_empty()).unwrap_or("auto");
    let mut lines = reader::read(&big, detail, true)?;
    let least = min_conf(p)?;
    if lines.is_empty() {
        // a box drawn tightly round one marking leaves no background to find
        // it against: read the box whole
        lines.extend(reader::read_single_line(&big)?.filter(|l| l.confidence >= least.max(0.6)));
    }
    if scale != 1 {
        let k = scale as f64;
        for l in &mut lines {
            l.poly.iter_mut().for_each(|q| *q = q.map(|v| v / k));
            l.bbox = l.bbox.map(|v| (v as f64 / k).round_ties_even() as i64);
        }
    }
    if p.yes("ignore_stray_marks", true) {
        lines = reader::clean_lines(lines);
    }
    let least_chars = match p.raw("min_chars") {
        None => 1,
        Some(_) => p.whole_or0("min_chars")?.max(1),
    };
    let fit = Fit::of(p);
    let (mut kept, mut unsure) = (vec![], vec![]);
    for l in &lines {
        let mut l = without_end_specks(l, specks);
        l.text = fit.text(&l.text);
        if (l.text.chars().count() as i64) < least_chars {
            continue;
        }
        l.core = l.core.map(|q| fit.text(&q)).filter(|q| !q.is_empty());
        let sure = l.confidence >= least
            || (by_core && l.core.is_some() && l.core_confidence >= least && l.core_cut < STRAY_CUT);
        if sure { &mut kept } else { &mut unsure }.push(l);
    }
    Ok(Region { lines: kept, unsure, ox: cut.ox, oy: cut.oy, cut })
}
/// The lines a check reads in its region, and the region's rows and columns:
/// for teaching it from the good part.
pub fn lines_in(t: &Tool, img: &Mat, c: &Ctx) -> PyResult<(Vec<Line>, [usize; 2])> {
    let q = read_region(t, img, c, "", false)?;
    Ok((q.lines, [q.cut.patch.rows(), q.cut.patch.cols()]))
}
/// Twice the size by the small network in models/cvai, when it is there and
/// the picture is not large already.
fn upscaled(m: &Mat) -> PyResult<Option<Mat>> {
    let f = paths::model("cvai/ESPCN_x2.onnx");
    let (h, w) = (m.rows(), m.cols());
    if !f.exists() || h.max(w) > 1200 || h.min(w) < 4 {
        return Ok(None);
    }
    let bgr = if m.is_colour() { m.clone() } else { ops::cvt(m, ops::GRAY2BGR)? };
    let out = ops::upsample(&bgr, &f.to_string_lossy(), 2)?;
    Ok(Some(if m.is_colour() { out } else { ops::cvt(&out, ops::BGR2GRAY)? }))
}

/// Why nothing was accepted, when something was seen.
fn unsure_note(unsure: &[Line], least: f64) -> String {
    let b = unsure.iter().reduce(|a, b| if b.confidence > a.confidence { b } else { a }).expect("something was seen");
    let seen = (b.confidence * 1000.0) as i64 as f64 / 1000.0;
    format!("text read with confidence {seen:.3}, below the minimum {least:.3}: '{}'", cut(&b.text, 40))
}
fn cut(t: &str, n: usize) -> String {
    t.chars().take(n).collect()
}
/// The way up most of the lines were read.
fn common_turn(lines: &[Line]) -> i64 {
    let count = |t: i64| lines.iter().filter(|l| l.turn == t).count();
    [0, 90, 180, 270].into_iter().fold((0, 0), |b, t| if count(t) > b.1 { (t, count(t)) } else { b }).0
}
fn drawn(lines: &[Line], ox: i64, oy: i64, st: &str) -> Vec<Graphic> {
    lines.iter().filter(|l| !l.poly.is_empty()).map(|l| {
        let p = l.poly.iter().map(|q| [ox as f64 + q[0], oy as f64 + q[1]]).collect();
        Graphic::new("poly", p, st, cut(&l.text, 28))
    }).collect()
}
fn blocks(lines: &[Line], ox: i64, oy: i64) -> Vec<Value> {
    lines.iter().map(|l| {
        let [x, y, w, h] = l.bbox;
        json!({"text": l.text, "confidence": r(l.confidence, 3), "box": l.bbox, "image_box": [ox + x, oy + y, w, h]})
    }).collect()
}
/// The scanned code against what was read, when this check compares.
fn compared(t: &Tool, c: &Ctx, read: &[String], exact: bool) -> Option<(String, bool)> {
    let code = c.barcode.as_deref().map(strip).filter(|s| !s.is_empty() && t.p.yes("compare_barcode", false))?;
    Some((code.into(), code_matches(code, read, !exact && t.p.yes("look_alike", true), exact)))
}
fn no_reading(t: &Tool, c: &Ctx, e: PyErr) -> PyResult<ToolResult> {
    let msg = if matches!(e.ty.as_str(), "RuntimeError" | "ValueError") { e.msg } else { e.to_string() };
    Ok(ToolResult::error(t, msg).draw(t.outline(c.fx(), "error")?))
}
fn mean_conf(q: &Region) -> f64 {
    let of = if q.lines.is_empty() { &q.unsure } else { &q.lines };
    if of.is_empty() { 0.0 } else { np::mean(&of.iter().map(|l| l.confidence).collect::<Vec<_>>()) }
}
fn turned(q: &Region) -> i64 {
    common_turn(if q.lines.is_empty() { &q.unsure } else { &q.lines })
}
fn no_spaces(t: &str) -> String {
    t.chars().filter(|c| !is_space(*c)).collect()
}

/// Reads every line in the region. Passes when something is read, or when the
/// text it must contain is there.
pub fn ocr(t: &Tool, img: &Mat, c: &Ctx) -> PyResult<ToolResult> {
    let q = match read_region(t, img, c, "", false) {
        Ok(q) => q,
        Err(e) => return no_reading(t, c, e),
    };
    let texts: Vec<String> = q.lines.iter().map(|l| l.text.clone()).collect();
    let text = texts.join(t.p.word("join", " "));
    let conf = mean_conf(&q);
    let want = strip(words(&t.p, "expect_contains"));
    let mut ok = !q.lines.is_empty();
    let mut why = if ok { String::new() } else { "no text found in this region".into() };
    if !ok && !q.unsure.is_empty() {
        why = unsure_note(&q.unsure, min_conf(&t.p)?);
    }
    let cores = q.lines.iter().filter_map(|l| l.core.clone());
    if ok && !want.is_empty() {
        let alike = t.p.yes("look_alike", true);
        let squeeze = |s: &str| {
            let s = no_spaces(s).to_uppercase();
            if alike { look_alike(&s) } else { s }
        };
        let need = squeeze(want);
        ok = std::iter::once(text.clone()).chain(cores.clone()).any(|s| squeeze(&s).contains(&need));
        if !ok {
            why = format!("{} not found; read: {}", quoted(want), cut(&texts.join(" | "), 200));
        }
    }
    let all: Vec<String> = std::iter::once(text.clone()).chain(texts.iter().cloned()).chain(cores).collect();
    let cmp = compared(t, c, &all, false);
    if let Some((code, false)) = &cmp {
        ok = false;
        let read = cut(&texts.join(" | "), 120);
        why = format!("Barcode not good: scanned {code}, read {}", if read.is_empty() { "nothing" } else { &read });
    }
    let st = verdict(ok);
    let mut g = t.outline_as(c.fx(), st, "")?;
    g.extend(drawn(&q.lines, q.ox, q.oy, st));
    g.extend(drawn(&q.unsure, q.ox, q.oy, "warn"));
    let mut res = ToolResult::new(t, st, conf).values(json!({
        "text": text, "lines": texts, "texts": texts, "blocks_found": q.lines.len(), "blocks": blocks(&q.lines, q.ox, q.oy),
        "confidence": r(conf, 3), "engine": reader::engine_name(), "skew_deg": 0.0, "quarter_turn": turned(&q)}));
    if let Some((code, good)) = cmp {
        res = res.values(json!({"barcode_scanned": code, "barcode_match": good}));
    }
    Ok(res.draw(g).why(why).cut(&q.cut))
}

/// A whole match, as Python's `fullmatch`.
fn whole(pattern: &str) -> Result<Regex, String> {
    Regex::new(pattern).map_err(|e| e.to_string())?;
    Regex::new(&format!(r"\A(?:{pattern})\z")).map_err(|e| e.to_string())
}
struct Expect<'a> {
    p: &'a Dict,
    strip: bool,
    exact: String,
    rx: Option<Regex>,
    specks: String,
}
impl Expect<'_> {
    fn norm(&self, t: &str) -> String {
        if self.strip { no_spaces(t) } else { t.into() }
    }
    fn matches(&self, t: &str) -> bool {
        if !self.exact.is_empty() {
            return if self.p.yes("look_alike", true) { look_alike(t) == look_alike(&self.exact) } else { t == self.exact };
        }
        self.rx.as_ref().is_some_and(|r| r.is_match(t).unwrap_or(false))
    }
    /// The text of one line read as a whole, and whether it is the expected one.
    fn judge(&self, one: &Line) -> PyResult<(bool, String)> {
        let one = without_end_specks(one, &self.specks);
        let t = self.norm(&Fit::of(self.p).text(&one.text));
        if t.is_empty() || one.confidence < min_conf(self.p)?.max(0.6) {
            return Ok((false, t));
        }
        Ok((self.matches(&t), t))
    }
    /// A reading sure in every letter and as long as the expected text: no
    /// other reading may overrule it.
    fn sure_otherwise(&self, l: &Line) -> bool {
        let want = if self.exact.is_empty() { 1 } else { self.exact.chars().count() };
        let l = without_end_specks(l, &self.specks);
        self.norm(&l.text).chars().count() >= want && l.confidence >= SURE_LINE
            && l.text.chars().zip(&l.char_conf).filter(|q| q.0 != ' ').all(|q| *q.1 >= SURE_LINE)
    }
    /// The pieces read again as one line: as found, grown along the text, and
    /// the whole region. (matched, what was read)
    fn as_one(&self, crop: &Mat, pieces: &[Line]) -> PyResult<(Option<String>, Option<String>)> {
        if pieces.iter().any(|l| self.sure_otherwise(l)) {
            return Ok((None, None));
        }
        let (mut found, mut seen): (Option<(f64, String)>, Option<String>) = (None, None);
        for k in 0..4 {
            let one = match k {
                0 => reader::read_merged(crop, pieces, 0.0),
                1 => reader::read_merged(crop, pieces, 0.35),
                2 => reader::read_merged(crop, pieces, 0.6),
                _ => reader::read_single_line(crop),
            };
            let Some(one) = one.ok().flatten() else { continue };
            let (ok, t) = self.judge(&one)?;
            let shown = Some(t.clone()).filter(|t| !t.is_empty());
            if ok {
                let better = found.as_ref().is_none_or(|f| (one.confidence, &t) > (f.0, &f.1));
                if better {
                    found = Some((one.confidence, t));
                }
            } else if self.sure_otherwise(&one) {
                return Ok((None, shown));
            }
            seen = seen.or(shown);
        }
        Ok(match found {
            Some((_, t)) => (Some(t.clone()), Some(t)),
            None => (None, seen),
        })
    }
}

/// Verifies: the marking must be the expected text or fit the pattern, as the
/// whole of what the region holds or as one of its lines.
pub fn ocv(t: &Tool, img: &Mat, c: &Ctx) -> PyResult<ToolResult> {
    let p = &t.p;
    let (text_set, pattern) = (strip(words(p, "expect_text")), strip(words(p, "expect_regex")));
    // with a pattern, which can mean anything, nothing is taken as a speck
    let specks: String = if text_set.is_empty() || !pattern.is_empty() { String::new() } else {
        SPECKS.chars().filter(|ch| !text_set.contains(*ch)).collect()
    };
    let q = match read_region(t, img, c, &specks, true) {
        Ok(q) => q,
        Err(e) => return no_reading(t, c, e),
    };
    let mut x = Expect { p, strip: p.yes("strip_spaces", true), exact: String::new(), rx: None, specks };
    x.exact = x.norm(text_set);
    let each: Vec<String> = q.lines.iter().map(|l| x.norm(&l.text)).collect();
    let cores: Vec<String> = q.lines.iter().filter_map(|l| l.core.as_deref()).map(|t| x.norm(t)).collect();
    let text = each.join(if x.strip { "" } else { " " });
    let conf = mean_conf(&q);
    let expected = if x.exact.is_empty() { pattern.to_string() } else { x.exact.clone() };
    let mut matched: Option<String> = None;
    let (mut ok, mut why) = (true, String::new());
    if q.lines.is_empty() {
        ok = false;
        why = if q.unsure.is_empty() { "no text read".into() } else { unsure_note(&q.unsure, min_conf(p)?) };
    } else if !expected.is_empty() {
        if x.exact.is_empty() {
            match whole(pattern) {
                Ok(rx) => x.rx = Some(rx),
                Err(e) => return no_reading(t, c, PyErr::value(format!("the expected pattern is not valid: {e}"))),
            }
        }
        matched = std::iter::once(&text).chain(&each).chain(&cores).find(|s| x.matches(s)).cloned();
        ok = matched.is_some();
        let read = cut(&text, 80);
        why = if x.exact.is_empty() { format!("read '{read}' does not match /{pattern}/") } else { format!("read '{read}', expected '{expected}'") };
    }
    if x.exact.is_empty() && x.rx.is_none() && !pattern.is_empty() {
        x.rx = whole(pattern).ok();
    }
    let mut merged: Option<String> = None;
    if let Some(m) = matched.clone().filter(|m| ok && q.lines.len() > 1 && *m == text && !each.contains(m) && !cores.contains(m)) {
        // matched only by joining pieces: read as one line they must say the same
        let _ = m;
        if let Some(one) = reader::read_merged(&q.cut.patch, &q.lines, 0.0).ok().flatten().filter(|o| o.confidence >= 0.9) {
            let (good, t2) = x.judge(&one)?;
            if !good {
                (ok, matched) = (false, None);
                let shown = if t2.is_empty() { "None" } else { &t2 };
                why = format!("pieces '{}' read together as '{shown}', expected '{expected}'", cut(&text, 40));
                merged = Some(t2).filter(|t| !t.is_empty());
            }
        }
    }
    if !ok && merged.is_none() && !expected.is_empty() && !(q.lines.is_empty() && q.unsure.is_empty()) {
        // it may have been cut in pieces: once more, as one line
        let pieces: Vec<Line> = q.lines.iter().chain(&q.unsure).cloned().collect();
        (matched, merged) = x.as_one(&q.cut.patch, &pieces)?;
        if matched.is_some() {
            ok = true;
        }
    }
    let st = verdict(ok);
    let shown = matched.unwrap_or(text);
    let label = cut(&shown, 28);
    let mut g = t.outline_as(c.fx(), st, if label.is_empty() { "no read" } else { &label })?;
    g.extend(drawn(&q.lines, q.ox, q.oy, st));
    let lines: Vec<&String> = q.lines.iter().map(|l| &l.text).collect();
    let mut res = ToolResult::new(t, st, conf).values(json!({
        "text": shown, "lines": lines, "confidence": r(conf, 3), "engine": reader::engine_name(), "skew_deg": 0.0,
        "quarter_turn": turned(&q), "expected": expected}));
    if let Some(m) = merged {
        res = res.values(json!({"read_as_one": m}));
    }
    Ok(res.draw(g).why(if ok { String::new() } else { why }).cut(&q.cut))
}

// ---------------------------------------------------------------- codes
struct Found {
    data: String,
    kind: String,
}
/// The region as taken, then the versions that rescue a poor code, made one
/// at a time: a good code costs one attempt.
fn variant(g: &Mat, up: &mut Option<Mat>, k: usize) -> PyResult<Option<(&'static str, Mat)>> {
    let small = g.rows().max(g.cols()) < 900;
    if k == 1 {
        *up = Some(if small { ops::rescale(g, 2.0, ops::CUBIC)? } else { g.clone() });
    }
    let of = up.as_ref().unwrap_or(g);
    Ok(Some(match k {
        0 => ("as taken", g.clone()),
        1 if !small => return Ok(None),
        1 => ("enlarged", of.clone()),
        2 => ("contrast", ops::clahe(of, 3.0)?),
        3 => ("sharpened", ops::add_weighted(of, 1.8, &ops::gaussian_sigma(of, 1.2)?, -0.8, 0.0)?),
        4 => {
            let block = ((of.rows().min(of.cols()) / 8) | 1).max(31);
            ("thresholded", ops::adaptive(of, block as i32, 8.0)?)
        }
        _ => ("inverted", ops::not(of)?), // a light code on a dark part
    }))
}
/// Every code of these kinds, named as the Python app's reader names them.
fn rx_codes(g: &Mat, matrix: bool) -> Vec<Found> {
    use rxing::BarcodeFormat as B;
    let kinds: &[B] = if matrix { &[B::DATA_MATRIX] } else {
        &[B::QR_CODE, B::CODE_128, B::CODE_39, B::CODE_93, B::CODABAR, B::EAN_13, B::EAN_8, B::UPC_A, B::UPC_E, B::ITF,
          B::RSS_14, B::RSS_EXPANDED]
    };
    let mut h = rxing::DecodeHints { PossibleFormats: Some(kinds.iter().copied().collect()), TryHarder: Some(true), ..Default::default() };
    let (w, ht) = (g.cols() as u32, g.rows() as u32);
    let found = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        rxing::helpers::detect_multiple_in_luma_with_hints(g.to_vec::<u8>(), w, ht, &mut h).unwrap_or_default()
    })).unwrap_or_default();
    let mut out: Vec<Found> = vec![];
    let mut at: Vec<(String, [f32; 4])> = vec![];
    for q in found {
        let (data, kind) = (q.getText().to_string(), match q.getBarcodeFormat() {
            B::QR_CODE => "QRCODE",
            B::DATA_MATRIX => "DATAMATRIX",
            B::CODE_128 => "CODE128",
            B::CODE_39 => "CODE39",
            B::CODE_93 => "CODE93",
            B::CODABAR => "CODABAR",
            B::EAN_13 | B::UPC_A => "EAN13",
            B::EAN_8 => "EAN8",
            B::UPC_E => "UPCE",
            B::ITF => "I25",
            B::RSS_14 => "DATABAR",
            _ => "DATABAR_EXP",
        });
        let data = if *q.getBarcodeFormat() == B::UPC_A { format!("0{data}") } else { data };
        // the same code found twice in one place is one code; two alike are two
        let p = q.getPoints();
        let f = |g: fn(f32, f32) -> f32, y: bool| p.iter().map(|q| if y { q.y } else { q.x }).reduce(g).unwrap_or(0.0);
        let b = [f(f32::min, false), f(f32::min, true), f(f32::max, false), f(f32::max, true)];
        let again = at.iter().any(|(d, o)| *d == data && b[0] <= o[2] && o[0] <= b[2] && b[1] <= o[3] && o[1] <= b[3]);
        if !data.is_empty() && !again {
            at.push((data.clone(), b));
            out.push(Found { data, kind: kind.into() });
        }
    }
    out
}
/// Every code in one picture, and whether the AI reader found it.
fn decode(g: &Mat, matrix: bool, ai: bool) -> (Vec<Found>, bool) {
    let of = |v: vs_cv::Result<Vec<ops::Code>>| -> Vec<Found> {
        v.unwrap_or_default().into_iter().filter(|c| !c.0.is_empty())
            .map(|(d, kind)| Found { data: String::from_utf8_lossy(&d).into(), kind }).collect()
    };
    let mut v = rx_codes(g, false);
    if v.is_empty() {
        v = of(ops::read_qr(g));
    }
    if v.is_empty() {
        v = of(ops::read_barcodes(g));
    }
    if v.is_empty() && ai {
        let (a, b) = (paths::model("cvai/detect.onnx"), paths::model("cvai/sr.onnx"));
        if a.exists() && b.exists() {
            v = of(ops::read_qr_ai(g, &a.to_string_lossy(), &b.to_string_lossy()));
            if !v.is_empty() {
                return (v, true);
            }
        }
    }
    if v.is_empty() && matrix {
        v = rx_codes(g, true);
    }
    (v, false)
}
/// DataMatrix, QR and bar codes.
pub fn code_read(t: &Tool, img: &Mat, c: &Ctx) -> PyResult<ToolResult> {
    let start = Instant::now();
    let patch = t.crop(img, c.fx())?.patch;
    if patch.is_empty() {
        return Ok(ToolResult::error(t, "empty region").draw(t.outline(c.fx(), "error")?));
    }
    let (matrix, ai) = (t.p.yes("datamatrix", true), t.p.yes("ai_qr", true));
    let budget = t.p.whole("timeout_ms", 800)?;
    let mut g = ops::gray(&patch)?;
    let long = g.rows().max(g.cols());
    if long > 2400 {
        g = ops::rescale(&g, 2400.0 / long as f64, ops::AREA)?; // decoders crawl on huge regions
    }
    let (mut found, mut how, mut up) = (vec![], String::new(), None);
    for k in 0..6 {
        let Some((name, m)) = variant(&g, &mut up, k)? else { continue };
        let by_ai;
        (found, by_ai) = decode(&m, matrix, ai);
        if !found.is_empty() {
            how = format!("{name}{}", if by_ai { ", AI QR reader" } else { "" });
            break;
        }
        if start.elapsed().as_millis() as i64 > 6 * budget {
            break; // a region with no code must not stall the line
        }
    }
    let pattern = strip(words(&t.p, "expect_regex"));
    let mut ok = !found.is_empty();
    let mut why = if ok { "" } else { "no code found in this region" }.to_string();
    let mut data = found.first().map(|f| f.data.clone());
    if ok && !pattern.is_empty() {
        let rx = match whole(pattern) {
            Ok(rx) => rx,
            Err(e) => {
                return Ok(ToolResult::error(t, format!("the expected pattern is not valid: {e}")).draw(t.outline(c.fx(), "error")?));
            }
        };
        match found.iter().find(|f| rx.is_match(&f.data).unwrap_or(false)) {
            Some(hit) => data = Some(hit.data.clone()),
            None => {
                ok = false;
                why = format!("read '{}', which does not match /{pattern}/", cut(data.as_deref().unwrap_or(""), 60));
            }
        }
    }
    let all: Vec<String> = found.iter().map(|f| f.data.clone()).collect();
    let cmp = compared(t, c, &all, true);
    if let Some((code, false)) = &cmp {
        ok = false;
        let read = cut(&all.join(", "), 120);
        why = format!("Barcode not good: scanned {code}, read {}", if read.is_empty() { "no code" } else { &read });
    }
    let label = cut(data.as_deref().unwrap_or("no read"), 40);
    let g = t.outline_as(c.fx(), verdict(ok), &label)?;
    let codes: Vec<Value> = found.iter().map(|f| json!({"data": f.data, "symbology": f.kind})).collect();
    let mut res = ToolResult::new(t, verdict(ok), !found.is_empty() as i32 as f64)
        .values(json!({"codes": codes, "data": data, "count": found.len(), "read_from": how}));
    if let Some((code, good)) = cmp {
        res = res.values(json!({"barcode_scanned": code, "barcode_match": good}));
    }
    Ok(res.draw(g).why(why))
}
