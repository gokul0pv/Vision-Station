//! Checks that run a network trained elsewhere: an object detector, a
//! classifier, an anomaly map.
use crate::base::{nms, verdict, Ctx, Cut, Graphic, Tool, ToolResult};
use crate::infer::{self, Model};
use crate::py::{self, r, ri, strip, truthy, PyErr, Settings};
use crate::{reader, PyResult};
use serde_json::{json, Map, Value};
use std::path::Path;
use vs_cv::ops::{self, BGR2RGB, GRAY2BGR, LINEAR};
use vs_cv::{np, Mat};

struct Det {
    class_id: i64,
    label: String,
    conf: f64,
    x: i64,
    y: i64,
    w: i64,
    h: i64,
}
impl Det {
    fn json(&self) -> Value {
        json!({"class_id": self.class_id, "label": self.label, "confidence": self.conf,
               "x": self.x, "y": self.y, "w": self.w, "h": self.h})
    }
    fn draw(&self, st: &str) -> Graphic {
        let (a, b) = ([self.x as f64, self.y as f64], [(self.x + self.w) as f64, (self.y + self.h) as f64]);
        Graphic::new("rect", vec![a, b], st, format!("{} {:.2}", self.label, self.conf))
    }
}
/// The class names a YOLO export carries, written as a Python dict:
/// `{0: 'screw', 1: "led"}`.
pub fn names_of(text: &str) -> Vec<(String, String)> {
    let mut c = text.chars().peekable();
    let mut words: Vec<(String, bool)> = vec![];
    while let Some(q) = c.next() {
        match q {
            '\'' | '"' => {
                let mut s = String::new();
                while let Some(x) = c.next() {
                    match x {
                        '\\' => s.extend(c.next()),
                        x if x == q => break,
                        x => s.push(x),
                    }
                }
                words.push((s, true));
            }
            q if q.is_ascii_digit() || q == '-' => {
                let mut s = String::from(q);
                while let Some(x) = c.next_if(char::is_ascii_digit) {
                    s.push(x);
                }
                words.push((s, false));
            }
            _ => {}
        }
    }
    if text.trim_start().starts_with('[') {
        return words.into_iter().enumerate().map(|(i, w)| (i.to_string(), w.0)).collect();
    }
    words.chunks_exact(2).map(|p| (p[0].0.clone(), p[1].0.clone())).collect()
}
/// Resized keeping its shape, on a grey square: stretching it changes what
/// the objects look like.
fn letterbox(img: &Mat, size: usize) -> PyResult<(Mat, f64, usize, usize)> {
    let (h, w) = (img.rows(), img.cols());
    let k = (size as f64 / h as f64).min(size as f64 / w as f64);
    let (nh, nw) = (ri(h as f64 * k) as usize, ri(w as f64 * k) as usize);
    let small = ops::resize(img, nw as i32, nh as i32, LINEAR)?;
    if !small.is_colour() {
        return Err(PyErr::value(format!("could not broadcast input array from shape ({nh},{nw}) into shape ({nh},{nw},3)")));
    }
    let mut out = Mat::full(size, size, [114; 3]);
    let (top, left) = ((size - nh) / 2, (size - nw) / 2);
    for y in 0..nh {
        out.row_mut::<u8>(top + y)[3 * left..3 * (left + nw)].copy_from_slice(small.row::<u8>(y));
    }
    Ok((out, k, left, top))
}
/// The answer as rows, one for each candidate.
pub fn as_rows(out: &infer::Tensor) -> Option<(usize, Vec<f32>)> {
    let [a, b] = out.squeezed()[..] else { return None };
    if a >= b {
        return Some((b, out.data.clone()));
    }
    let mut v = Vec::with_capacity(a * b);
    for k in 0..b {
        v.extend((0..a).map(|j| out.data[j * b + k]));
    }
    Some((a, v))
}
fn detect(m: &Model, img: &Mat, conf: f64, iou: f64) -> PyResult<Vec<Det>> {
    let names = m.meta.get("names").map(|n| names_of(n)).unwrap_or_default();
    let size = m.side(2, 640);
    let (box_, k, dx, dy) = letterbox(img, size)?;
    let rgb = ops::cvt(&box_, BGR2RGB)?;
    let out = m.run([1, 3, size, size], &reader::planes(&rgb, size, |v, _| v / 255.0))?;
    let Some((n, rows)) = out.first().and_then(as_rows) else { return Ok(vec![]) };
    let (k, dx, dy, conf) = (k as f32, dx as f32, dy as f32, conf as f32);
    let (mut boxes, mut confs, mut ids) = (vec![], vec![], vec![]);
    if n < 5 {
        return Ok(vec![]);
    }
    for q in rows.chunks_exact(n) {
        if n == 6 && names.len() != 2 {
            // an export that already ends in boxes: corners, score, class
            if q[4] >= conf {
                boxes.push([(q[0] - dx) / k, (q[1] - dy) / k, (q[2] - q[0]) / k, (q[3] - q[1]) / k]);
                confs.push(q[4]);
                ids.push(q[5] as i64);
            }
        } else {
            let c = np::argmax(&q[4..]);
            if q[4 + c] >= conf {
                boxes.push([(q[0] - q[2] / 2.0 - dx) / k, (q[1] - q[3] / 2.0 - dy) / k, q[2] / k, q[3] / k]);
                confs.push(q[4 + c]);
                ids.push(c as i64);
            }
        }
    }
    let mut dets: Vec<Det> = nms(&boxes, &confs, iou).into_iter().map(|i| {
        let [x, y, w, h] = boxes[i].map(|v| ri(v as f64));
        let id = ids[i].to_string();
        let label = names.iter().find(|n| n.0 == id).map_or_else(|| format!("class_{id}"), |n| n.1.clone());
        Det { class_id: ids[i], label, conf: py::rf(confs[i] as f64, 4), x, y, w, h }
    }).collect();
    dets.sort_by_key(|d| (d.y.div_euclid(24), d.x));
    Ok(dets)
}
fn detections(t: &Tool, img: &Mat, c: &Ctx) -> PyResult<Result<(Vec<Det>, Cut), ToolResult>> {
    let Some(path) = infer::file_of(&t.p, &c.folder) else {
        let name = Some(t.p.word("model", "")).filter(|m| !m.is_empty()).unwrap_or("models/best.onnx");
        let name = Path::new(name).file_name().unwrap_or_default().to_string_lossy();
        let at = Path::new("models").join(&*name);
        return Ok(Err(ToolResult::error(t, format!(
            "no trained model yet - this check needs a YOLO model trained on your parts (see Train on Colab in the \
             manual); save it as {} in this job's folder", at.display())).draw(t.outline(c.fx(), "error")?)));
    };
    let cut = t.crop(img, c.fx())?;
    let (conf, iou) = (t.p.num("confidence", 0.35)?, t.p.num("iou", 0.45)?);
    let found = infer::load(&path, infer::wants_gpu(t.p.yes("use_gpu", false)))
        .and_then(|m| detect(&m, &cut.patch, conf, iou));
    let mut dets = match found {
        Ok(d) => d,
        Err(e) if e.ty == "ImportError" => return Ok(Err(ToolResult::error(t, e.msg))),
        Err(e) => return Ok(Err(ToolResult::error(t, e.to_string()))),
    };
    match t.p.get("only_classes").filter(|v| truthy(Some(v))) {
        Some(Value::Array(a)) => dets.retain(|d| a.iter().any(|v| v == &d.label)),
        Some(Value::String(s)) => dets.retain(|d| s.contains(&d.label)),
        _ => {}
    }
    let least = t.p.whole("min_area", 0)?;
    dets.retain(|d| d.w * d.h >= least);
    for d in &mut dets {
        d.x += cut.ox;
        d.y += cut.oy;
    }
    Ok(Ok((dets, cut)))
}
fn counted(d: &[Det]) -> Map<String, Value> {
    let mut m = Map::new();
    for q in d {
        let n = m.get(&q.label).and_then(Value::as_i64).unwrap_or(0);
        m.insert(q.label.clone(), (n + 1).into());
    }
    m
}

/// Counts what a trained detector finds, by name or in all.
pub fn yolo_detect(t: &Tool, img: &Mat, c: &Ctx) -> PyResult<ToolResult> {
    let (dets, cut) = match detections(t, img, c)? {
        Ok(d) => d,
        Err(e) => return Ok(e),
    };
    let counts = counted(&dets);
    let got = |n: &str| counts.get(n).and_then(Value::as_i64).unwrap_or(0);
    let empty = Map::new();
    let expect = t.p.get("expect_counts").and_then(Value::as_object).unwrap_or(&empty);
    let (mut problems, mut bad) = (vec![], vec![]);
    for (name, want) in expect {
        if got(name) != py::int(want)? {
            problems.push(format!("{name}: found {}, expected {}", got(name), py::str_of(want)));
            bad.push(name);
        }
    }
    let total = t.p.get("expect_total").filter(|v| match v {
        Value::Null => false,
        Value::String(s) => !s.is_empty(),
        v => v.as_f64() != Some(0.0) && **v != Value::Bool(false),
    });
    if let Some(want) = total {
        if dets.len() as i64 != py::int(want)? {
            problems.push(format!("total {}, expected {}", dets.len(), py::str_of(want)));
        }
    }
    if expect.is_empty() && total.is_none() && dets.is_empty() {
        problems.push("nothing detected".into());
    }
    // a model trained on defects: what it finds is what is wrong
    let reject = t.p.yes("reject_when_found", false);
    if reject {
        problems.clear();
        if dets.len() as i64 > t.p.whole_or0("max_defects")? {
            let l: Vec<String> = counts.iter().map(|(k, v)| format!("{k} x{v}")).collect();
            problems.push(format!("{} found: {}", dets.len(), l.join(", ")));
        }
    }
    let st = verdict(problems.is_empty());
    let mut g = t.outline(c.fx(), st)?;
    g.extend(dets.iter().map(|d| d.draw(if reject || bad.contains(&&d.label) { "fail" } else { "pass" })));
    let score = if dets.is_empty() { 0.0 } else { np::mean(&dets.iter().map(|d| d.conf).collect::<Vec<_>>()) };
    Ok(ToolResult::new(t, st, score).values(json!({
        "total": dets.len(), "counts": counts, "mean_confidence": r(score, 3),
        "detections": dets.iter().map(Det::json).collect::<Vec<_>>()})).draw(g).why(problems.join("; ")).cut(&cut))
}
/// The same detector trained on defects: anything it finds fails the part.
pub fn yolo_defect(t: &Tool, img: &Mat, c: &Ctx) -> PyResult<ToolResult> {
    let (dets, cut) = match detections(t, img, c)? {
        Ok(d) => d,
        Err(e) => return Ok(e),
    };
    let ok = dets.len() as i64 <= t.p.whole("max_defects", 0)?;
    let counts = counted(&dets);
    let mut g = t.outline(c.fx(), verdict(ok))?;
    g.extend(dets.iter().map(|d| d.draw("fail")));
    let worst = dets.iter().map(|d| d.conf).fold(0.0, f64::max);
    let list: Vec<String> = counts.iter().map(|(k, v)| format!("{k}\u{d7}{v}")).collect();
    let why = if ok { String::new() } else { format!("{} defect(s): {}", dets.len(), list.join(", ")) };
    Ok(ToolResult::new(t, verdict(ok), worst).values(json!({
        "defect_count": dets.len(), "counts": counts, "worst_confidence": r(worst, 3),
        "defects": dets.iter().map(Det::json).collect::<Vec<_>>()})).draw(g).why(why).cut(&cut))
}

const MEAN: [f64; 3] = [0.485, 0.456, 0.406];
const STD: [f64; 3] = [0.229, 0.224, 0.225];
fn photo(v: f32, c: usize) -> f32 {
    (((v / 255.0) as f64 - MEAN[c]) / STD[c]) as f32
}

/// A map of how unusual each place is (anomalib's export).
pub fn anomaly(t: &Tool, img: &Mat, c: &Ctx) -> PyResult<ToolResult> {
    let name = t.p.word("model", "");
    if name.is_empty() || !Path::new(name).exists() {
        let shown = t.p.get("model").map_or("None".into(), py::str_of);
        return Ok(ToolResult::error(t, format!("model not found: {shown}")));
    }
    let m = match infer::load(Path::new(name), infer::wants_gpu(t.p.yes("use_gpu", false))) {
        Ok(m) => m,
        Err(e) => return Ok(ToolResult::error(t, format!("inference runtime: {}", e.msg))),
    };
    let cut = t.crop(img, c.fx())?;
    let size = t.p.whole("input_size", 256)?.max(1) as usize;
    let small = ops::resize(&cut.patch, size as i32, size as i32, LINEAR)?;
    let small = if small.is_colour() { small } else {
        return Err(PyErr::new("IndexError", "too many indices for array: array is 2-dimensional, but 3 were indexed"));
    };
    let out = m.run([1, 3, size, size], &reader::planes(&ops::cvt(&small, BGR2RGB)?, size, photo))?;
    let out = out.first().ok_or_else(|| PyErr::value("the network gave no answer"))?;
    let thr = t.p.num("threshold", 0.5)?;
    let score = out.data.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let ok = score < thr;
    let mut g = t.outline(c.fx(), verdict(ok))?;
    if let [h, w] = out.squeezed()[..] {
        let heat = ops::resize(&Mat::from_slice(h, w, 1, &out.data), cut.patch.cols() as i32, cut.patch.rows() as i32, LINEAR)?;
        let least = t.p.num("min_area", 20.0)?;
        let limit = thr as f32;
        for q in ops::contours(&heat.map::<f32, u8>(|v| if v >= limit { 255 } else { 0 }))? {
            if ops::contour_area(&q)? < least {
                continue;
            }
            let [x, y, w, h] = ops::bounding_rect(&q)?.map(i64::from);
            let (x, y) = ((x + cut.ox) as f64, (y + cut.oy) as f64);
            g.push(Graphic::new("rect", vec![[x, y], [x + w as f64, y + h as f64]], "fail", "anomaly"));
        }
    }
    let shown = t.p.get("threshold").map_or("0.5".into(), |v| py::float(v).map_or(String::new(), py::float_str));
    let why = if ok { String::new() } else { format!("anomaly score {score:.3} over {shown}") };
    Ok(ToolResult::new(t, verdict(ok), score).values(json!({"anomaly_score": r(score, 4), "threshold": thr})).draw(g).why(why).cut(&cut))
}

fn list_of(v: Option<&Value>) -> Vec<String> {
    match v {
        Some(Value::String(s)) => s.split(',').map(strip).filter(|s| !s.is_empty()).map(String::from).collect(),
        Some(Value::Array(a)) => a.iter().map(py::str_of).map(|s| strip(&s).to_string()).filter(|s| !s.is_empty()).collect(),
        _ => vec![],
    }
}
/// Sorts the region into one of the classes a network was taught.
pub fn classify(t: &Tool, img: &Mat, c: &Ctx) -> PyResult<ToolResult> {
    let Some(path) = infer::file_of(&t.p, &c.folder) else {
        let shown = Some(t.p.word("model", "")).filter(|m| !m.is_empty()).unwrap_or("(none)");
        return Ok(ToolResult::error(t, format!("model file not found: {shown}")));
    };
    let crop = t.crop(img, c.fx())?.patch;
    if crop.is_empty() {
        return Ok(ToolResult::error(t, "empty region"));
    }
    let m = match infer::load(&path, infer::wants_gpu(false)) {
        Ok(m) => m,
        Err(e) if e.ty == "ImportError" => return Ok(ToolResult::error(t, e.msg)),
        Err(e) => return Err(e),
    };
    let (h, w) = (m.side(2, 224), m.side(3, 224));
    let rgb = ops::cvt(&crop, if crop.is_colour() { BGR2RGB } else { GRAY2BGR })?;
    let small = ops::resize(&rgb, w as i32, h as i32, ops::AREA)?;
    let x = if t.p.word("normalize", "imagenet") == "imagenet" {
        reader::planes(&small, w, photo)
    } else {
        reader::planes(&small, w, |v, _| v / 255.0)
    };
    let out = m.run([1, 3, h, w], &x)?;
    let raw: Vec<f64> = out.first().map(|o| o.data.iter().map(|v| *v as f64).collect()).unwrap_or_default();
    if raw.is_empty() {
        return Err(PyErr::value("the network gave no answer"));
    }
    let top = raw.iter().copied().fold(f64::MIN, f64::max);
    let e: Vec<f64> = raw.iter().map(|v| (v - top).exp()).collect();
    let sum = np::sum(&e);
    let probs: Vec<f64> = e.iter().map(|v| v / sum).collect();
    let mut names = match t.p.get("classes") {
        Some(Value::Array(a)) => a.iter().map(py::str_of).collect(),
        v => list_of(v),
    };
    if names.is_empty() {
        names = m.meta.get("classes").and_then(|s| serde_json::from_str::<Vec<String>>(s).ok()).unwrap_or_default();
    }
    names.extend((names.len()..probs.len()).map(|i| format!("class_{i}")));
    let i = np::argmax(&probs);
    let (label, conf) = (&names[i], probs[i]);
    let mut accept = list_of(t.p.get("accept"));
    if accept.is_empty() {
        accept.push(names[0].clone());
    }
    let least = t.p.num("min_confidence", 0.6)?;
    let named = accept.contains(label);
    let ok = named && conf >= least;
    let why = if ok {
        String::new()
    } else if !named {
        format!("classified as {label} ({:.0}%)", 100.0 * conf)
    } else {
        format!("{label} only {:.0}% confident (need {:.0}%)", 100.0 * conf, 100.0 * least)
    };
    let scores: Map<String, Value> = names.iter().zip(&probs).map(|(n, p)| (n.clone(), r(*p, 4))).collect();
    Ok(ToolResult::new(t, verdict(ok), conf).values(json!({"class": label, "confidence": r(conf, 4), "scores": scores}))
        .draw(t.outline(c.fx(), verdict(ok))?).why(why))
}
