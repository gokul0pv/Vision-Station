//! What every check shares: its region cut out of the picture, the region
//! drawn back onto it, and one shape of result.
use crate::py::{self, r, Dict, PyErr, PyResult, Settings};
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};
use vs_cv::ops::{self, Mat3, Pt};
use vs_cv::{np, Mat};

pub type P64 = [f64; 2];

/// Something drawn on the picture, in the picture's own pixels.
#[derive(Debug, Clone, PartialEq)]
pub struct Graphic {
    /// rect, poly, line, point or text
    pub kind: &'static str,
    pub points: Vec<P64>,
    pub status: String,
    pub label: String,
    /// already in the picture's pixels: never moved through a turned region
    pub absolute: bool,
    /// "region" for the check's own outline
    pub role: &'static str,
}
impl Graphic {
    pub fn new(kind: &'static str, points: Vec<P64>, status: &str, label: impl Into<String>) -> Self {
        Graphic { kind, points, status: status.into(), label: label.into(), absolute: false, role: "" }
    }
    pub fn fixed(kind: &'static str, points: Vec<P64>, status: &str, label: impl Into<String>) -> Self {
        Graphic { absolute: true, ..Self::new(kind, points, status, label) }
    }
}
pub fn wide(p: &[Pt]) -> Vec<P64> {
    p.iter().map(|q| [q[0] as f64, q[1] as f64]).collect()
}

#[derive(Debug, Clone)]
pub struct ToolResult {
    pub tool_id: String,
    pub ty: String,
    /// pass, fail, warn or error
    pub status: String,
    pub score: f64,
    pub values: Dict,
    pub graphics: Vec<Graphic>,
    pub message: String,
    pub ms: f64,
    pub caption: Vec<String>,
    /// the turned region the drawings are relative to
    pub cut: Option<Mat3>,
}
impl ToolResult {
    pub fn new(t: &Tool, status: &str, score: f64) -> Self {
        ToolResult {
            tool_id: t.id.clone(), ty: t.ty.clone(), status: status.into(), score, values: Map::new(),
            graphics: vec![], message: String::new(), ms: 0.0, caption: vec![], cut: None,
        }
    }
    pub fn error(t: &Tool, msg: impl Into<String>) -> Self {
        ToolResult { message: msg.into(), ..Self::new(t, "error", 0.0) }
    }
    pub fn values(mut self, v: Value) -> Self {
        if let Value::Object(o) = v {
            self.values.extend(o);
        }
        self
    }
    pub fn draw(mut self, g: Vec<Graphic>) -> Self {
        self.graphics = g;
        self
    }
    pub fn why(mut self, m: impl Into<String>) -> Self {
        self.message = m.into();
        self
    }
    pub fn cut(mut self, c: &Cut) -> Self {
        self.cut = c.m;
        self
    }
    pub fn to_json(&self) -> Value {
        let g: Vec<Value> = self.graphics.iter()
            .map(|g| json!({"kind": g.kind, "points": g.points, "status": g.status, "label": g.label, "role": g.role}))
            .collect();
        json!({"tool_id": self.tool_id, "type": self.ty, "status": self.status, "score": r(self.score, 4),
               "values": self.values, "graphics": g, "message": self.message, "ms": r(self.ms, 2),
               "caption": self.caption})
    }
}
pub fn verdict(ok: bool) -> &'static str {
    if ok { "pass" } else { "fail" }
}

/// A place another check found.
#[derive(Debug, Clone)]
pub enum Feature {
    Circle { centre: P64, radius: f64 },
    Line { p0: P64, p1: P64, point: P64, dir: P64 },
    Point(P64),
}
#[derive(Debug, Clone, Copy)]
pub struct Blob {
    pub x: i64,
    pub y: i64,
    pub w: i64,
    pub h: i64,
    pub area: i64,
    pub cx: f64,
    pub cy: f64,
}
#[derive(Debug, Clone)]
pub enum Shared {
    Feature(Feature),
    Blobs(Vec<Blob>),
}

/// One picture's inspection as it goes on.
#[derive(Default)]
pub struct Ctx {
    pub reference: Option<Mat>,
    /// reference -> this picture
    pub fixture: Option<Arc<Mat3>>,
    pub mm_per_px: f64,
    pub folder: String,
    pub share: HashMap<String, Shared>,
    pub barcode: Option<String>,
    pub board_map: Option<(Arc<Mat3>, Mat3)>,
    pub thumb: OnceLock<Mat>,
    /// pictures made by earlier checks
    pub images: HashMap<String, Mat>,
    pub ref_images: HashMap<String, Mat>,
    /// plots for the check's own window; only when asked for
    pub records: HashMap<String, Vec<(String, Mat)>>,
    pub want_records: bool,
    pub results: HashMap<String, ToolResult>,
    pub tools: Arc<Vec<Tool>>,
}
impl Ctx {
    pub fn record(&mut self, t: &Tool, name: &str, m: Mat) {
        if self.want_records {
            let v = self.records.entry(t.id.clone()).or_default();
            v.retain(|(k, _)| k != name);
            v.push((name.into(), m));
        }
    }
    pub fn fx(&self) -> Option<&Mat3> {
        self.fixture.as_deref()
    }
    pub fn publish(&mut self, t: &Tool, f: Feature) {
        self.share.insert(t.id.clone(), Shared::Feature(f));
    }
    /// What another check found, only if that check passed: a failed fit still
    /// publishes its best guess, and anything built on it is wrong.
    pub fn passed_feature(&self, id: &str) -> PyResult<Option<Feature>> {
        if self.results.get(id).is_some_and(|r| r.status != "pass") {
            return Ok(None);
        }
        match self.share.get(id) {
            None => Ok(None),
            Some(Shared::Feature(f)) => Ok(Some(f.clone())),
            Some(Shared::Blobs(_)) => Err(PyErr::new("AttributeError", "'list' object has no attribute 'get'")),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Tool {
    pub id: String,
    pub ty: String,
    pub p: Dict,
    pub roi: Option<[f64; 4]>,
    pub angle: f64,
    pub shape: String,
    pub points: Vec<P64>,
    pub enabled: bool,
    pub critical: bool,
}

/// The region cut out of a picture.
pub struct Cut {
    pub patch: Mat,
    pub ox: i64,
    pub oy: i64,
    /// patch -> picture, when the region is turned or moved by a fraction
    pub m: Option<Mat3>,
    /// 255 inside a round or many-sided region
    pub mask: Option<Mat>,
}
impl Cut {
    /// Places in the patch as places in the picture.
    pub fn to_image(&self, p: &[Pt]) -> PyResult<Vec<Pt>> {
        Ok(match &self.m {
            None => p.iter().map(|q| [q[0] + self.ox as f32, q[1] + self.oy as f32]).collect(),
            Some(m) => ops::through(p, m)?,
        })
    }
}
pub fn pt(x: f64, y: f64) -> Pt {
    [x as f32, y as f32]
}
pub fn top2(m: &Mat3) -> ops::Affine {
    [m[0], m[1]]
}
fn bounds(p: &[Pt]) -> [f32; 4] {
    let f = |k: usize, g: fn(f32, f32) -> f32| p.iter().map(|q| q[k]).reduce(g).unwrap_or(0.0);
    [f(0, f32::min), f(1, f32::min), f(0, f32::max), f(1, f32::max)]
}

impl Tool {
    pub fn new(spec: &Value) -> PyResult<Tool> {
        let ty = spec.get("type").map(py::str_of).unwrap_or("None".into());
        if !crate::tools::TYPES.contains(&ty.as_str()) {
            let mut known = crate::tools::TYPES.to_vec();
            known.sort_unstable();
            let known: Vec<String> = known.iter().map(|k| py::quoted(k)).collect();
            return Err(PyErr::new("KeyError", py::quoted(&format!("unknown tool type '{ty}'. known: [{}]", known.join(", ")))));
        }
        let id = spec.get("id").map(py::str_of).ok_or_else(|| PyErr::new("KeyError", "'id'"))?;
        let mut p = spec.get("params").and_then(Value::as_object).cloned().unwrap_or_default();
        if matches!(ty.as_str(), "ocr_auto" | "text_detect") {
            // earlier recipes only: Read text runs, and what was set against
            // the old finders' noise is not carried over
            let given = |k: &str| p.get(k).filter(|v| py::truthy(Some(v)));
            let chars = given("min_chars").map_or(Ok(1), py::int)?.min(2);
            let sure = given("min_confidence").map_or(Ok(0.0), py::float)?;
            p.insert("min_chars".into(), chars.into());
            p.insert("min_confidence".into(), (if sure > 0.5 { sure } else { 0.5 }).into());
        }
        let numbers = |v: &Value| v.as_array().map(|a| a.iter().map(py::float).collect::<PyResult<Vec<_>>>());
        let roi = match p.given("roi").and_then(numbers).transpose()? {
            None => None,
            Some(v) if v.is_empty() => None,
            Some(v) => Some(v.try_into().map_err(|v: Vec<f64>| {
                PyErr::value(format!("not enough values to unpack (expected 4, got {})", v.len()))
            })?),
        };
        let mut points = vec![];
        for q in p.get("points").and_then(Value::as_array).into_iter().flatten() {
            match numbers(q).transpose() {
                Ok(Some(v)) if v.len() == 2 => points.push([v[0], v[1]]),
                // the same setting names other checks in a fixture from points
                _ if p.word("shape", "rect") != "polygon" => {}
                _ => return Err(PyErr::value("a corner of the region needs two numbers")),
            }
        }
        Ok(Tool {
            angle: p.num_or0("angle")?,
            shape: p.word("shape", "rect").into(),
            enabled: p.yes("enabled", true),
            critical: p.yes("critical", true),
            id, ty, roi, points, p,
        })
    }
    pub fn is_fixture(&self) -> bool {
        self.ty == "fixture_npoint"
    }
    pub fn changes_geometry(&self) -> bool {
        matches!(self.ty.as_str(), "affine_transform" | "polar_unwrap")
    }

    fn corners(&self) -> Option<[Pt; 4]> {
        let [x, y, w, h] = self.roi?;
        Some([pt(x, y), pt(x + w, y), pt(x + w, y + h), pt(x, y + h)])
    }
    /// The upright box of where the region lies in this picture.
    pub fn mapped_roi(&self, fx: Option<&Mat3>) -> PyResult<Option<[i64; 4]>> {
        if self.shape == "polygon" && !self.points.is_empty() {
            if let Some(p) = self.polygon(fx)? {
                let [x0, y0, x1, y1] = bounds(&p);
                return Ok(Some([x0 as i64, y0 as i64, (x1 - x0) as i64, (y1 - y0) as i64]));
            }
        }
        let Some(c) = self.corners() else { return Ok(None) };
        let c = match fx {
            Some(m) => ops::through_affine(&c, &top2(m))?,
            None => c.to_vec(),
        };
        let [x0, y0, x1, y1] = bounds(&c);
        Ok(Some([ri32(x0), ri32(y0), ri32(x1 - x0), ri32(y1 - y0)]))
    }
    /// The region's corners in this picture, its own turn included.
    pub fn quad(&self, fx: Option<&Mat3>) -> PyResult<Option<[Pt; 4]>> {
        let Some([x, y, w, h]) = self.roi else { return Ok(None) };
        let (cx, cy) = (x + w / 2.0, y + h / 2.0);
        let (sa, ca) = self.angle.to_radians().sin_cos();
        let q = [(-w / 2.0, -h / 2.0), (w / 2.0, -h / 2.0), (w / 2.0, h / 2.0), (-w / 2.0, h / 2.0)]
            .map(|(dx, dy)| pt(cx + dx * ca - dy * sa, cy + dx * sa + dy * ca));
        Ok(Some(match fx {
            Some(m) => ops::through_affine(&q, &top2(m))?.try_into().expect("4 corners"),
            None => q,
        }))
    }
    pub fn polygon(&self, fx: Option<&Mat3>) -> PyResult<Option<Vec<Pt>>> {
        if self.points.len() < 3 {
            return Ok(None);
        }
        let p: Vec<Pt> = self.points.iter().map(|q| pt(q[0], q[1])).collect();
        Ok(Some(match fx {
            Some(m) => ops::through_affine(&p, &top2(m))?,
            None => p,
        }))
    }

    pub fn crop(&self, img: &Mat, fx: Option<&Mat3>) -> PyResult<Cut> {
        self.crop_as(img, fx, self.roi, &self.shape)
    }
    /// The region as a plain box, whatever its shape.
    pub fn crop_box(&self, img: &Mat, fx: Option<&Mat3>) -> PyResult<Cut> {
        self.crop_as(img, fx, self.roi, "rect")
    }
    /// The region cut out. A turned region, or one a fixture moved by a
    /// fraction of a pixel, is resampled upright; any other is a plain slice.
    pub fn crop_as(&self, img: &Mat, fx: Option<&Mat3>, roi: Option<[f64; 4]>, shape: &str) -> PyResult<Cut> {
        let whole = || Cut { patch: img.clone(), ox: 0, oy: 0, m: None, mask: None };
        if shape == "polygon" {
            let Some(p) = self.polygon(fx)? else { return Ok(whole()) };
            let [ax, ay, bx, by] = bounds(&p);
            let (x0, y0) = (ax.floor().max(0.0) as i64, ay.floor().max(0.0) as i64);
            let (x1, y1) = (bx.ceil().min(img.cols() as f32) as i64, by.ceil().min(img.rows() as f32) as i64);
            if x1 - x0 < 2 || y1 - y0 < 2 {
                return Ok(whole());
            }
            let (patch, mask) = self.shaped(img.slice(y0, y1, x0, x1), shape)?;
            return Ok(Cut { patch, ox: x0, oy: y0, m: None, mask });
        }
        let t;
        let me = if roi == self.roi && shape == self.shape { self } else {
            t = Tool { roi, shape: shape.into(), p: Dict::new(), ..self.clone() };
            &t
        };
        let Some([x, y, w, h]) = me.mapped_roi(fx)? else { return Ok(whole()) };
        let mut turned = self.angle.abs() > 1e-6;
        if let (Some(m), Some([rx, ry, ..])) = (fx, roi) {
            turned |= m[1][0].atan2(m[0][0]).to_degrees().abs() > 0.05;
            for r in &m[..2] {
                let v = r[0] * rx + r[1] * ry + r[2];
                turned |= (v - v.round_ties_even()).abs() > 0.01;
            }
        }
        if !turned {
            let (x, y) = (x.max(0), y.max(0));
            let w = w.min(img.cols() as i64 - x).max(1);
            let h = h.min(img.rows() as i64 - y).max(1);
            let (patch, mask) = self.shaped(img.slice(y, y + h, x, x + w), shape)?;
            return Ok(Cut { patch, ox: x, oy: y, m: None, mask });
        }
        let q = me.quad(fx)?.expect("a region has corners");
        let side = |a: usize, b: usize| np::norm(&[q[a][0] - q[b][0], q[a][1] - q[b][1]]);
        let longer = |a: f32, b: f32| if b > a { b } else { a };
        let w = ri32(longer(side(1, 0), side(2, 3))).max(1);
        let h = ri32(longer(side(3, 0), side(2, 1))).max(1);
        let (r, b) = ((w - 1) as f32, (h - 1) as f32);
        let d = [[0.0, 0.0], [r, 0.0], [r, b], [0.0, b]];
        let patch = ops::warp_perspective(img, &ops::perspective_from(&q, &d)?, w as i32, h as i32, ops::LINEAR,
                                          ops::BORDER_CONSTANT)?;
        let m = ops::perspective_from(&d, &q)?;
        let (ox, oy) = corner(&q);
        let (patch, mask) = self.shaped(patch, shape)?;
        Ok(Cut { patch, ox, oy, m: Some(m), mask })
    }

    /// Outside a round or many-sided region the patch is filled with the
    /// inside's mean: black corners would be edges and blobs of their own.
    fn shaped(&self, patch: Mat, shape: &str) -> PyResult<(Mat, Option<Mat>)> {
        if patch.is_empty() || !matches!(shape, "ellipse" | "polygon") {
            return Ok((patch, None));
        }
        let (h, w) = (patch.rows(), patch.cols());
        let mut mask = Mat::zeros::<u8>(h, w, 1);
        if shape == "polygon" {
            if self.points.len() < 3 {
                return Ok((patch, None));
            }
            let lo = |k: usize| self.points.iter().map(|p| p[k] as f32).fold(f32::INFINITY, f32::min) as i64 as f64;
            let (bx, by) = (lo(0), lo(1));
            let p: Vec<_> = self.points.iter().map(|p| [(p[0] - bx) as i32, (p[1] - by) as i32]).collect();
            ops::fill_poly(&mut mask, &p, [255.0; 3])?;
        } else {
            let (cx, cy) = (w as i32 / 2, h as i32 / 2);
            ops::fill_ellipse(&mut mask, [cx, cy], [cx.max(1), cy.max(1)], [255.0; 3])?;
        }
        let ch = patch.channels();
        let (mut total, mut n) = ([0u64; 4], 0u64);
        for y in 0..h {
            for (p, _) in patch.row::<u8>(y).chunks_exact(ch).zip(mask.row::<u8>(y)).filter(|(_, m)| **m > 0) {
                n += 1;
                p.iter().zip(&mut total).for_each(|(v, t)| *t += *v as u64);
            }
        }
        if n == 0 {
            return Ok((patch, Some(mask)));
        }
        let fill = total.map(|t| (t as f64 / n as f64) as u8);
        let mut out = patch.deep();
        for y in 0..h {
            let m = mask.row::<u8>(y);
            for (p, _) in out.row_mut::<u8>(y).chunks_exact_mut(ch).zip(m).filter(|(_, m)| **m == 0) {
                p.copy_from_slice(&fill[..ch]);
            }
        }
        Ok((out, Some(mask)))
    }

    /// Drawings made as patch place + offset, put where they belong when the
    /// region was turned.
    pub fn correct(&self, mut res: ToolResult, fx: Option<&Mat3>) -> PyResult<ToolResult> {
        let Some(m) = res.cut else { return Ok(res) };
        if res.graphics.is_empty() || self.mapped_roi(fx)?.is_none() {
            return Ok(res);
        }
        let Some(q) = self.quad(fx)? else {
            return Err(PyErr::typ("'NoneType' object is not subscriptable"));
        };
        let (ox, oy) = corner(&q);
        let (ox, oy) = (ox as f64, oy as f64);
        for g in res.graphics.iter_mut().filter(|g| !g.absolute) {
            let mut p: Vec<Pt> = g.points.iter().map(|q| pt(q[0] - ox, q[1] - oy)).collect();
            if g.kind == "rect" && p.len() == 2 {
                let (a, b) = (p[0], p[1]);
                p = vec![a, [b[0], a[1]], b, [a[0], b[1]]];
                g.kind = "poly";
            }
            g.points = wide(&ops::through(&p, &m)?);
        }
        Ok(res)
    }

    /// The region's outline, in the shape it was drawn.
    pub fn outline(&self, fx: Option<&Mat3>, status: &str) -> PyResult<Vec<Graphic>> {
        self.outline_as(fx, status, "")
    }
    pub fn outline_as(&self, fx: Option<&Mat3>, status: &str, label: &str) -> PyResult<Vec<Graphic>> {
        if self.ty == "bead" && self.shape == "polygon" && self.points.len() >= 2 {
            return crate::tools::construct::bead_outline(self, fx, status, label);
        }
        let label = if label.is_empty() { &self.id } else { label };
        let one = |kind, p| Ok(vec![Graphic { role: "region", ..Graphic::fixed(kind, p, status, label) }]);
        if self.shape == "polygon" {
            return match self.polygon(fx)? {
                Some(p) => one("poly", wide(&p)),
                None => Ok(vec![]),
            };
        }
        let Some([x, y, w, h]) = self.roi else { return Ok(vec![]) };
        if self.shape == "ellipse" {
            let (cx, cy, rx, ry) = (x + w / 2.0, y + h / 2.0, w / 2.0, h / 2.0);
            let (sa, ca) = self.angle.to_radians().sin_cos();
            let mut p: Vec<Pt> = (0..48).map(|i| {
                let th = 2.0 * std::f64::consts::PI * i as f64 / 48.0;
                let (dx, dy) = (rx * th.cos(), ry * th.sin());
                pt(cx + dx * ca - dy * sa, cy + dx * sa + dy * ca)
            }).collect();
            if let Some(m) = fx {
                p = ops::through_affine(&p, &top2(m))?;
            }
            return one("poly", wide(&p));
        }
        if self.angle.abs() > 1e-6 {
            return one("poly", wide(&self.quad(fx)?.expect("a region has corners")));
        }
        let [x, y, w, h] = self.mapped_roi(fx)?.expect("a region has a box").map(|v| v as f64);
        one("rect", vec![[x, y], [x + w, y + h]])
    }
}
fn ri32(v: f32) -> i64 {
    (v as f64).round_ties_even() as i64
}
fn corner(q: &[Pt; 4]) -> (i64, i64) {
    let [x, y, ..] = bounds(q);
    (ri32(x), ri32(y))
}

/// Of boxes x, y, w, h that overlap, the best: their indexes, best first.
pub fn nms(boxes: &[[f32; 4]], scores: &[f32], limit: f64) -> Vec<usize> {
    let mut order = np::argsort(scores);
    order.reverse();
    let area = |b: &[f32; 4]| ((b[0] + b[2]) - b[0]) * ((b[1] + b[3]) - b[1]);
    let mut keep = vec![];
    while let Some(&i) = order.first() {
        keep.push(i);
        let a = &boxes[i];
        order = order[1..].iter().copied().filter(|j| {
            let b = &boxes[*j];
            let w = ((a[0] + a[2]).min(b[0] + b[2]) - a[0].max(b[0])).max(0.0);
            let h = ((a[1] + a[3]).min(b[1] + b[3]) - a[1].max(b[1])).max(0.0);
            let inter = w * h;
            inter / (area(a) + area(b) - inter + 1e-9) <= limit as f32
        }).collect();
    }
    keep
}
