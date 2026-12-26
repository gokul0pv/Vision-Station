//! A job, and one picture's inspection by it. Loaded once and run on every
//! picture: loading for each would cost more than the inspection.
use crate::base::{Ctx, Graphic, Tool, ToolResult};
use crate::calibration::{self, Lens};
use crate::py::{self, r, truthy, Dict, Settings};
use crate::tools::{self, count, text};
use crate::{advanced, annotate, imio, reader, scale, PyErr, PyResult};
use serde_json::{json, Value};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use vs_core::barcode;
use vs_cv::ops::Mat3;
use vs_cv::{np, Mat};

/// Steps that prepare a picture or a scale and look at nothing on the part. A
/// job made of these alone must not pass parts.
const NOT_CHECKS: &[&str] = &["image_process", "affine_transform", "polar_unwrap", "image_combine", "construct",
                              "calibrate_scale", "calibrate_npoint"];
/// Checks computed side by side.
const THREADS: usize = 8;
/// Parts around a part that tell how the board moved there.
const NEIGHBOURS: usize = 6;

/// One picture, or the station's captures by name.
pub enum Frames {
    One(Mat),
    Several(Vec<(String, Mat)>),
}
impl From<Mat> for Frames {
    fn from(m: Mat) -> Self {
        Frames::One(m)
    }
}
#[derive(Default)]
pub struct Options<'a> {
    /// where the picture came from
    pub source: &'a str,
    /// keep processed pictures and plots for the editor
    pub keep_images: bool,
    /// checks to run in place of the job's
    pub tools: Option<Vec<Tool>>,
    /// the code scanned for this part
    pub barcode: Option<&'a str>,
    pub code_rule: Option<&'a Dict>,
}
pub struct Inspection {
    /// what is shown, stored and sent
    pub json: Value,
    pub results: Vec<ToolResult>,
    pub images: HashMap<String, Mat>,
    pub records: HashMap<String, Vec<(String, Mat)>>,
    /// the picture inspected, corrected for the lens
    pub input: Mat,
}
impl Inspection {
    pub fn verdict(&self) -> &str {
        self.json["verdict"].as_str().unwrap_or("FAIL")
    }
}

pub struct Project {
    pub folder: PathBuf,
    pub id: String,
    pub spec: Dict,
    pub reference: Option<Mat>,
    pub lens: Option<Lens>,
    pub tools: Vec<Tool>,
    /// the job's own network, which confirms its part and text checks
    pub network: Option<Arc<advanced::Detector>>,
}

fn file_error(p: &Path, e: std::io::Error) -> PyErr {
    PyErr::new("OSError", format!("{}: {e}", p.display()))
}
impl Project {
    pub fn load(folder: &Path) -> PyResult<Project> {
        let folder = std::path::absolute(folder).map_err(|e| file_error(folder, e))?;
        let path = folder.join("project.json");
        let text = std::fs::read(&path).map_err(|e| file_error(&path, e))?;
        let spec: Value = vs_store::atomic::parse(&text)
            .map_err(|e| PyErr::new("JSONDecodeError", format!("{}: {e}", path.display())))?;
        let Value::Object(spec) = spec else { return Err(PyErr::value(format!("{} is not a job", path.display()))) };
        let mut p = Self::empty(folder, spec);
        p.refresh()?;
        Ok(p)
    }
    /// A recipe not on disk yet, over a job's folder.
    pub fn with(folder: &Path, spec: Dict, reference: Option<Mat>) -> PyResult<Project> {
        let mut p = Self::empty(std::path::absolute(folder).map_err(|e| file_error(folder, e))?, spec);
        p.reference = reference;
        p.prepare()?;
        Ok(p)
    }
    fn empty(folder: PathBuf, spec: Dict) -> Project {
        let id = folder.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        Project { id, folder, spec, reference: None, lens: None, tools: vec![], network: None }
    }
    fn refresh(&mut self) -> PyResult<()> {
        let file = self.folder.join(self.spec.word("reference_image", "reference.png"));
        self.reference = if file.exists() { imio::imread(&file, vs_cv::ops::IMREAD_COLOR) } else { None };
        self.prepare()
    }
    fn prepare(&mut self) -> PyResult<()> {
        // every check compares the picture with the reference: both corrected
        self.lens = calibration::load(&self.folder)?;
        if let (Some(l), Some(m)) = (&self.lens, &self.reference) {
            self.reference = Some(calibration::undistort(m, l)?);
        }
        self.tools = self.build(&self.spec)?;
        self.network = advanced::Detector::load(&self.folder, &self.spec)?.map(Arc::new);
        Ok(())
    }
    /// The checks of a recipe. A changed recipe takes effect once they are
    /// built again.
    pub fn build(&self, spec: &Dict) -> PyResult<Vec<Tool>> {
        spec.get("tools").and_then(Value::as_array).into_iter().flatten().map(|t| {
            let mut t = t.clone();
            let model = t.get("params").and_then(|p| p.get("model")).filter(|m| truthy(Some(m))).map(py::str_of);
            if let Some(m) = model {
                t["params"]["model"] = self.folder.join(m).to_string_lossy().into();
            }
            Tool::new(&t)
        }).collect()
    }
    pub fn save(&mut self, spec: Dict) -> PyResult<()> {
        let path = self.folder.join("project.json");
        vs_store::atomic::write_json(&path, &Value::Object(spec.clone()), Some(2)).map_err(|e| file_error(&path, e))?;
        self.spec = spec;
        self.refresh()
    }
    pub fn set_reference(&mut self, m: &Mat) -> PyResult<()> {
        if !imio::imwrite(&self.folder.join("reference.png"), m, &[], None) {
            return Err(PyErr::new("OSError", format!("could not write the reference image in {}", self.folder.display())));
        }
        self.reference = Some(m.clone());
        Ok(())
    }
    /// The exposures this job wants for each part; one named "default" when
    /// it names none.
    pub fn captures(&self) -> Vec<Value> {
        let own = self.spec.get("captures").and_then(Value::as_array).filter(|c| !c.is_empty());
        let Some(own) = own else { return vec![json!({"id": "default", "exposure_ms": null, "gain": null})] };
        own.iter().map(|c| {
            let id = c.get("id").filter(|v| truthy(Some(v))).cloned().unwrap_or("default".into());
            json!({"id": id, "exposure_ms": c.get("exposure_ms"), "gain": c.get("gain"),
                   "note": c.get("note").cloned().unwrap_or("".into())})
        }).collect()
    }

    pub fn inspect(&self, frames: impl Into<Frames>, o: Options) -> PyResult<Inspection> {
        let start = Instant::now();
        let (mut frames, several) = match frames.into() {
            Frames::One(m) => (vec![("default".to_string(), m)], false),
            Frames::Several(v) => (v, true),
        };
        if let Some(l) = &self.lens {
            for f in &mut frames {
                f.1 = calibration::undistort(&f.1, l)?;
            }
        }
        let input = find(&frames, "default").or(frames.first().map(|f| &f.1)).cloned()
            .ok_or_else(|| PyErr::value("no picture to inspect"))?;
        let mut list = o.tools.unwrap_or_else(|| self.tools.clone());
        let geometry: HashSet<String> = list.iter().filter(|t| t.changes_geometry()).map(|t| t.id.clone()).collect();
        let mut c = Ctx {
            reference: self.reference.clone(),
            folder: self.folder.to_string_lossy().into_owned(),
            mm_per_px: scale::for_frame(&self.spec, self.lens.as_ref(), &input)?,
            want_records: o.keep_images,
            barcode: o.barcode.filter(|b| !b.is_empty()).map(String::from),
            tools: Arc::new(list.clone()),
            ..Default::default()
        };
        let mut results: Vec<ToolResult> = vec![];
        let (mut aborted, mut barcode_ng, mut part_code) = (None, None, None);
        let mut missing = BTreeSet::new();
        let mut fixtures: HashMap<String, Option<Arc<Mat3>>> = HashMap::new();
        let side_by_side = find(&frames, "default").is_some();
        let mut ahead: HashMap<usize, PyResult<ToolResult>> = HashMap::new();
        let mut seen = advanced::Seen::default();

        for i in 0..list.len() {
            if !list[i].enabled {
                continue;
            }
            let want = or_word(&list[i], "capture", "default");
            let transformed = geometry.contains(&want);
            let frame = match find(&frames, &want) {
                Some(m) => m.clone(),
                None => {
                    // never another picture without a word: the check would
                    // look in the wrong place, or pass a part it never saw
                    let known = want != "default" && (several || c.tools.iter().any(|t| t.id == want));
                    if transformed || known {
                        let what = if transformed { "reads the image from" } else { "needs the image" };
                        if !transformed {
                            missing.insert(want.clone());
                        }
                        let res = ToolResult::error(&list[i], format!("{what} {want}, which was not produced"));
                        c.results.insert(res.tool_id.clone(), res.clone());
                        results.push(res);
                        continue;
                    }
                    if want != "default" {
                        missing.insert(want.clone());
                    }
                    input.clone()
                }
            };
            let mut choice = or_word(&list[i], "fixture", "auto");
            let (fx_saved, ref_saved) = (c.fixture.clone(), c.reference.clone());
            let mut problem = None;
            if transformed {
                // the transform followed the part already
                choice = "none".into();
                c.reference = c.ref_images.get(&want).cloned();
            }
            match choice.as_str() {
                "auto" => {}
                "none" => c.fixture = None,
                name => match fixtures.get(name) {
                    None => problem = Some(format!("fixture {name} has not run before this tool")),
                    Some(None) => problem = Some(format!("fixture {name} did not find the part")),
                    Some(f) => c.fixture = f.clone(),
                },
            }
            for (k, from) in links(&list[i]) {
                match linked(&from, &c.results) {
                    Some(v) => {
                        list[i].p.insert(k, v);
                    }
                    None => {
                        problem = Some(format!("input {k} <- {from} has no value"));
                        break;
                    }
                }
            }
            if side_by_side && problem.is_none() && !ahead.contains_key(&i) && self.beside(&list[i], &geometry) {
                let mut batch: Vec<usize> = (i..list.len()).filter(|k| list[*k].enabled)
                    .take_while(|k| self.beside(&list[*k], &geometry)).collect();
                // the code this one reads is what later checks compare with
                if let Some(n) = batch.iter().position(|k| list[*k].p.yes("code_from_text", false)) {
                    batch.truncate(n + 1);
                }
                if batch.len() > 1 {
                    if let Some(det) = &self.network {
                        if let Some(&k) = batch.iter().find(|k| det.tools.contains_key(&list[**k].id)) {
                            let was = c.fixture.clone();
                            c.fixture = local(&list[k], &c).or(was.clone());
                            advanced::ahead(det, &want, &frame, &c, &mut seen);
                            c.fixture = was;
                        }
                    }
                    ahead = compute(&list, &batch, &frame, &c);
                }
            }
            let t = &list[i];
            // the board's own map at this check's place, for this check alone
            let own = local(t, &c);
            let shared = own.is_some().then(|| (c.fixture.clone(), c.mm_per_px));
            if own.is_some() {
                c.fixture = own;
            }
            let res = match problem {
                Some(p) => Ok(ToolResult::error(t, p)),
                None => ahead.remove(&i).unwrap_or_else(|| guarded(|| {
                    let res = tools::run(t, &frame, &mut c)?;
                    t.correct(res, c.fx())
                })).and_then(|mut res| guarded(|| {
                    if let Some(det) = &self.network {
                        advanced::confirm(det, t, &mut res, &want, &frame, &c, &mut seen)?;
                    }
                    Ok(res)
                })),
            };
            let mut res = match res {
                Ok(q) => {
                    // a processed picture can be read by every later check
                    for (k, v) in &c.images {
                        if find(&frames, k).is_none() {
                            frames.push((k.clone(), v.clone()));
                        }
                    }
                    q
                }
                Err(e) => ToolResult::error(t, e.to_string()),
            };
            finish(t, &mut res, &c, transformed);
            if let Some(g) = t.p.get("graphics").filter(|g| truthy(Some(g))) {
                res.graphics = shown(res.graphics, g);
            }
            if c.want_records && t.roi.is_some() && t.ty != "align" {
                if let Some(cut) = t.crop(&frame, c.fx()).ok().filter(|q| !q.patch.is_empty()) {
                    let v = c.records.entry(t.id.clone()).or_default();
                    if v.iter().all(|(k, _)| k != "LastRun.RegionImage") {
                        v.push(("LastRun.RegionImage".into(), cut.patch));
                    }
                }
            }
            if let Some((f, mm)) = shared {
                (c.fixture, c.mm_per_px) = (f, mm);
            }
            if t.ty == "align" || t.is_fixture() {
                fixtures.insert(t.id.clone(), if res.status == "pass" { c.fixture.clone() } else { None });
            } else if choice != "auto" {
                c.fixture = fx_saved;
            }
            c.reference = ref_saved;
            c.results.insert(t.id.clone(), res.clone());
            let lost = t.ty == "align" && res.status != "pass";
            let wrong_code = res.values.get("barcode_match") == Some(&Value::Bool(false));
            let texts = (t.p.yes("code_from_text", false) && matches!(t.ty.as_str(), "ocr" | "code_read"))
                .then(|| texts_of(&res.values));
            let why = res.message.clone();
            results.push(res);
            if lost {
                // every later region would be in the wrong place
                aborted = Some("alignment failed — remaining tools skipped");
                break;
            }
            if wrong_code {
                barcode_ng = Some(if why.is_empty() { "Barcode not good".into() } else { why });
                aborted = Some("Barcode not good — remaining checks skipped");
                break;
            }
            if let Some(texts) = texts {
                let none = Dict::new();
                match barcode::code_from_texts(&texts, o.code_rule.unwrap_or(&none)).map_err(PyErr::value)? {
                    (Some(code), _) => {
                        c.barcode = Some(code.clone());
                        part_code = Some(code);
                    }
                    (None, why) => {
                        barcode_ng = Some(format!("Code not valid: {why}"));
                        aborted = Some("Code not valid — remaining checks skipped");
                        break;
                    }
                }
            }
        }
        count::release_pictures();
        if aborted.is_none() {
            by_neighbours(&mut results, &list);
        }
        let critical = |id: &str| self.tools.iter().find(|t| t.id == id).is_none_or(|t| t.critical);
        let bad = |q: &&ToolResult| matches!(q.status.as_str(), "fail" | "error");
        let failed: Vec<&str> = results.iter().filter(bad).map(|q| q.tool_id.as_str()).filter(|id| critical(id)).collect();
        let mut verdict = if !failed.is_empty() { "FAIL" } else if results.iter().any(|q| bad(&q)) { "WARN" } else { "PASS" };
        if !list.iter().any(|t| t.enabled && !NOT_CHECKS.contains(&t.ty.as_str())) {
            // nothing was looked at: not every part that comes along is good
            verdict = "FAIL";
            aborted = aborted.or(Some("no active checks in this job"));
        }
        if barcode_ng.is_some() {
            verdict = "FAIL";
        }
        let used: BTreeSet<&str> = frames.iter().map(|f| f.0.as_str()).collect();
        let json = json!({
            "id": new_id(), "project": self.id, "verdict": verdict,
            "source": if o.source.is_empty() { "api" } else { o.source },
            "captures_used": used, "captures_missing": missing,
            "timestamp": SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64()),
            "total_ms": r(start.elapsed().as_secs_f64() * 1000.0, 2),
            "image_size": [input.cols(), input.rows()],
            "aborted": aborted, "barcode_ng": barcode_ng, "code": part_code, "failed_tools": failed,
            "tools": results.iter().map(ToolResult::to_json).collect::<Vec<_>>(),
        });
        let (images, records) = if o.keep_images { (c.images, c.records) } else { Default::default() };
        Ok(Inspection { json, results, images, records, input })
    }

    /// A check that reads the picture and the fixture and changes nothing
    /// another reads.
    fn beside(&self, t: &Tool, geometry: &HashSet<String>) -> bool {
        t.enabled && (t.ty == "presence" || matches!(t.ty.as_str(), "ocr" | "ocv") && reader::on_cpu()) && !geometry.contains("default")
            && or_word(t, "capture", "default") == "default" && or_word(t, "fixture", "auto") == "auto"
            && !truthy(t.p.get("links"))
    }
}

/// 12 letters and digits no other result has.
fn new_id() -> String {
    use std::hash::{BuildHasher, Hasher};
    let v = std::collections::hash_map::RandomState::new().build_hasher().finish();
    format!("{:012x}", v & 0xffff_ffff_ffff)
}
fn find<'a>(f: &'a [(String, Mat)], k: &str) -> Option<&'a Mat> {
    f.iter().find(|f| f.0 == k).map(|f| &f.1)
}
fn or_word(t: &Tool, k: &str, d: &str) -> String {
    t.p.get(k).filter(|v| truthy(Some(v))).map_or(d.into(), py::str_of)
}
fn links(t: &Tool) -> Vec<(String, String)> {
    let o = t.p.get("links").and_then(Value::as_object);
    o.into_iter().flatten().map(|(k, v)| (k.clone(), if truthy(Some(v)) { py::str_of(v) } else { "None".into() })).collect()
}
/// An earlier check's value, by "check.value".
fn linked(from: &str, done: &HashMap<String, ToolResult>) -> Option<Value> {
    let (id, key) = from.split_once('.')?;
    let q = done.get(id)?;
    match key {
        "score" => Some(q.score.into()),
        "status" => Some(q.status.clone().into()),
        _ => q.values.get(key).filter(|v| v.is_number() || v.is_string() || v.is_boolean()).cloned(),
    }
}
fn texts_of(v: &Dict) -> Vec<String> {
    let list = |k: &str| v.get(k).filter(|v| truthy(Some(v))).and_then(Value::as_array)
        .map(|a| a.iter().map(py::str_of).collect::<Vec<_>>());
    list("texts").or_else(|| list("lines"))
        .or_else(|| v.get("text").filter(|t| truthy(Some(t))).map(|t| vec![py::str_of(t)]))
        .or_else(|| v.get("codes").and_then(Value::as_array).map(|a| a.iter().map(|c| match c {
            Value::Object(o) => o.get("data").map(py::str_of).unwrap_or_default(),
            c => py::str_of(c),
        }).collect()))
        .unwrap_or_default()
}
/// A fault in one check is that check's error, never the line's.
fn guarded(f: impl FnOnce() -> PyResult<ToolResult>) -> PyResult<ToolResult> {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|e| {
        let m = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()));
        Err(PyErr::new("RuntimeError", m.unwrap_or_else(|| "the check stopped".into())))
    })
}
fn beside(t: &Tool, frame: &Mat, fx: Option<&Mat3>, c: &Ctx) -> PyResult<ToolResult> {
    if t.ty == "presence" {
        return count::presence(t, frame, fx, c);
    }
    let own = Ctx { fixture: fx.map(|m| Arc::new(*m)), barcode: c.barcode.clone(), ..Default::default() };
    if t.ty == "ocr" { text::ocr(t, frame, &own) } else { text::ocv(t, frame, &own) }
}
fn compute(list: &[Tool], batch: &[usize], frame: &Mat, c: &Ctx) -> HashMap<usize, PyResult<ToolResult>> {
    let next = AtomicUsize::new(0);
    let done = Mutex::new(HashMap::new());
    std::thread::scope(|s| {
        for _ in 0..THREADS.min(batch.len()) {
            s.spawn(|| {
                while let Some(&k) = batch.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let t = &list[k];
                    let own = local(t, c);
                    let fx = own.as_deref().or(c.fx());
                    let q = guarded(|| t.correct(beside(t, frame, fx, c)?, fx));
                    done.lock().unwrap_or_else(|e| e.into_inner()).insert(k, q);
                }
            });
        }
    });
    done.into_inner().unwrap_or_else(|e| e.into_inner())
}

/// The board's map as the affine one that is exact at this check's region,
/// when Align fitted the whole board and the check is under that fixture.
fn local(t: &Tool, c: &Ctx) -> Option<Arc<Mat3>> {
    let (of, h) = c.board_map.as_ref()?;
    if !Arc::ptr_eq(of, c.fixture.as_ref()?) || t.ty == "align" || t.is_fixture() || t.changes_geometry() {
        return None;
    }
    let mean = |k: usize| np::mean(&t.points.iter().map(|p| p[k]).collect::<Vec<_>>());
    let [x, y] = match t.roi {
        Some([x, y, w, h]) => [x + w / 2.0, y + h / 2.0],
        None if t.points.is_empty() => return None,
        None => [mean(0), mean(1)],
    };
    let v: [f64; 3] = std::array::from_fn(|k| h[k][0] * x + h[k][1] * y + h[k][2]);
    let row = |k: usize| {
        let u = v[k] / v[2];
        let j = [0, 1].map(|n| (h[k][n] - u * h[2][n]) / v[2]);
        [j[0], j[1], u - (j[0] * x + j[1] * y)].map(|v| v as f32 as f64)
    };
    Some(Arc::new([row(0), row(1), [0.0, 0.0, 1.0]]))
}

/// Every check drawn the same way: its outline in its result's colour, and
/// its result in words.
fn finish(t: &Tool, q: &mut ToolResult, c: &Ctx, transformed: bool) {
    if !transformed && q.graphics.iter().all(|g| g.role != "region") {
        if let Ok(mut g) = t.outline(c.fx(), &q.status) {
            g.append(&mut q.graphics);
            q.graphics = g;
        }
    }
    for g in q.graphics.iter_mut().filter(|g| g.role == "region") {
        g.status.clone_from(&q.status);
        g.label.clear();
    }
    caption(q, &t.p);
}
fn caption(q: &mut ToolResult, p: &Dict) {
    q.caption = annotate::caption(&q.ty, &q.status, &q.values, &q.message, p).unwrap_or_default();
}
/// A check's own choice of what to draw.
fn shown(g: Vec<Graphic>, opt: &Value) -> Vec<Graphic> {
    let on = |k: &str| opt.get(k).is_none_or(|v| truthy(Some(v)));
    g.into_iter().filter(|g| on(match (g.role, g.status.as_str()) {
        ("region", _) => "region",
        (_, "search") => "search",
        _ => "results",
    })).map(|mut g| {
        if !on("labels") {
            g.label.clear();
        }
        g
    }).collect()
}

/// Part present's shift, judged against the parts around it: the board's own
/// error moves them all alike, a lifted part moves differently.
fn by_neighbours(results: &mut [ToolResult], list: &[Tool]) {
    let pair = |q: &ToolResult, k: &str| q.values.get(k).map(|v| [0, 1].map(|i| v[i].as_f64().unwrap_or(f64::NAN)));
    let seated: Vec<usize> = (0..results.len()).filter(|i| {
        let v = &results[*i].values;
        v.contains_key("seat_move") && truthy(v.get("shift_limit_px"))
    }).collect();
    if seated.len() < 4 {
        return;
    }
    let read = |k| seated.iter().map(|i| pair(&results[*i], k).unwrap_or([f64::NAN; 2])).collect::<Vec<_>>();
    let (at, mv) = (read("seat_at"), read("seat_move"));
    let k = NEIGHBOURS.min(seated.len() - 1);
    for (i, &n) in seated.iter().enumerate() {
        let far: Vec<f64> = at.iter().enumerate()
            .map(|(j, p)| if i == j { f64::INFINITY } else { (p[0] - at[i][0]).hypot(p[1] - at[i][1]) }).collect();
        let near = &np::argsort(&far)[..k];
        let board = [0, 1].map(|a| np::median_f64(&near.iter().map(|j| mv[*j][a]).collect::<Vec<_>>()));
        let off = (mv[i][0] - board[0]).hypot(mv[i][1] - board[1]);
        let q = &mut results[n];
        let limit = q.values.get("shift_limit_px").and_then(Value::as_f64).unwrap_or(0.0);
        q.values.insert("shift_local_px".into(), r(off, 2));
        q.values.insert("board_move".into(), json!(board.map(|v| r(v, 2))));
        let moved = q.status == "fail" && truthy(q.values.get("shift_over")) && q.message.starts_with("found ")
            && q.message.contains("from its place");
        if moved && off <= limit {
            q.status = "pass".into();
            q.message.clear();
        } else if q.status == "pass" && off > limit {
            q.status = "fail".into();
            q.message = format!("found {off:.1} px from where the parts around it put it (allowed {limit:.1}) - \
                                 lifted, turned or not on its pads?");
        } else {
            continue;
        }
        for g in q.graphics.iter_mut().filter(|g| matches!(g.status.as_str(), "pass" | "fail")) {
            g.status.clone_from(&q.status);
        }
        let none = Dict::new();
        let p = list.iter().rev().find(|t| t.id == q.tool_id).map_or(&none, |t| &t.p);
        caption(q, p);
    }
}

// ---------------------------------------------------------------- all the jobs
/// The jobs in a folder. A plain one is "name"; one side of a job is
/// "job/side", itself a complete job under <job>/sides/<side>.
pub struct Store {
    pub root: PathBuf,
    open: Mutex<HashMap<String, Arc<Project>>>,
}
impl Store {
    pub fn new(root: &Path) -> PyResult<Store> {
        std::fs::create_dir_all(root).map_err(|e| file_error(root, e))?;
        let root = std::path::absolute(root).map_err(|e| file_error(root, e))?;
        Ok(Store { root, open: Mutex::default() })
    }
    pub fn folder(&self, id: &str) -> PathBuf {
        match id.split_once('/') {
            Some((job, side)) => self.root.join(job).join("sides").join(side),
            None => self.root.join(id),
        }
    }
    pub fn list(&self) -> Vec<Value> {
        let mut names: Vec<String> = std::fs::read_dir(&self.root).into_iter().flatten().flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        names.sort();
        let mut out = vec![];
        for name in names {
            let d = self.root.join(&name);
            let failed = |e: String| json!({"id": name, "name": name, "error": e});
            let job = d.join("job.json");
            if job.exists() {
                let read = std::fs::read(&job).map_err(|e| e.to_string())
                    .and_then(|b| vs_store::atomic::parse::<Value>(&b).map_err(|e| e.to_string()));
                let job = match read {
                    Ok(j) => j,
                    Err(e) => {
                        out.push(failed(e));
                        continue;
                    }
                };
                for side in job.get("sides").and_then(Value::as_array).into_iter().flatten() {
                    let Some(sid) = side.get("id").map(py::str_of) else { continue };
                    let id = format!("{name}/{sid}");
                    if self.folder(&id).join("project.json").exists() {
                        let or = |v: Option<&Value>, d: &str| v.cloned().unwrap_or(d.into());
                        out.push(json!({"id": id, "name": or(side.get("name"), &sid), "job": name,
                                        "job_name": or(job.get("name"), &name), "side": sid}));
                    }
                }
            } else if d.join("project.json").exists() {
                out.push(match self.get(&name) {
                    Ok(p) => json!({"id": name, "name": p.spec.get("name").cloned().unwrap_or(name.as_str().into()),
                                    "tools": p.tools.len(), "has_reference": p.reference.is_some()}),
                    Err(e) => failed(e.msg),
                });
            }
        }
        out
    }
    fn opened(&self) -> std::sync::MutexGuard<'_, HashMap<String, Arc<Project>>> {
        self.open.lock().unwrap_or_else(|e| e.into_inner())
    }
    pub fn get(&self, id: &str) -> PyResult<Arc<Project>> {
        if let Some(p) = self.opened().get(id) {
            return Ok(p.clone());
        }
        let d = self.folder(id);
        if !d.join("project.json").exists() {
            return Err(PyErr::new("FileNotFoundError", format!("no project '{id}'")));
        }
        let p = Arc::new(Project::load(&d)?);
        self.opened().insert(id.into(), p.clone());
        Ok(p)
    }
    pub fn create(&self, id: &str, name: &str) -> PyResult<Arc<Project>> {
        let d = self.root.join(id);
        std::fs::create_dir_all(&d).map_err(|e| file_error(&d, e))?;
        let path = d.join("project.json");
        let spec = json!({"name": name, "reference_image": "reference.png", "mm_per_px": 0.0, "tools": []});
        vs_store::atomic::write_json(&path, &spec, Some(2)).map_err(|e| file_error(&path, e))?;
        self.reload(id)
    }
    pub fn reload(&self, id: &str) -> PyResult<Arc<Project>> {
        self.opened().remove(id);
        self.get(id)
    }
}
