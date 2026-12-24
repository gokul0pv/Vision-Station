//! Running an exported application without windows: load a package (or a
//! job's or a model's folder), give it pictures, get the verdict, every
//! measurement and the picture with the results drawn on it.
//!
//! ```no_run
//! let app = vs_package::load(std::path::Path::new("panel.vsp"))?;
//! let r = app.run_file(std::path::Path::new("part.png"), Some("Front top"))?;
//! println!("{} {:?}", r.verdict(), r.failed_tools());
//! r.annotated(&Default::default())?;
//! # Ok::<(), vs_engine::PyErr>(())
//! ```
use crate::package::{self, named, os_error};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use vs_cv::{ops, Mat};
use vs_engine::annotate::{self, Draw};
use vs_engine::py::{quoted, str_of, truthy, Dict};
use vs_engine::{imio, paths, reader, Options, Project, PyErr, PyResult};
use vs_store::{job::Job, result_images::alnum};

// ---------------------------------------------------------------- loading
fn cache_root() -> PyResult<PathBuf> {
    let set = std::env::var_os("VISION_STATION_CACHE").filter(|d| !d.is_empty()).map(PathBuf::from);
    let root = set.or_else(|| Some(std::env::home_dir()?.join(".vision_station").join("packages")))
        .ok_or_else(|| PyErr::new("OSError", "no home folder to unpack the package in"))?;
    std::fs::create_dir_all(&root).map_err(|e| os_error(&root, e))?;
    Ok(root)
}
/// Unpacked once, into a folder named by the package's content: loaded again
/// it is used again, and a changed package never mixes with an old copy.
fn extract(path: &Path, dest: &Path) -> PyResult<()> {
    let done = dest.join(".complete");
    if !done.exists() {
        package::unpack(path, dest, "")?;
        std::fs::write(&done, "ok").map_err(|e| os_error(&done, e))?;
    }
    Ok(())
}
/// One program or thread at a time unpacks and checks a copy, until this is
/// dropped; in Python two started together spoil each other's. Where files
/// cannot be locked (some network folders) it is as in Python.
fn alone(dest: &Path) -> Option<std::fs::File> {
    // not append: Windows locks no file that was opened only for that
    let lock = std::fs::File::options().create(true).truncate(false).read(true).write(true).open(dest.with_extension("lock"));
    lock.and_then(|f| f.lock().map(|_| f)).inspect_err(|e| eprintln!("[package] not locked while it is unpacked: {e}")).ok()
}
/// An application from a .vsp package, a job's folder or a model's folder.
pub fn load(path: &Path) -> PyResult<Application> {
    let path = std::path::absolute(path).map_err(|e| os_error(path, e))?;
    if !path.is_file() {
        return Application::open(&path, None);
    }
    let manifest = package::read_manifest(&path)?;
    let root = cache_root()?.join(&package::sha1_file(&path)?[..16]);
    let lock = alone(&root);
    extract(&path, &root)?;
    match package::verify_folder(&root, &manifest) {
        Err(e) if e.ty == package::DAMAGED => {
            // the unpacked copy was changed on this PC: once more from the
            // package; if that is wrong itself, it is refused
            let _ = std::fs::remove_dir_all(&root);
            package::verify_zip(&path, &manifest)?;
            extract(&path, &root)?;
            package::verify_folder(&root, &manifest)?;
        }
        q => q?,
    }
    drop(lock);
    paths::also_models(&root.join("runtime").join("models"));
    Application::open(&root.join("app"), Some(manifest))
}

// ---------------------------------------------------------------- results
/// Where the part is: the fixture's shift, angle and transform (reference ->
/// this picture).
#[derive(Debug, Clone)]
pub struct Pose {
    pub tool: String,
    pub x: Value,
    pub y: Value,
    pub angle: Value,
    pub matrix: Value,
    pub score: Value,
}
/// What a check found, in the picture's coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct Shape {
    pub tool: String,
    /// rect, poly, line, point, circle or text
    pub kind: String,
    pub points: Vec<[f64; 2]>,
    pub status: String,
    pub label: String,
}
/// One job's inspection of one picture.
#[derive(Debug, Clone)]
pub struct RunResult {
    pub job_id: String,
    pub job_name: String,
    /// the whole result, as `Inspection::json`
    pub raw: Value,
    /// the picture as given; None when it could not be read
    pub image: Option<Mat>,
    /// the file or camera it came from (`run_taught`)
    pub source: Option<String>,
}
impl RunResult {
    fn failed(id: &str, name: &str, error: String) -> Self {
        let raw = json!({"verdict": "ERROR", "tools": [], "total_ms": 0.0, "error": error});
        RunResult { job_id: id.into(), job_name: name.into(), raw, image: None, source: None }
    }
    /// PASS, WARN, FAIL, or ERROR when the picture could not be read.
    pub fn verdict(&self) -> &str {
        self.raw["verdict"].as_str().unwrap_or("")
    }
    pub fn passed(&self) -> bool {
        self.verdict() == "PASS"
    }
    pub fn total_ms(&self) -> f64 {
        self.raw["total_ms"].as_f64().unwrap_or(0.0)
    }
    pub fn error(&self) -> &str {
        self.raw["error"].as_str().unwrap_or("")
    }
    pub fn tools(&self) -> &[Value] {
        self.raw["tools"].as_array().map_or(&[], Vec::as_slice)
    }
    /// Checks by id: of two with one id, the later.
    pub fn tool(&self, id: &str) -> Option<&Value> {
        self.tools().iter().rev().find(|t| t["tool_id"] == id)
    }
    pub fn failed_tools(&self) -> Vec<&str> {
        self.tools().iter().filter(|t| t["status"] != "pass").filter_map(|t| t["tool_id"].as_str()).collect()
    }
    /// A measurement, e.g. `value("hole_spacing", "value_px")`. "score",
    /// "status" and "message" work for every check.
    pub fn value(&self, tool: &str, key: &str) -> Option<&Value> {
        let t = self.tool(tool)?;
        if matches!(key, "score" | "status" | "message") { t.get(key) } else { t.get("values")?.get(key) }
    }
    /// The place found by the named Locate check, or by the first one; None
    /// when there is none or it did not find the part.
    pub fn pose(&self, fixture: Option<&str>) -> Option<Pose> {
        let fixed = |t: &&Value| matches!(t["type"].as_str(), Some("align" | "fixture_npoint")) && fixture.is_none_or(|f| t["tool_id"] == f);
        let t = self.tools().iter().find(fixed)?;
        let v = t["values"].as_object()?;
        if t["status"] != "pass" || !truthy(v.get("matrix")) {
            return None;
        }
        let get = |k: &str| v.get(k).cloned().unwrap_or_default();
        Some(Pose { tool: str_of(&t["tool_id"]), x: get("shift_x_px"), y: get("shift_y_px"), angle: get("angle_deg"),
                    matrix: get("matrix"), score: t["score"].clone() })
    }
    /// A point of the picture where it lies on the reference part, through
    /// the fixture; unchanged without one.
    pub fn to_reference(&self, x: f64, y: f64, fixture: Option<&str>) -> [f64; 2] {
        let Some(p) = self.pose(fixture) else { return [x, y] };
        let m = |r: usize, c: usize| p.matrix[r][c].as_f64().unwrap_or(f64::NAN);
        let (a, b, c, d) = (m(0, 0), m(0, 1), m(1, 0), m(1, 1));
        let (det, x, y) = (a * d - b * c, x - m(0, 2), y - m(1, 2));
        [(d * x - b * y) / det, (a * y - c * x) / det]
    }
    /// What the checks found. Region outlines and search guides show where a
    /// check looked, not what it found: only when asked for.
    pub fn shapes(&self, tool: Option<&str>, regions: bool, search: bool) -> Vec<Shape> {
        let word = |g: &Value, k: &str| g[k].as_str().unwrap_or("").to_string();
        self.tools().iter().filter(|t| tool.is_none_or(|i| t["tool_id"] == i)).flat_map(|t| {
            t["graphics"].as_array().into_iter().flatten()
                .filter(|g| (regions || g["role"] != "region") && (search || g["status"] != "search"))
                .map(|g| Shape {
                    tool: word(t, "tool_id"), kind: word(g, "kind"), status: word(g, "status"), label: word(g, "label"),
                    points: g["points"].as_array().into_iter().flatten()
                        .map(|q| [0, 1].map(|i| q[i].as_f64().unwrap_or(f64::NAN))).collect(),
                })
        }).collect()
    }
    /// The result as plain data, for a log or another system.
    pub fn to_json(&self) -> Value {
        let tools: Map<String, Value> = self.tools().iter().map(|t| (str_of(&t["tool_id"]), json!({
            "type": t["type"], "status": t["status"], "score": t["score"], "message": named(t, "message", ""), "ms": t["ms"],
            "values": if truthy(t.get("values")) { t["values"].clone() } else { json!({}) }}))).collect();
        let pose = self.pose(None).map(|p| json!({"tool": p.tool, "x": p.x, "y": p.y, "angle": p.angle, "matrix": p.matrix, "score": p.score}));
        json!({"job": self.job_id, "job_name": self.job_name, "verdict": self.verdict(), "total_ms": self.total_ms(),
               "failed_tools": self.failed_tools(), "error": self.error(), "source": self.source, "pose": pose, "tools": tools})
    }
    /// The picture with the checks' drawings and, unless turned off, a verdict
    /// banner. An empty title is the job's name.
    pub fn annotated(&self, o: &Draw) -> PyResult<Mat> {
        let m = self.image.as_ref().ok_or_else(|| PyErr::value("no image"))?;
        let title = if o.title.is_empty() { &self.job_name } else { o.title };
        annotate::draw(m, &self.raw, &Draw { title, ..*o })
    }
}
impl std::fmt::Display for RunResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if !self.error().is_empty() {
            return write!(f, "<Result {} ERROR {}>", self.job_name, self.error());
        }
        let bad = self.failed_tools().join(", ");
        let bad = if bad.is_empty() { bad } else { format!(" failed: {bad}") };
        write!(f, "<Result {} {} {:.0} ms{bad}>", self.job_name, self.verdict(), self.total_ms())
    }
}

// ---------------------------------------------------------------- the application
/// Where a job's pictures come from.
#[derive(Debug, Clone, PartialEq)]
pub enum Source {
    /// a picture file, or a folder: every picture in it
    Path(PathBuf),
    Files(Vec<PathBuf>),
    /// what follows "camera:": a number, an address or a serial number
    Camera(String),
}
impl From<&str> for Source {
    fn from(s: &str) -> Self {
        s.strip_prefix("camera:").map_or_else(|| Source::Path(s.into()), |c| Source::Camera(vs_core::py::strip(c).into()))
    }
}
/// A frame from the camera named in `Source::Camera`.
pub type Grab<'a> = &'a dyn Fn(&str) -> PyResult<Mat>;

/// How `run_taught` delivers each result.
#[derive(Default)]
pub struct Taught<'a> {
    /// other pictures for a job, by its name or, when that is not here, its id
    /// (None or nothing in it: as taught)
    pub sources: Vec<(String, Option<Source>)>,
    /// a folder for the drawn pictures
    pub save_to: Option<PathBuf>,
    /// deliver and save rejected parts only
    pub only_failures: bool,
    pub labels: Option<annotate::Labels>,
    pub on_result: Option<&'a mut dyn FnMut(&RunResult)>,
    /// this library has no camera of its own
    pub grab: Option<Grab<'a>>,
}

struct Entry {
    id: String,
    name: String,
    project: Project,
}
pub struct Application {
    pub folder: PathBuf,
    pub name: String,
    pub manifest: Option<Value>,
    jobs: Vec<Entry>,
}
impl Application {
    /// An application's own folder; `load` also takes packages.
    pub fn open(folder: &Path, manifest: Option<Value>) -> PyResult<Application> {
        let base = folder.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned());
        let (name, jobs) = if Job::is_job(folder) {
            let spec = package::read_json(&folder.join("job.json"))?;
            let jobs = package::sides(folder)?.into_iter()
                .map(|(id, name, d)| Ok(Entry { id, name, project: Project::load(&d)? })).collect::<PyResult<_>>()?;
            (spec.get("name").filter(|v| truthy(Some(v))).map_or(base, str_of), jobs)
        } else {
            let project = Project::load(folder)?;
            let name = project.spec.get("name").map_or(base, str_of);
            // the model's own id, not the folder it was unpacked into
            let told = manifest.as_ref().map(|m| &m["jobs"][0]["id"]).filter(|v| truthy(Some(v)));
            let id = told.or(project.spec.get("id").filter(|v| truthy(Some(v)))).map_or(project.id.clone(), str_of);
            (name.clone(), vec![Entry { id, name, project }])
        };
        Ok(Application { folder: folder.into(), name, manifest, jobs })
    }
    /// (id, name) of every job, in order.
    pub fn jobs(&self) -> Vec<(&str, &str)> {
        self.jobs.iter().map(|j| (j.id.as_str(), j.name.as_str())).collect()
    }
    pub fn project(&self, job: Option<&str>) -> PyResult<&Project> {
        self.find(job).map(|j| &j.project)
    }
    fn find(&self, job: Option<&str>) -> PyResult<&Entry> {
        let Some(job) = job else {
            let [one] = &self.jobs[..] else {
                let names: Vec<_> = self.jobs.iter().map(|j| j.name.as_str()).collect();
                return Err(PyErr::value(format!("this application has {} jobs - say which: {}", names.len(), names.join(", "))));
            };
            return Ok(one);
        };
        self.jobs.iter().find(|j| j.id == job).or_else(|| self.jobs.iter().find(|j| j.name == job)).ok_or_else(|| {
            let all: Vec<_> = self.jobs.iter().map(|j| format!("{} ({})", j.name, j.id)).collect();
            PyErr::new("KeyError", format!("no job {} - the jobs are: {}", quoted(job), all.join(", ")))
        })
    }
    /// Load the networks the jobs read with, so that the first part does not
    /// wait for them.
    pub fn warm(&self) -> PyResult<()> {
        let text = |t: &vs_engine::Tool| t.enabled && matches!(t.ty.as_str(), "ocr" | "ocv" | "ocr_auto" | "text_detect");
        if self.jobs.iter().any(|j| j.project.tools.iter().any(text)) {
            reader::status();
        }
        self.jobs.iter().filter_map(|j| j.project.network.as_ref()).try_for_each(|n| n.warm())
    }
    /// Inspect one picture with one job; with a single job it need not be named.
    pub fn run(&self, image: &Mat, job: Option<&str>) -> PyResult<RunResult> {
        if image.is_empty() {
            return Err(PyErr::value("no image"));
        }
        let j = self.find(job)?;
        let q = j.project.inspect(image.clone(), Options { source: "runtime", ..Default::default() })?;
        Ok(RunResult { job_id: j.id.clone(), job_name: j.name.clone(), raw: q.json, image: Some(image.clone()), source: None })
    }
    pub fn run_file(&self, image: &Path, job: Option<&str>) -> PyResult<RunResult> {
        self.run(&read(image)?, job)
    }
    /// One picture for each job named.
    pub fn run_all<'a>(&self, images: impl IntoIterator<Item = (&'a str, &'a Mat)>) -> PyResult<Vec<RunResult>> {
        images.into_iter().map(|(job, m)| self.run(m, Some(job))).collect()
    }
    /// Where a job's pictures come from, as taught: files, a folder, a
    /// camera, or its reference picture.
    pub fn source(&self, job: Option<&str>) -> PyResult<Source> {
        let p = &self.find(job)?.project;
        let none = Dict::new();
        let s = p.spec.get("image_source").and_then(Value::as_object).unwrap_or(&none);
        let set = |k: &str| s.get(k).filter(|v| truthy(Some(v)));
        Ok(match s.get("mode").and_then(Value::as_str) {
            Some("files") if set("paths").is_some() => {
                Source::Files(set("paths").and_then(Value::as_array).into_iter().flatten().map(|v| str_of(v).into()).collect())
            }
            Some("folder") if set("folder").is_some() => Source::Path(set("folder").map(str_of).unwrap_or_default().into()),
            Some("camera") => Source::Camera(s.get("camera").map_or(Ok(0), vs_engine::py::int)?.to_string()),
            _ => Source::Path(p.folder.join(p.spec.get("reference_image").map_or("reference.png".into(), str_of))),
        })
    }
    /// Run every job on its taught pictures, or on others given for it, and
    /// hand over each result. A picture that cannot be read is a result with
    /// verdict ERROR; the other jobs go on.
    pub fn run_taught(&self, mut o: Taught) -> PyResult<Vec<RunResult>> {
        if let Some(d) = &o.save_to {
            std::fs::create_dir_all(d).map_err(|e| os_error(d, e))?;
        }
        let mut out = vec![];
        for j in &self.jobs {
            let given = |k: &str| o.sources.iter().rev().find(|s| s.0 == k).map(|s| s.1.clone());
            let src = given(&j.name).or_else(|| given(&j.id)).flatten().filter(|s| match s {
                Source::Files(v) => !v.is_empty(),
                Source::Path(p) => !p.as_os_str().is_empty(),
                Source::Camera(_) => true,
            }).map_or_else(|| self.source(Some(&j.id)), Ok)?;
            for item in expand(&src)? {
                let picture = match &item {
                    Source::Camera(c) => o.grab.map_or_else(|| Err(PyErr::new("OSError", "no camera is connected to this program")), |g| g(c)),
                    Source::Path(p) => read(p),
                    Source::Files(_) => continue,
                };
                let mut r = picture.and_then(|m| self.run(&m, Some(&j.id))).unwrap_or_else(|e| RunResult::failed(&j.id, &j.name, e.msg));
                let from = match item {
                    Source::Camera(c) => format!("camera:{c}"),
                    Source::Path(p) => p.to_string_lossy().into_owned(),
                    Source::Files(_) => String::new(),
                };
                r.source = Some(from.clone());
                if !(o.only_failures && r.passed()) {
                    if let Some(f) = o.on_result.as_mut() {
                        f(&r);
                    }
                    if let (Some(d), Some(_)) = (&o.save_to, &r.image) {
                        let name = Path::new(&from).file_name().map_or(from.clone(), |n| n.to_string_lossy().into_owned());
                        let file = format!("{}__{}__{}.jpg", safe(&j.name), stem(&name).replace(':', "_"), r.verdict());
                        let labels = o.labels.unwrap_or(annotate::Labels::All);
                        imio::imwrite(&d.join(file), &r.annotated(&Draw { labels, ..Default::default() })?, &[], None);
                    }
                }
                out.push(r);
            }
        }
        Ok(out)
    }
    /// PASS only when every job ran and passed; INCOMPLETE when one had no
    /// picture.
    pub fn verdict(&self, results: &[RunResult]) -> &'static str {
        // nothing inspected is never a pass
        let ran = |j: &Entry| results.iter().any(|r| r.job_id == j.id);
        if results.is_empty() || results.iter().any(|r| r.verdict() == "ERROR") || !self.jobs.iter().all(ran) {
            return "INCOMPLETE";
        }
        if results.iter().all(RunResult::passed) { "PASS" } else { "FAIL" }
    }
}
impl std::fmt::Display for Application {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "<Application {}: {}>", self.name, self.jobs.iter().map(|j| j.name.as_str()).collect::<Vec<_>>().join(", "))
    }
}

fn read(p: &Path) -> PyResult<Mat> {
    imio::imread(p, ops::IMREAD_COLOR).ok_or_else(|| PyErr::new("OSError", format!("could not read {}", p.display())))
}
/// The pictures of a source: every one of a folder, each file of a list.
fn expand(s: &Source) -> PyResult<Vec<Source>> {
    const EXT: [&str; 7] = [".png", ".jpg", ".jpeg", ".avif", ".bmp", ".tif", ".tiff"];
    match s {
        Source::Files(v) => Ok(v.iter().map(|p| expand(&Source::Path(p.clone()))).collect::<PyResult<Vec<_>>>()?.concat()),
        Source::Path(d) if d.is_dir() => {
            let mut v: Vec<String> = std::fs::read_dir(d).map_err(|e| os_error(d, e))?.flatten()
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .filter(|n| EXT.iter().any(|x| n.to_lowercase().ends_with(x))).collect();
            v.sort();
            Ok(v.into_iter().map(|n| Source::Path(d.join(n))).collect())
        }
        one => Ok(vec![one.clone()]),
    }
}
/// `os.path.splitext(name)[0]`: dots at the start are part of the name.
fn stem(name: &str) -> &str {
    let lead = name.len() - name.trim_start_matches('.').len();
    name[lead..].rfind('.').map_or(name, |i| &name[..lead + i])
}
fn safe(name: &str) -> String {
    name.chars().map(|c| if alnum(c) || c == '-' || c == '_' { c } else { '_' }).collect()
}
