//! One side of a job at the teaching table: its good and bad example
//! pictures, and training, testing and tuning a check with them. The folder a
//! picture is in is its label, so a set can be mended in a file browser.
use crate::advanced;
use crate::base::{Ctx, Tool};
use crate::py::{rf, truthy, Dict};
use crate::tools::{self, learned};
use crate::{imio, Options, Project, PyErr, PyResult};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use vs_cv::ops::{self, AREA, IMREAD_COLOR};
use vs_cv::Mat;

const PICTURES: &[&str] = &["png", "jpg", "jpeg", "avif", "bmp", "tif", "tiff"];

fn label(good: bool) -> &'static str {
    if good { "ok" } else { "ng" }
}
pub fn example_folder(side: &Path, tool: &str, good: bool) -> PathBuf {
    side.join("training").join(tool).join(label(good))
}
/// A check's example pictures, good ones first.
pub fn examples(side: &Path, tool: &str) -> Vec<(PathBuf, bool)> {
    [true, false].into_iter().flat_map(|good| {
        let mut v: Vec<PathBuf> = std::fs::read_dir(example_folder(side, tool, good)).into_iter().flatten().flatten().map(|e| e.path())
            .filter(|p| !p.file_name().is_some_and(|n| n.to_string_lossy().starts_with('.')))
            .filter(|p| p.extension().is_some_and(|e| PICTURES.contains(&e.to_string_lossy().to_lowercase().as_str()))).collect();
        v.sort();
        v.into_iter().map(move |p| (p, good))
    }).collect()
}
fn failed(p: &Path) -> PyErr {
    PyErr::new("OSError", format!("could not write {}", p.display()))
}
pub fn add_example(side: &Path, tool: &str, img: &Mat, good: bool) -> PyResult<PathBuf> {
    let d = example_folder(side, tool, good);
    std::fs::create_dir_all(&d).map_err(|_| failed(&d))?;
    let ms = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |t| t.as_millis());
    // two in one millisecond are two pictures
    let p = (ms..).map(|n| d.join(format!("{}_{n}.png", label(good)))).find(|p| !p.exists()).unwrap_or_default();
    if imio::imwrite(&p, img, &[], None) { Ok(p) } else { Err(failed(&p)) }
}
/// Where a check's own model is, in the job's folder.
pub fn model_of(tool: &str) -> String {
    format!("models/{tool}.npz")
}
/// Moves an example between good and bad.
pub fn relabel(p: &Path, good: bool) -> PyResult<PathBuf> {
    let (Some(tool), Some(name)) = (p.parent().and_then(Path::parent), p.file_name()) else { return Err(failed(p)) };
    let to = tool.join(label(good)).join(name);
    std::fs::create_dir_all(tool.join(label(good))).and_then(|_| std::fs::rename(p, &to)).map_err(|_| failed(&to))?;
    Ok(to)
}

impl Project {
    fn spec_of(&self, tool: &str) -> PyResult<usize> {
        let all = self.spec.get("tools").and_then(Value::as_array);
        all.into_iter().flatten().position(|t| t["id"] == tool).ok_or_else(|| PyErr::new("KeyError", crate::py::quoted(tool)))
    }
    /// A picture with this side's fixture found in it.
    pub fn placed(&self, img: &Mat) -> PyResult<Ctx> {
        let mut c = Ctx { reference: self.reference.clone(), folder: self.folder.to_string_lossy().into(), ..Default::default() };
        let all = self.spec.get("tools").and_then(Value::as_array);
        let on = |t: &&Value| t["type"] == "align" && t.get("params").and_then(|p| p.get("enabled")).is_none_or(|e| truthy(Some(e)));
        if let Some(t) = all.into_iter().flatten().find(on) {
            tools::run(&Tool::new(t)?, img, &mut c)?;
        }
        Ok(c)
    }
    /// The whole side run on every example of a check, its judgement beside
    /// the example's label. Not the check alone: some read what earlier ones
    /// found, and one whose fixture is lost would fail on the line too. A bad
    /// part passed is an escape, and matters most.
    pub fn evaluate(&self, tool: &str) -> PyResult<Value> {
        let mut rows = vec![];
        let (mut good, mut bad, mut rejects, mut escapes) = (0, 0, 0, 0);
        for (path, fine) in examples(&self.folder, tool) {
            let Some(img) = imio::imread(&path, IMREAD_COLOR) else { continue };
            let q = self.inspect(img, Options { source: "validation", ..Default::default() })?;
            let (status, score, message) = match q.results.iter().find(|r| r.tool_id == tool) {
                Some(r) => (r.status.clone(), r.score, r.message.clone()),
                None => ("fail".into(), 0.0, "did not run - an earlier step stopped the inspection".into()),
            };
            let correct = (status == "pass") == fine;
            *if fine { &mut good } else { &mut bad } += 1;
            *if fine { &mut rejects } else { &mut escapes } += usize::from(!correct);
            // as the result tells it
            let score = if score.is_finite() { rf(score, 4) } else { score };
            rows.push(json!({"path": path, "label": label(fine), "status": status, "score": score, "message": message, "correct": correct}));
        }
        Ok(json!({"rows": rows, "ok_total": good, "ng_total": bad, "false_rejects": rejects, "escapes": escapes, "all_correct": rejects + escapes == 0}))
    }
    /// A check's pass mark set from its examples: midway between the worst
    /// good one and the best bad one, or left alone when they overlap.
    pub fn tune(&mut self, tool: &str) -> PyResult<Value> {
        let v = self.find_mark(tool)?;
        if v["separates"] == true {
            self.set_param(tool, v["param"].as_str().unwrap_or(""), v["new"].clone())?;
        }
        Ok(v)
    }
    /// One setting of a check, saved with the job.
    pub fn set_param(&mut self, tool: &str, key: &str, value: Value) -> PyResult<()> {
        let at = self.spec_of(tool)?;
        let mut spec: Dict = self.spec.clone();
        if !spec["tools"][at]["params"].is_object() {
            spec["tools"][at]["params"] = json!({});
        }
        spec["tools"][at]["params"][key] = value;
        self.save(spec)
    }
    /// What `tune` would set; nothing is saved.
    pub fn find_mark(&self, tool: &str) -> PyResult<Value> {
        let at = self.spec_of(tool)?;
        let ty = self.spec["tools"][at]["type"].as_str().unwrap_or("").to_string();
        // only where the score does not depend on the mark
        if !matches!(ty.as_str(), "presence" | "align") {
            return Err(PyErr::value(format!("{ty} has no single score threshold to tune")));
        }
        const MARK: &str = "min_score";
        let ev = self.evaluate(tool)?;
        let of = |l: &str| ev["rows"].as_array().into_iter().flatten().filter(|r| r["label"] == l).filter_map(|r| r["score"].as_f64()).collect::<Vec<_>>();
        let (ok, ng) = (of("ok"), of("ng"));
        if ok.is_empty() || ng.is_empty() {
            return Err(PyErr::value("tuning needs at least one OK and one NG image"));
        }
        let (low, high) = (ok.iter().copied().fold(f64::INFINITY, f64::min), ng.iter().copied().fold(f64::NEG_INFINITY, f64::max));
        let margin = low - high;
        let old = self.spec["tools"][at]["params"].get(MARK).cloned();
        let mut new = old.clone();
        if margin > 0.0 {
            new = Some(json!(rf((low + high) / 2.0, 3)));
        }
        Ok(json!({"param": MARK, "old": old, "lowest_ok": low, "highest_ng": high, "margin": margin, "separates": margin > 0.0, "new": new}))
    }
    /// Trains a check from its examples and points it at the model. The bad
    /// pictures that could not be told from good ones are named.
    pub fn train_check(&mut self, tool: &str) -> PyResult<Value> {
        let rel = model_of(tool);
        let report = self.learn_check(tool, &self.folder.join(&rel))?;
        self.set_param(tool, "model", rel.into())?;
        Ok(report)
    }
    /// The model written to `out`; the recipe is not touched.
    pub fn learn_check(&self, tool: &str, out: &Path) -> PyResult<Value> {
        let at = self.spec_of(tool)?;
        let all = examples(&self.folder, tool);
        let samples: Vec<(Mat, bool)> = all.iter().filter_map(|(p, good)| Some((imio::imread(p, IMREAD_COLOR)?, *good))).collect();
        if !samples.iter().any(|s| s.1) {
            return Err(PyErr::value("add at least one OK image before training"));
        }
        let models = self.folder.join("models");
        std::fs::create_dir_all(&models).map_err(|_| failed(&models))?;
        let t = Tool::new(&self.spec["tools"][at])?;
        let mut report = learned::train(&t, &samples, &|m| self.placed(m), out)?;
        let bad: Vec<&PathBuf> = all.iter().filter(|e| !e.1).map(|e| &e.0).collect();
        let mixed: Vec<&PathBuf> = report["unseparated_ng"].as_array().into_iter().flatten().filter_map(|i| bad.get(i.as_u64()? as usize).copied()).collect();
        report["unseparated_ng_paths"] = json!(mixed);
        Ok(report)
    }
    /// An example as its check sees it, found and turned upright: in the whole
    /// photograph a scratch is too small to see.
    pub fn thumb(&self, tool: &Value, path: &Path, width: usize, tallest: usize) -> PyResult<Option<Mat>> {
        let Some(img) = imio::imread(path, IMREAD_COLOR) else { return Ok(None) };
        let cut = Tool::new(tool).and_then(|t| Ok(t.crop(&img, self.placed(&img)?.fx())?.patch)).ok().filter(|p| !p.is_empty());
        let p = cut.unwrap_or(img);
        let h = ((width * p.rows()) as f64 / p.cols() as f64) as usize;
        Ok(Some(ops::resize(&p, width as i32, h.min(tallest).max(1) as i32, AREA)?))
    }
    /// The job's own network and its good examples gone.
    pub fn forget_network(&mut self) -> PyResult<()> {
        advanced::forget_pictures(&self.folder);
        let d = advanced::folder_of(&self.folder);
        if d.exists() {
            std::fs::remove_dir_all(&d).map_err(|e| PyErr::new("OSError", format!("{}: {e}", d.display())))?;
        }
        self.network = None;
        Ok(())
    }
}
/// What `evaluate` found, in words, and how good that is: "good", "warn",
/// "bad" or "none". A test of nothing is not shown as a success.
pub fn summary(ev: &Value) -> (String, &'static str) {
    let n = |k: &str| ev[k].as_u64().unwrap_or(0);
    if ev["rows"].as_array().is_none_or(Vec::is_empty) {
        return ("No OK or NG images yet - add some, then test.".into(), "none");
    }
    let (good, bad, rejects, escapes) = (n("ok_total"), n("ng_total"), n("false_rejects"), n("escapes"));
    let text = format!("OK {}/{good} passed   NG {}/{bad} rejected", good - rejects, bad - escapes);
    if escapes > 0 {
        return (format!("{text}   -   {escapes} ESCAPE{}: a bad part would ship", if escapes > 1 { "S" } else { "" }), "bad");
    }
    if rejects > 0 {
        return (format!("{text}   -   {rejects} false reject{}", if rejects > 1 { "s" } else { "" }), "warn");
    }
    if bad == 0 {
        return (format!("{text}   -   no NG images, so nothing shows it can reject a bad part"), "warn");
    }
    (text, "good")
}
