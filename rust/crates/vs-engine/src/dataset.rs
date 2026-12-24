//! Pictures labelled for a detector, kept beside the job, and their export as
//! a training folder for Vision on Rust.
use crate::imio;
use crate::{PyErr, PyResult};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use vs_core::pyrandom::Random;
use vs_cv::ops::IMREAD_COLOR;

const COLOURS: [&str; 10] = ["#00A8FF", "#FF3B9A", "#18C25A", "#FFA000", "#B36BFF", "#FF6B4A", "#00D4C8", "#FFE14A", "#7A8CFF", "#FF5C8A"];

pub struct Dataset {
    folder: PathBuf,
    pub classes: Vec<String>,
    /// picture's name: its boxes, each {cls, x, y, w, h}
    pub boxes: Map<String, Value>,
}
fn failed(p: &Path) -> impl Fn(std::io::Error) -> PyErr + '_ {
    move |e| PyErr::new("OSError", format!("{}: {e}", p.display()))
}
fn boxes_of(v: &Value) -> &[Value] {
    v.as_array().map_or(&[], Vec::as_slice)
}
fn class(b: &Value) -> i64 {
    b["cls"].as_i64().unwrap_or(-1)
}
fn num(b: &Value, k: &str) -> f64 {
    b[k].as_f64().unwrap_or(0.0)
}

impl Dataset {
    pub fn open(job: &Path) -> PyResult<Dataset> {
        let dir = job.join("dataset");
        std::fs::create_dir_all(&dir).map_err(failed(&dir))?;
        let p = dir.join("labels.json");
        let mut d = Dataset { folder: job.into(), classes: vec![], boxes: Map::new() };
        if p.exists() {
            let v: Value = serde_json::from_slice(&std::fs::read(&p).map_err(failed(&p))?).map_err(|e| PyErr::value(format!("{}: {e}", p.display())))?;
            d.classes = v["classes"].as_array().into_iter().flatten().filter_map(|c| c.as_str().map(String::from)).collect();
            d.boxes = v["boxes"].as_object().cloned().unwrap_or_default();
        }
        Ok(d)
    }
    pub fn save(&self) -> PyResult<()> {
        let p = self.folder.join("dataset/labels.json");
        vs_store::atomic::write_json(&p, &json!({"classes": self.classes, "boxes": self.boxes}), Some(1)).map_err(failed(&p))
    }
    /// The class's number, new or not.
    pub fn add_class(&mut self, name: &str) -> PyResult<Option<usize>> {
        let name = crate::py::strip(name);
        if name.is_empty() {
            return Ok(None);
        }
        if !self.classes.iter().any(|c| c == name) {
            self.classes.push(name.into());
            self.save()?;
        }
        Ok(self.classes.iter().position(|c| c == name))
    }
    /// The class and its boxes gone, and the later classes moved up.
    pub fn remove_class(&mut self, name: &str) -> PyResult<()> {
        let Some(k) = self.classes.iter().position(|c| c == name) else { return Ok(()) };
        self.classes.remove(k);
        for v in self.boxes.values_mut() {
            let Some(v) = v.as_array_mut() else { continue };
            v.retain(|b| class(b) != k as i64);
            for b in v {
                let c = class(b);
                if c > k as i64 {
                    b["cls"] = json!(c - 1);
                }
            }
        }
        self.save()
    }
    pub fn colour(&self, class: usize) -> &'static str {
        COLOURS[class % COLOURS.len()]
    }
    pub fn name(&self, class: i64) -> &str {
        usize::try_from(class).ok().and_then(|k| self.classes.get(k)).map_or("?", String::as_str)
    }
    pub fn get(&self, picture: &str) -> &[Value] {
        self.boxes.get(picture).map_or(&[], boxes_of)
    }
    pub fn set(&mut self, picture: &str, boxes: Vec<Value>) -> PyResult<()> {
        self.boxes.insert(picture.into(), boxes.into());
        self.save()
    }
    pub fn stats(&self) -> Value {
        let mut each: Map<String, Value> = self.classes.iter().map(|c| (c.clone(), json!(0))).collect();
        for b in self.boxes.values().flat_map(boxes_of) {
            let n = each.entry(self.name(class(b))).or_insert(json!(0));
            *n = json!(n.as_u64().unwrap_or(0) + 1);
        }
        let sizes = || self.boxes.values().map(|b| boxes_of(b).len());
        json!({"images_labelled": sizes().filter(|n| *n > 0).count(), "total_boxes": sizes().sum::<usize>(), "per_class": each})
    }
    /// What ruins a model, told before the training and not after it.
    pub fn warnings(&self) -> Vec<String> {
        let s = self.stats();
        let mut w = vec![];
        if self.classes.is_empty() {
            w.push("No classes defined yet.".into());
        }
        let n = s["images_labelled"].as_u64().unwrap_or(0);
        if n < 50 {
            w.push(format!("Only {n} labelled images. Aim for 100 or more per class, shot across the lighting and part variation you actually see on the line."));
        }
        let each: Vec<(&String, u64)> = s["per_class"].as_object().into_iter().flatten().map(|(k, v)| (k, v.as_u64().unwrap_or(0))).collect();
        for (name, n) in &each {
            if *n == 0 {
                w.push(format!("Class '{name}' has no examples — it cannot be learned."));
            } else if *n < 40 {
                w.push(format!("Class '{name}' has only {n} examples. Under about 40 the model will miss it often."));
            }
        }
        let some: Vec<u64> = each.iter().map(|e| e.1).filter(|n| *n > 0).collect();
        if some.len() > 1 && some.iter().max() > some.iter().min().map(|m| 8 * m).as_ref() {
            w.push("Classes are badly imbalanced. The rare class will be under-detected; add more examples of it.".into());
        }
        w
    }
    /// Pictures and labels as a YOLO folder, with what trains it. One in five
    /// pictures is kept back to test with.
    pub fn export(&self, out: &Path) -> PyResult<Value> {
        let from = self.folder.join("images");
        let mut names: Vec<&String> = self.boxes.iter().filter(|(n, b)| !boxes_of(b).is_empty() && from.join(n).exists()).map(|b| b.0).collect();
        names.sort();
        if names.is_empty() || self.classes.is_empty() {
            return Err(PyErr::value("Nothing to export — label some images first."));
        }
        Random::new(0).shuffle(&mut names);
        let cut = if names.len() > 1 { ((names.len() as f64 * 0.8) as usize).max(1) } else { 1 };
        let val = if cut < names.len() { &names[cut..] } else { &names[..1] };
        let split = [("train", &names[..cut]), ("val", val)];
        for (part, some) in split {
            let (images, labels) = (out.join("images").join(part), out.join("labels").join(part));
            for d in [&images, &labels] {
                std::fs::create_dir_all(d).map_err(failed(d))?;
            }
            for n in some {
                let (src, dst) = (from.join(n), images.join(n));
                std::fs::copy(&src, &dst).map_err(failed(&dst))?;
                let Some(img) = imio::imread(&src, IMREAD_COLOR) else { continue };
                let (w, h) = (img.cols() as f64, img.rows() as f64);
                let lines: Vec<String> = boxes_of(&self.boxes[n.as_str()]).iter().filter_map(|b| {
                    let (x, y) = (num(b, "x").max(0.0), num(b, "y").max(0.0));
                    let (bw, bh) = (num(b, "w").min(w - x), num(b, "h").min(h - y));
                    (bw > 1.0 && bh > 1.0).then(|| format!("{} {:.6} {:.6} {:.6} {:.6}", class(b), (x + bw / 2.0) / w, (y + bh / 2.0) / h, bw / w, bh / h))
                }).collect();
                let p = labels.join(format!("{}.txt", Path::new(n).file_stem().unwrap_or_default().to_string_lossy()));
                std::fs::write(&p, lines.join("\n")).map_err(failed(&p))?;
            }
        }
        let whole = std::path::absolute(out).map_err(failed(out))?.to_string_lossy().into_owned();
        let names: Vec<String> = self.classes.iter().enumerate().map(|(i, c)| format!("  {i}: {c}")).collect();
        let yaml = format!("path: {}\ntrain: images/train\nval: images/val\n\nnames:\n{}\n", whole.replace('\\', "/"), names.join("\n"));
        let (train, val) = (split[0].1.len(), split[1].1.len());
        let readme = README.replace("{train}", &train.to_string()).replace("{val}", &val.to_string()).replace("{classes}", &self.classes.join(", "));
        for (name, text) in [("data.yaml", yaml), ("train.bat", TRAIN.replace('\n', "\r\n")), ("README.txt", readme)] {
            let p = out.join(name);
            std::fs::write(&p, text).map_err(failed(&p))?;
        }
        Ok(json!({"train": train, "val": val, "classes": self.classes.len(), "path": whole}))
    }
}
const TRAIN: &str = include_str!("../data/train.bat.txt");
const README: &str = include_str!("../data/dataset_readme.txt");
