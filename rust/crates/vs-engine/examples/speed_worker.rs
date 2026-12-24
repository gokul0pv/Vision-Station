//! The Rust side of tools/speed_compare.py: inspects when told to and says how
//! long each step took. One request a line: {"job", "picture", "only", "out"}.
//! With "only" (some checks alone) the picture stays loaded and nothing is drawn.
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;
use vs_cv::{ops, Mat};
use vs_engine::annotate::{self, Draw, Labels};
use vs_engine::{imio, Options, Project};

const JPEG_QUALITY: i32 = 1;

fn one(jobs: &mut HashMap<String, Project>, pictures: &mut HashMap<String, Mat>, q: &Value) -> Result<Value, String> {
    let name = q["job"].as_str().ok_or("no job")?;
    if !jobs.contains_key(name) {
        jobs.insert(name.into(), Project::load(Path::new(name)).map_err(|e| e.to_string())?);
    }
    let p = &jobs[name];
    let alone = q["only"].is_array();
    let tools = q["only"].as_array().map(|ids| p.tools.iter().filter(|t| ids.iter().any(|i| i == t.id.as_str())).cloned().collect());
    let file = q["picture"].as_str().unwrap_or("");
    if alone && !pictures.contains_key(file) {
        pictures.insert(file.into(), imio::imread(Path::new(file), ops::IMREAD_COLOR).ok_or("no picture")?);
    }
    let mut at = Instant::now();
    let mut lap = || {
        let ms = at.elapsed().as_secs_f64() * 1000.0;
        at = Instant::now();
        ms
    };
    let img = if alone { pictures[file].clone() } else { imio::imread(Path::new(file), ops::IMREAD_COLOR).ok_or("no picture")? };
    let read = lap();
    let r = p.inspect(img.clone(), Options { tools, ..Default::default() }).map_err(|e| e.to_string())?;
    let checks = lap();
    if alone {
        return Ok(json!({"read": 0, "checks": checks, "draw": 0, "write": 0, "verdict": r.verdict(), "tools": r.json["tools"]}));
    }
    let pic = annotate::draw(&img, &r.json, &Draw { banner: true, title: "job", labels: Labels::All, ..Default::default() }).map_err(|e| e.to_string())?;
    let draw = lap();
    imio::save(&PathBuf::from(q["out"].as_str().unwrap_or("")), &pic, &[JPEG_QUALITY, 97], None)?;
    let write = lap();
    Ok(json!({"read": read, "checks": checks, "draw": draw, "write": write, "verdict": r.verdict(), "tools": r.json["tools"]}))
}
fn main() {
    let (mut jobs, mut pictures) = (HashMap::new(), HashMap::new());
    let mut out = std::io::stdout();
    for line in std::io::stdin().lock().lines().map_while(Result::ok) {
        let a = serde_json::from_str(&line).map_err(|e| e.to_string()).and_then(|q| one(&mut jobs, &mut pictures, &q));
        writeln!(out, "{}", a.unwrap_or_else(|e| json!({"error": e}))).unwrap();
        out.flush().unwrap();
    }
}
