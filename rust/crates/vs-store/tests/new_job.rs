//! A new job differs from Python on purpose (24 December 2026):
//! Python lists the job first and writes where its pictures come from after
//! that. When this fails (disk full), the job inspects its own teach picture
//! and always passes.
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use vs_core::py::Dict;
use vs_store::job::Job;

fn app(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("vs-newjob-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    Job::create(&d, "App").unwrap();
    d
}
fn read(p: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap()
}
fn source() -> Dict {
    json!({"image_source": {"mode": "folder", "folder": "C:/parts"}, "light_level": 40}).as_object().unwrap().clone()
}

#[test]
fn the_picture_source_is_in_the_recipe_from_the_start() {
    let d = app("whole");
    let mut j = Job::load(&d).unwrap();
    j.add_side_with("top", "Top", &json!([]), &source()).unwrap();
    // the keys in Python's order
    let recipe = read(&j.side_folder("top").join("project.json"));
    assert_eq!(recipe.to_string(), json!({"id": "top", "name": "Top", "tools": [], "image_source": {"mode": "folder", "folder": "C:/parts"}, "light_level": 40}).to_string());
    assert_eq!(read(&d.join("job.json"))["sides"], json!([{"id": "top", "name": "Top"}]));
    std::fs::remove_dir_all(d).unwrap();
}
#[test]
fn a_recipe_that_cannot_be_written_makes_no_job() {
    let d = app("refused");
    let mut j = Job::load(&d).unwrap();
    // a folder where the recipe should go: refused on every system
    std::fs::create_dir_all(j.side_folder("top").join("project.json/x")).unwrap();
    assert!(j.add_side_with("top", "Top", &json!([]), &source()).is_err());
    assert!(j.sides().is_empty() && Job::load(&d).unwrap().sides().is_empty());
    std::fs::remove_dir_all(d).unwrap();
}
