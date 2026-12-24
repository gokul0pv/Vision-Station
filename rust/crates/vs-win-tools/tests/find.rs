//! Find picture against the Python window, step by step, over the same folders.
use serde_json::{json, Value};
use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use vs_store::picture_index::PictureIndex;
use vs_ui::testing as t;
use vs_win_tools::find::{cells, Finder, Open};

mod common;
use common::*;

fn below(p: &str, dir: &Path) -> String {
    Path::new(p).strip_prefix(dir).map_or(p.into(), |r| r.display().to_string())
}
fn state(f: &Finder, dir: &Path) -> Value {
    let v = f.view();
    let on = v.current.is_some();
    json!({"rows": v.rows.iter().map(|p| cells(p).0).collect::<Vec<_>>(), "tones": v.rows.iter().map(|p| cells(p).1).collect::<Vec<_>>(),
           "tips": v.rows.iter().map(|p| below(&p.path, dir)).collect::<Vec<_>>(), "current": v.current, "picture": v.preview.is_some(),
           "words": if v.preview.is_some() { "" } else { v.words }, "where": v.place, "path": below(&v.path, dir), "status": v.status.replace(&dir.display().to_string(), "#"),
           "can": [on, on]})
}

fn session(s: &Value, dir: &Path, out: &mut Vec<String>) -> usize {
    let folders: Vec<PathBuf> = list(&s["folders"]).iter().map(|f| dir.join(st(f))).collect();
    let opened: Rc<RefCell<Vec<Value>>> = Rc::default();
    let (to, d) = (opened.clone(), dir.to_path_buf());
    let index = Arc::<PictureIndex>::default();
    let f = Finder::new(index.clone(), move || folders.clone(), move |o| {
        let (how, p) = match o {
            Open::Picture(p) => ("picture", p),
            Open::InFolder(p) => ("folder", p),
        };
        to.borrow_mut().push(json!([how, below(&p.display().to_string(), &d)]));
        true
    });
    let mut n = 0;
    for (i, step) in list(&s["steps"]).iter().enumerate() {
        opened.borrow_mut().clear();
        match st(&step["op"]) {
            "open" if i == 0 => {}
            "type" => f.set_query(st(&step["text"])),
            "which" => f.set_which(step["i"].as_u64().unwrap() as usize),
            "originals" => f.set_originals(step["on"] == true),
            "enter" => f.enter(),
            "down" => assert_eq!(f.first(), !f.view().rows.is_empty()),
            "select" => f.select(step["row"].as_u64().unwrap() as usize),
            "open" => f.open_picture(),
            "folder" => f.show_in_folder(),
            other => panic!("{other}?"),
        }
        assert!(t::until(10.0, || !index.scanning()));
        t::wait(600);
        assert!(t::until(10.0, || !f.reading()));
        let mut bad = vec![];
        if i > 0 {
            differ(&json!(*opened.borrow()), &step["opened"], "opened", &mut bad);
        }
        differ(&state(&f, dir), &step["state"], "state", &mut bad);
        if !step["loads"].is_null() {
            differ(&json!(f.loads()), &step["loads"], "loads", &mut bad);
        }
        n += count(step);
        out.extend(bad.into_iter().map(|d| format!("{} step {i} {}: {d}", s["folders"], step["op"])));
    }
    // a click that comes when the list has grown shorter (Qt's table has no such row to click)
    f.select(f.view().rows.len() + 3);
    assert!(f.view().current.is_none());
    n
}

#[test]
fn same_as_python() {
    t::no_screen();
    let (mut n, mut bad, all) = (0, vec![], recorded("find"));
    for (dir, all) in &all {
        for s in all {
            n += session(s, dir, &mut bad);
        }
    }
    let all: Vec<_> = all.iter().flat_map(|a| &a.1).collect();
    report("find picture", all.len(), all.iter().map(|s| list(&s["steps"]).len()).sum(), n, &bad);
}
