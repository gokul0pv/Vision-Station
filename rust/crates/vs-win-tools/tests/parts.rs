//! Find parts and Find text against the Python panel, step by step: what it
//! shows, the boxes on the picture, the checks it adds
//! (tools/record_win_tools.py, with the boards and networks of record_parts.py).
use serde_json::{json, Value};
use std::path::Path;
use std::rc::Rc;
use vs_canvas::region::ExtraBox;
use vs_canvas::types::Event;
use vs_ui::testing as t;
use vs_win_tools::{FindParts, Kind, SidePanel};

mod common;
use common::*;

/// The time a search took is each program's own.
fn timeless(s: &str) -> String {
    let Some(i) = s.find(" in ").map(|i| i + 4) else { return s.into() };
    let n = s[i..].find(|c: char| !c.is_ascii_digit() && c != '.').unwrap_or(0);
    if n > 2 && s[i + n..].starts_with(" s") { format!("{}#{}", &s[..i], &s[i + n..]) } else { s.into() }
}
fn a_box(b: &ExtraBox) -> Value {
    json!({"rect": [b.rect.x, b.rect.y, b.rect.w, b.rect.h], "angle": b.angle, "colour": b.pen.colour, "width": b.pen.width, "dashed": b.pen.dashed,
           "fill": b.fill.map_or(0, |f| f.1), "label": b.label, "tip": b.tooltip, "z": b.z})
}
fn state(p: &FindParts, ed: &Editor) -> Value {
    let v = p.view();
    let rows: Vec<Value> = v.rows.iter().map(|r| json!({
        "words": [r.label, r.found, r.name], "tips": ["", r.found_tip, r.name_tip], "kept": r.kept, "struck": [false, !r.kept, !r.kept],
        "ink": if r.kept { "text" } else { "text3" }, "colour": r.colour, "least": if v.of_text { Value::Null } else { json!(r.least) }, "least_tip": r.least_tip,
    })).collect();
    let (boxes, area) = p.boxes();
    let c = ed.canvas.borrow();
    let look = |id: u64| a_box(c.extra_box(id).expect("it is on the picture"));
    json!({"title": v.title, "modes": v.modes, "mode": v.mode, "area": v.area, "angle": v.angle, "can_turn": v.can_turn, "find": v.find, "can_find": v.can_find,
           "can_like": v.can_like, "searching": v.progress.is_some(), "status": timeless(&v.status), "sensitivity": v.sensitivity,
           "sensitivity_text": v.sensitivity.to_string(), "any_angle": v.any_angle, "alike": v.alike, "alike_text": format!("{:.2}", v.alike as f64 / 100.0),
           "seated": v.seated, "of_parts": vec![!v.of_text; 4], "reads": v.reads, "confidence": v.confidence, "columns": v.columns, "rows": rows, "selected": v.selected,
           "add": v.add, "can_add": v.can_add, "boxes": boxes.into_iter().map(look).collect::<Vec<_>>(), "area_box": area.map(look)})
}
fn kind(v: &Value) -> Kind {
    if v == "text" { Kind::Text } else { Kind::Parts }
}

/// One step on the panel; what else Python said of it.
fn step(p: &Rc<FindParts>, ed: &Editor, b: &Bench, s: &Value, out: &mut Vec<String>) {
    let (i, row, column) = (s["i"].as_u64().unwrap_or(0) as usize, s["row"].as_u64().unwrap_or(0) as usize, s["column"].as_u64().unwrap_or(0) as usize);
    let settle = || assert!(t::until(120.0, || !p.busy()), "it takes too long");
    let draw = |roi| ed.drawing.borrow_mut().take().expect("a box is asked for")(roi);
    match st(&s["op"]) {
        "open" => {}
        "mode" => p.choose_mode(i),
        "kind" => p.set_kind(kind(&s["kind"])),
        "area" => match roi(&s["roi"]) {
            Some(r) => {
                p.draw_area();
                assert_eq!(p.view().status, "Drag a box round the area to search on the picture.");
                draw(r);
            }
            None => p.set_area(None),
        },
        "turn" => p.turn_area(num(&s["v"])),
        "area_moved" => {
            let (id, r, a) = (p.boxes().1.unwrap(), roi(&s["roi"]).unwrap(), num(&s["angle"]));
            place(ed, id, r, a);
            ed.event(&**p, Event::ExtraChanged(id, r, a));
        }
        "find" | "find_then_area" | "find_then_mode" => {
            p.find();
            differ(&state(p, ed), &s["during"], "during", out);
            match st(&s["op"]) {
                "find_then_area" => p.set_area(Some([60, 50, 250, 180])),
                "find_then_mode" => p.choose_mode(i),
                _ => {}
            }
            differ(&state(p, ed), &s["busy"], "busy", out);
            settle();
        }
        "similar" => {
            p.draw_like();
            assert_eq!(p.view().status, "Drag a box round one part on the picture.");
            draw(roi(&s["roi"]).unwrap());
            differ(&state(p, ed), &s["during"], "during", out);
            settle();
        }
        "sens" => {
            p.set_sensitivity(num(&s["v"]) as i64);
            settle();
        }
        "click_box" => ed.event(&**p, Event::ExtraClicked(p.boxes().0[i])),
        "box_moved" => {
            let (id, r, a) = (p.boxes().0[i], roi(&s["roi"]).unwrap(), num(&s["angle"]));
            place(ed, id, r, a);
            ed.event(&**p, Event::ExtraChanged(id, r, a));
            settle();
        }
        "keep" => p.keep_all(s["on"] == true),
        "row" => p.click_row(row),
        "twice" => {
            // Slint tells of both clicks, Qt of one
            p.click_row(row);
            p.click_row(row);
            differ(&json!(p.double_click_row(row, column)), &s["may"], "may", out);
        }
        "cell" => p.edit_cell(row, column, st(&s["text"])),
        "least" => p.set_threshold(row, num(&s["v"])),
        "select" => p.select_row(row),
        "any" => p.set_any_angle(s["on"] == true),
        "alike" => p.set_alike(num(&s["v"]) as i64),
        "seated" => p.set_seated(s["on"] == true),
        "confidence" => p.set_confidence(num(&s["v"])),
        "add" => {
            let had = list(&b.job().spec["tools"]).len();
            differ(&json!(p.add_checks()), &s["ids"], "ids", out);
            differ(&json!(list(&b.job().spec["tools"])[had..]), &s["tools"], "tools", out);
            let said = ed.said.take().pop().unwrap_or_default();
            differ(&json!(said), &s["said"], "said", out);
            let lib = vs_engine::part_library::Library::at(&vs_engine::paths::home().join("part_library"));
            differ(&lib.entries().iter().map(|e| json!([e["name"], e["w"], e["h"]])).collect(), &s["library"], "library", out);
        }
        other => panic!("{other}?"),
    }
}
/// The mouse has moved the box already when the canvas tells of it.
fn place(ed: &Editor, id: u64, r: [i64; 4], angle: f64) {
    let c = &mut *ed.canvas.borrow_mut();
    let b = c.extra_box_mut(id).unwrap();
    (b.rect, b.angle) = (ExtraBox::new(r, b.pen).rect, angle.rem_euclid(360.0));
}

fn session(s: &Value, boards: &Path, out: &mut Vec<String>) -> usize {
    let img = s["picture"].as_str().map(|n| read(&boards.join(format!("{n}.png"))));
    let b = Bench::new(json!({}), img.as_ref(), |_| ());
    let ed = Editor::new(&b.c);
    let steps = list(&s["steps"]);
    let p = FindParts::new(ed.clone(), kind(&steps[0]["kind"]));
    let mut n = 0;
    for (i, step_) in steps.iter().enumerate() {
        let mut bad = vec![];
        step(&p, &ed, &b, step_, &mut bad);
        differ(&state(&p, &ed), &step_["state"], "state", &mut bad);
        n += count(step_);
        out.extend(bad.into_iter().map(|d| format!("{} step {i} {}: {d}", s["picture"], step_["op"])));
    }
    let (boxes, area) = p.boxes();
    p.draw_area();
    p.close();
    p.close();
    assert!(boxes.iter().chain(&area).all(|id| ed.canvas.borrow().extra_box(*id).is_none()), "nothing stays on the picture");
    assert!(ed.drawing.borrow().is_none() && ed.closed.get() == 1 && !p.busy());
    n
}

#[test]
fn same_as_python() {
    let dir = cases("VS_TOOLS_CASES", "win-tools").join("parts");
    // a home of its own: two runs at once took each other's library away
    let home = std::env::temp_dir().join(format!("vs-win-tools-parts-{}", std::process::id()));
    copy(&dir.join("home"), &home);
    // the program's folder and the networks are looked for once
    unsafe {
        for (k, v) in [("VS_HOME", home.clone()), ("VS_BACKBONE", home.join("backbone.onnx")), ("VS_PART_MODEL", home.join("models/parts/parts_general.onnx")), ("VS_DEVICE", "CPU".into())] {
            std::env::set_var(k, v);
        }
    }
    let lib = home.join("part_library");
    let _ = std::fs::remove_dir_all(&lib);
    copy(&dir.join("library"), &lib);
    t::no_screen();
    let (mut n, mut bad, all) = (0, vec![], lines(&dir.join("parts.jsonl")));
    for s in &all {
        n += session(s, &dir, &mut bad);
    }
    let _ = std::fs::remove_dir_all(&home);
    report("find parts", all.len(), all.iter().map(|s| list(&s["steps"]).len()).sum(), n, &bad);
}
