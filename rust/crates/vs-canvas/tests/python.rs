//! The same pointer, wheel and keys as in tools/record_canvas.py must do the
//! same as Python's canvas.
use serde_json::{json, Value};
use std::collections::BTreeMap;
use vs_canvas::region::{ink_on, result_tag, rgb, Body};
use vs_canvas::*;
mod common;
use common::{load, picture, same};

/// Places are picture pixels.
const NEAR: f64 = 1e-6;
/// A tag is as wide as its words: two text engines agree to this share of a letter.
const WORDS: f64 = 0.001;

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap()
}
fn us(v: &Value) -> usize {
    v.as_u64().unwrap() as usize
}
fn s(v: &Value) -> &str {
    v.as_str().unwrap()
}
fn mods(v: &Value) -> Mods {
    let t = s(v);
    Mods { shift: t.contains('s'), ctrl: t.contains('c'), alt: t.contains('a') }
}
fn button(c: char) -> Button {
    match c {
        'l' => Button::Left,
        'r' => Button::Right,
        _ => Button::Middle,
    }
}
fn key(t: &str) -> Key {
    match t {
        "space" => Key::Space,
        "left" => Key::Left,
        "right" => Key::Right,
        "up" => Key::Up,
        "down" => Key::Down,
        "pageup" => Key::PageUp,
        "pagedown" => Key::PageDown,
        "return" => Key::Return,
        "escape" => Key::Escape,
        "delete" => Key::Delete,
        "backspace" => Key::Backspace,
        c => Key::Char(c.chars().next().unwrap()),
    }
}
fn roi(v: &Value) -> Roi {
    std::array::from_fn(|i| v[i].as_i64().unwrap())
}
fn rect(v: &Value) -> Rect {
    Rect::new(f(&v[0]), f(&v[1]), f(&v[2]), f(&v[3]))
}
fn pts(v: &[P]) -> Value {
    json!(v.iter().map(|q| [q.x, q.y]).collect::<Vec<_>>())
}

/// An event as Python's recorder writes it.
fn event(e: &Event, boxes: &[u64]) -> Value {
    let nth = |u: &u64| boxes.iter().position(|b| b == u).unwrap();
    match e {
        Event::EditBegan(t) => json!(["editBegan", t]),
        Event::LiveGeometry(t, r) => json!(["liveGeometry", t, r]),
        Event::GeometryCommitted(t, r) => json!(["geometryCommitted", t, r]),
        Event::AngleChanged(t, a) => json!(["angleChanged", t, a]),
        Event::PolygonCommitted(t, v) => json!(["polygonCommitted", t, pts(v)]),
        Event::SelectionChanged(v) => json!(["selectionChanged", sorted(v)]),
        Event::DuplicateRequested(v) => json!(["duplicateRequested", sorted(v)]),
        Event::DeleteRequested(v) => json!(["deleteRequested", sorted(v)]),
        Event::DeleteNothing => json!(["deleteNothing"]),
        Event::LockChanged(t, l) => json!(["lockChanged", t, l]),
        Event::Arranged(t) => json!(["arranged", t]),
        Event::ShapeDrawn(d) => {
            let (k, v) = d.to_json();
            json!(["shapeDrawn", k, v])
        }
        Event::LabelAdded(c, r) => json!(["labelAdded", c, r]),
        Event::LabelsEdited => json!(["labelsEdited"]),
        Event::ModeChanged(m) => json!(["modeChanged", m.name()]),
        Event::Escaped => json!(["escaped"]),
        Event::ZoomChanged(k) => json!(["zoomChanged", k]),
        Event::PixelInfo(i) => json!(["pixelInfo", i.as_ref().map(|i| json!([i.x, i.y, i.value]))]),
        Event::StatusText(t) => json!(["statusText", t]),
        Event::ExtraClicked(u) => json!(["extraClicked", nth(u)]),
        Event::ExtraChanged(u, r, a) => json!(["extraChanged", nth(u), r, a]),
        e => json!([format!("{e:?}")]),
    }
}
fn sorted(v: &[String]) -> Vec<String> {
    let mut v = v.to_vec();
    v.sort();
    v
}
/// Qt keeps the selection in no order: ids in a list, and the same signal for
/// several areas in a row, are compared sorted.
fn tidy(log: Vec<Value>) -> Vec<Value> {
    let mut out: Vec<Value> = log.into_iter().map(|mut e| {
        if let Some(Value::Array(a)) = e.get_mut(1).filter(|a| a.is_array()) {
            if a.iter().all(Value::is_string) {
                a.sort_by_key(|v| v.to_string());
            }
        }
        e
    }).collect();
    for name in ["geometryCommitted", "angleChanged", "liveGeometry", "lockChanged"] {
        let mut i = 0;
        while i < out.len() {
            let n = out[i..].iter().take_while(|e| e[0] == name).count();
            out[i..i + n].sort_by_key(|e| e[1].to_string());
            i += n.max(1);
        }
    }
    // arrange sends two signals for each area in turn
    if out.last().is_some_and(|e| e[0] == "arranged") {
        out.sort_by_key(|e| match s(&e[0]) {
            n @ ("geometryCommitted" | "liveGeometry" | "angleChanged") => format!("1{}{n}", e[1]),
            "arranged" => "2".into(),
            _ => "0".into(),
        });
    }
    out
}
struct Run {
    c: Canvas,
    boxes: Vec<u64>,
    menu: Option<Value>,
}
impl Run {
    fn go(&mut self, op: &Value) {
        let c = &mut self.c;
        let at = |i: usize| p(f(&op[i]), f(&op[i + 1]));
        self.menu = None;
        match s(&op[0]) {
            "resize" => c.resize(f(&op[1]), f(&op[2])),
            "margins" => c.set_chrome_margins(op[1].as_i64().unwrap(), op[2].as_i64().unwrap(), op[3].as_i64().unwrap(), op[4].as_i64().unwrap()),
            "image" => c.set_image(Some(&picture(us(&op[1]), us(&op[2]), op[3] == true, us(&op[4]))), op[5] == true),
            "sync" => {
                let res = op[2].as_array().map(|r| json!({ "tools": r }));
                c.sync_regions(op[1].as_array().unwrap(), res.as_ref());
            }
            "draw_keys" => c.draw_keys = op[1] == true,
            "labels" => c.sync_labels(&op[1].as_array().unwrap().iter().map(|b| (b[0].as_i64().unwrap(), roi(&b[1]))).collect::<Vec<_>>()),
            "layer" => c.set_layer(Layer::Labels),
            "box" => {
                let mut b = ExtraBox::new(roi(&op[1]), Pen::solid([0; 3], 1.0));
                b.angle = f(&op[2]).rem_euclid(360.0);
                self.boxes.push(c.add_box(b));
            }
            "results" => {
                c.tags_only_failures = op[2] == true;
                c.draw_results(op[1].as_array().unwrap());
            }
            "select" => c.select_ids(&op[1].as_array().unwrap().iter().map(|v| s(v).into()).collect::<Vec<_>>()),
            "policy" => c.label_policy = match s(&op[1]) { "all" => LabelPolicy::All, "none" => LabelPolicy::None, _ => LabelPolicy::Smart },
            "leave" => c.left(),
            "frame" => c.show_rect(rect(&op[1])),
            "ensure" => c.ensure_visible(rect(&op[1]), op[2].as_i64().unwrap()),
            "free" => c.set_regions_free(op[1] == true),
            "locked" => c.set_locked(&op[1].as_array().unwrap().iter().map(|v| s(v).into()).collect::<Vec<_>>(), op[2] == true),
            "mode" => c.set_mode(Mode::from_name(s(&op[1])).unwrap()),
            "wheel" => c.wheel(f(&op[1]), at(3), mods(&op[2])),
            "key" => drop(c.key_press(key(s(&op[1])), mods(&op[2]))),
            "keyup" => drop(c.key_release(key(s(&op[1])), mods(&op[2]))),
            // the recording lets go of every key before a menu (HELD in Menu's step)
            "menu" => if let Some(m) = { c.key_release(Key::Char('\0'), Mods::default()); c.context_menu(at(1)) } {
                let line = |m: &MenuItem, sub: Value| if m.is_separator() { json!(["-"]) } else {
                    json!([if m.shortcut.is_empty() { m.text.clone() } else { format!("{}\t{}", m.text, m.shortcut) }, m.enabled, sub])
                };
                self.menu = Some(m.iter().map(|m| line(m, if m.children.is_empty() { Value::Null } else {
                    m.children.iter().map(|m| line(m, Value::Null)).collect()
                })).collect());
                if let Some(t) = op[3].as_str() {
                    let t = t.split('\t').next().unwrap();
                    let i = m.iter().chain(m.iter().flat_map(|m| &m.children)).find(|m| m.text == t).unwrap_or_else(|| panic!("no line {t}"));
                    c.run(i.command.unwrap());
                }
            },
            kind => {
                let held: Vec<Button> = s(&op[2]).chars().map(button).collect();
                let b = s(&op[1]).chars().next().map(button);
                let (at, m) = (at(4), mods(&op[3]));
                match kind {
                    "press" => c.press(at, b.unwrap(), &held, m),
                    "double" => c.double_click(at, b.unwrap(), &held, m),
                    "move" => c.moved(at, &held, m),
                    "release" => c.release(at, b.unwrap(), &held, m),
                    k => panic!("{k}"),
                }
            }
        }
    }
    fn state(&self) -> Value {
        let c = &self.c;
        let d = c.debug_state();
        let o = c.to_picture(p(0.0, 0.0));
        let item = |r: &Region| match &r.body {
            Body::Box { w, h, .. } => json!([r.tool_id, r.shape_name(), [r.pos.x, r.pos.y, w, h, r.angle], r.selected()]),
            _ => json!([r.tool_id, "polygon", pts(&r.points()), r.selected()]),
        };
        json!({
            "k": c.zoom_factor(), "o": [o.x, o.y], "regions": c.regions().iter().map(item).collect::<Vec<_>>(),
            "labels": c.labels().iter().map(item).collect::<Vec<_>>(),
            "boxes": self.boxes.iter().map(|b| c.extra_box(*b).unwrap()).map(|b| [b.rect.x, b.rect.y, b.rect.w, b.rect.h, b.angle]).collect::<Vec<_>>(),
            "cursor": format!("{:?}", c.cursor()), "mode": c.mode().name(), "fit": c.fit_mode(),
            "tags": c.result_tags().iter().map(|(t, r, _)| json!([t, r.x, r.y, r.w, r.h])).collect::<Vec<_>>(),
            "draft": d.draft, "pending": pts(&d.pending), "hud": d.hud.map(|(t, q)| json!([t, q.x, q.y])),
            "guides": d.guides.iter().map(|g| [g.x, g.y]).collect::<Vec<_>>(), "line": d.line, "band": d.band, "named": d.named,
        })
    }
}

#[test]
fn same_as_the_python_canvas() {
    let all = load();
    let only = std::env::var("VS_CASE").ok().map(|v| v.parse::<usize>().unwrap());
    let (mut steps, mut bad) = (0, 0);
    let mut kinds: BTreeMap<String, usize> = BTreeMap::new();
    // what differed first, and in which cases
    let mut found: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (n, case) in all["cases"].as_array().unwrap().iter().enumerate().filter(|(n, _)| only.is_none_or(|o| o == *n)) {
        let mut r = Run { c: Canvas::new(), boxes: vec![], menu: None };
        for (i, step) in case.as_array().unwrap().iter().enumerate() {
            steps += 1;
            *kinds.entry(s(&step["op"][0]).into()).or_default() += 1;
            r.go(&step["op"]);
            if only.is_some() {
                println!("   {i} {} {}", step["op"], r.state()["regions"]);
            }
            let log = tidy(r.c.take_events().iter().map(|e| event(e, &r.boxes)).collect());
            let want = tidy(step["log"].as_array().unwrap().clone());
            let mut wrong = vec![];
            if !same(&json!(log), &json!(want), NEAR) {
                wrong.push(format!("events\n     rust {}\n   python {}", json!(log), json!(want)));
            }
            if step.get("extra").is_some_and(|m| r.menu.as_ref() != Some(m)) {
                wrong.push(format!("menu\n     rust {:?}\n   python {}", r.menu, step["extra"]));
            }
            let now = r.state();
            for (k, v) in step["state"].as_object().unwrap() {
                let tol = if k == "tags" { WORDS * tag_px(v) } else if k == "k" { 1e-12 } else { NEAR };
                if !same(&now[k], v, tol) {
                    wrong.push(format!("{k}\n     rust {}\n   python {v}", now[k]));
                }
            }
            if !wrong.is_empty() {
                bad += 1;
                let what: Vec<&str> = wrong.iter().map(|w| w.split('\n').next().unwrap()).collect();
                found.entry(format!("{} {what:?}", step["op"][0])).or_default().push(n);
                if bad <= 6 || only.is_some() {
                    println!("case {n} step {i} {}\n  {}", step["op"].to_string().chars().take(200).collect::<String>(), wrong.join("\n  "));
                }
                break;
            }
        }
    }
    println!("{steps} steps: {kinds:?}");
    println!("== canvas: {} cases, {steps} steps, {bad} differ", all["cases"].as_array().unwrap().len());
    found.iter().for_each(|(k, v)| println!("  {} x {k} {:?}", v.len(), &v[..v.len().min(8)]));
    assert_eq!(bad, 0, "cases that differ from Python");
}
/// The letter height of the largest tag, for the tolerance of widths.
fn tag_px(v: &Value) -> f64 {
    v.as_array().unwrap().iter().map(|t| f(&t[4])).fold(1.0, f64::max)
}

#[test]
fn tags_are_as_large_as_in_python() {
    for t in load()["tags"].as_array().unwrap() {
        let lines: Vec<String> = t[3].as_array().unwrap().iter().map(|l| s(l).into()).collect();
        let g = result_tag(&Rect::new(10.0, 20.0, 50.0, f(&t[0])), &lines, f(&t[1]), (f(&t[2][0]), f(&t[2][1])));
        let got = json!([g.rect.x, g.rect.y, g.rect.w, g.rect.h]);
        assert!(same(&got, &t[4], WORDS * g.px.max(1.0)), "{t}\n{got}");
        assert!((g.px - f(&t[5])).abs() < 1e-9 && (g.line - f(&t[6])).abs() < 1e-9 && (g.pad - f(&t[7])).abs() < 1e-9, "{t}\n{g:?}");
    }
}
#[test]
fn words_on_a_colour() {
    for t in load()["inks"].as_array().unwrap() {
        assert_eq!(ink_on(rgb(s(&t[0]))), rgb(s(&t[1])), "{t}");
    }
}
