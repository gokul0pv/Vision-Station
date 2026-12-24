//! VisionDisplay's bars and PreviewCache do what Python's do.
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;
use vs_canvas::display::{record_label, BarSizes};
use vs_canvas::*;
use vs_cv::Mat;
mod common;
use common::{load, picture, same};

const NEAR: f64 = 1e-6;

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap()
}
fn us(v: &Value) -> usize {
    v.as_u64().unwrap() as usize
}
fn s(v: &Value) -> &str {
    v.as_str().unwrap()
}
fn list(v: &Value) -> &[Value] {
    v.as_array().unwrap()
}
fn two(v: &Value) -> (f64, f64) {
    (f(&v[0]), f(&v[1]))
}

/// Presses a button of the bars as the window does.
fn press(d: &mut Display, what: &str) {
    match what {
        "lock" => d.toggle_lock(),
        "rotate_ccw" => drop(d.canvas.rotate_selection(-90.0, false)),
        "rotate_cw" => drop(d.canvas.rotate_selection(90.0, false)),
        "rotate_zero" => drop(d.canvas.rotate_selection(0.0, true)),
        op => drop(d.canvas.arrange(op)),
    }
}
fn event(e: &Event) -> Option<Value> {
    Some(match e {
        Event::BeforeDraw => json!(["beforeDraw"]),
        Event::RecordChanged(n) => json!(["recordChanged", n]),
        Event::ModeSet(m) => json!(["modeSet", m.name()]),
        Event::ShapeDrawn(d) => {
            let (k, v) = d.to_json();
            json!(["shapeDrawn", k, v])
        }
        Event::GeometryCommitted(t, r) => json!(["geometryCommitted", t, r]),
        Event::AngleChanged(t, a) => json!(["angleChanged", t, a]),
        Event::LockChanged(t, l) => json!(["lockChanged", t, l]),
        Event::Arranged(t) => json!(["arranged", t]),
        Event::EditBegan(t) => json!(["editBegan", t]),
        _ => return None,
    })
}
/// Several areas are changed in no order (Qt keeps the selection in a set).
fn sorted(mut v: Vec<Value>) -> Vec<String> {
    v.sort_by_key(|e| match s(&e[0]) {
        "geometryCommitted" | "angleChanged" | "lockChanged" => format!("1{}{}", e[1], e[0]),
        "arranged" => "2".into(),
        _ => "0".into(),
    });
    v.iter().map(|e| e.to_string()).collect()
}

struct Run {
    d: Display,
    size: (f64, f64),
}
impl Run {
    fn sizes(state: &Value, note: f64, transform: [f64; 3]) -> BarSizes {
        let z = &state["sizes"];
        BarSizes { rail: two(&z[0]), record: two(&z[1]), status: two(&z[2]), zoom: two(&z[3]), note: (note, 0.0), transform }
    }
    fn go(&mut self, op: &Value, state: &Value, extra: &Value) -> (Vec<Value>, Option<Value>) {
        let d = &mut self.d;
        let mut got = None;
        let mut first = vec![];
        match s(&op[0]) {
            "size" => {
                self.size = (f(&op[1]), f(&op[2]));
                d.canvas.resize(self.size.0, self.size.1);
            }
            "drawing" => d.enable_drawing(op[1] == true),
            "records" => {
                let recs = list(&op[1]).iter().map(|r| {
                    let img = r[1].as_array().map(|p| picture(us(&p[0]), us(&p[1]), false, us(&p[2])));
                    Record::new(s(&r[0]), img, list(&r[2]).to_vec())
                }).collect();
                d.set_records(recs, op[2].as_str());
            }
            "sync" => d.canvas.sync_regions(list(&op[1]), None),
            "choose" => d.choose_record(s(&op[1])),
            "select" => d.canvas.select_ids(&list(&op[1]).iter().map(|v| s(v).into()).collect::<Vec<_>>()),
            "tool" => {
                let m = Mode::from_name(s(&op[1])).unwrap();
                if m.is_draw() {
                    first.push(json!(["beforeDraw"]));
                }
                d.choose_tool(m);
                d.light_tool(m);
            }
            "key" => drop(d.canvas.key_press(Key::Char(s(&op[1]).chars().next().unwrap()), Mods::default())),
            "toggle" => match s(&op[1]) {
                "grid" => d.canvas.show_grid = !d.canvas.show_grid,
                "graphics" => d.show_graphics(!d.graphics_shown()),
                _ => d.show_search(!d.canvas.show_search),
            },
            "note" => d.set_note(op[1].as_str().unwrap_or(""), op[2].as_str()),
            "spaces" => d.set_spaces(&list(&op[1]).iter().map(|e| (s(&e[0]).to_string(),
                std::array::from_fn(|i| std::array::from_fn(|j| f(&e[1][i][j]))))).collect::<Vec<_>>()),
            "space" => {
                d.choose_space(s(&op[1]));
                let q = d.to_space(f(&op[2][0]), f(&op[2][1]), None);
                got = Some(json!([q.x, q.y]));
            }
            "move" => d.canvas.moved(p(f(&op[1]), f(&op[2])), &[], Mods::default()),
            "numbers" => d.fields_edited(std::array::from_fn(|i| op[1][i].as_i64().unwrap()), f(&op[1][4])),
            "button" => press(d, s(&op[1])),
            "draw" => {
                let (a, b) = (p(f(&op[1]), f(&op[2])), p(f(&op[3]), f(&op[4])));
                d.canvas.press(a, Button::Left, &[Button::Left], Mods::default());
                d.canvas.moved(b, &[Button::Left], Mods::default());
                d.canvas.release(b, Button::Left, &[], Mods::default());
            }
            "bar" => {
                d.sync_transform();
                let t = d.transform().clone();
                got = Some(match op[1].as_array() {
                    Some(w) if t.shown => {
                        let at = d.place(self.size.0, self.size.1, &Self::sizes(state, 0.0, std::array::from_fn(|i| f(&w[i]))));
                        let on = at.transform_as < 3;
                        // where it would be is not compared when it is hidden
                        let place = if on { json!([at.transform.x, at.transform.y, w[at.transform_as]]) } else { extra[1].clone() };
                        let ops: Vec<bool> = (0..10).map(|i| t.movable >= if i == 6 || i == 7 { 3 } else { 2 }).collect();
                        let nums = if t.single { json!([t.roi[0], t.roi[1], t.roi[2], t.roi[3], t.angle]) } else { Value::Null };
                        json!([on, place, t.single, t.multi, t.locked, !t.locked, ops, nums])
                    }
                    _ => json!([t.shown]),
                });
            }
            "places" => {
                let at = d.place(self.size.0, self.size.1, &Self::sizes(state, f(&op[1]), [0.0; 3]));
                let xy = |q: P| json!([q.x, q.y]);
                got = Some(json!([xy(at.rail), xy(at.record), xy(at.status), xy(at.zoom), if d.note().0.is_empty() { Value::Null } else { xy(at.note) }]));
            }
            k => panic!("{k}"),
        }
        let d = &mut self.d;
        let mut log = first;
        // the window moves the picture's band as soon as the bars change
        loop {
            log.extend(d.take_events().iter().filter_map(event));
            let at = d.place(self.size.0, self.size.1, &Self::sizes(state, 0.0, [0.0; 3])).margins;
            let was = d.canvas.viewport();
            d.canvas.set_chrome_margins(at.0 as i64, at.1 as i64, 0, at.2 as i64);
            if d.canvas.viewport() == was {
                return (log, got);
            }
        }
    }
    fn state(&mut self, want: &Value) -> Value {
        let d = &mut self.d;
        let (note, action) = d.note();
        let note = if note.is_empty() { Value::Null } else { json!([note, action]) };
        let o = d.canvas.to_picture(p(0.0, 0.0));
        let names: Vec<String> = d.records().iter().map(|r| r.name.clone()).collect();
        let (pos, value, zoom) = d.readout();
        let v = d.canvas.viewport();
        let bottom = self.size.1 as i64 - v.1 - v.3;
        json!({
            "record": d.current_record(), "labels": names.iter().map(|n| record_label(n)).collect::<Vec<_>>(), "records": names,
            "tool": d.tool().name(), "drawing": d.drawing_enabled(),
            "on": [d.canvas.show_grid, d.graphics_shown(), d.canvas.show_search, d.canvas.show_grid, d.canvas.show_search],
            "note": note, "space": d.space(), "spaces": d.spaces(), "read": [pos, value, zoom], "mode": d.canvas.mode().name(),
            "k": d.canvas.zoom_factor(), "o": [o.x, o.y], "margins": [v.0, v.1, bottom], "graphics": d.canvas.drawn_results(),
            "sizes": want["sizes"], "selected": d.canvas.selected_ids().len(),
        })
    }
}

#[test]
fn same_as_the_python_display() {
    let all = load();
    let (mut steps, mut bad) = (0, 0);
    let mut kinds: BTreeMap<String, usize> = BTreeMap::new();
    let only = std::env::var("VS_CASE").ok().map(|v| v.parse::<usize>().unwrap());
    for (n, case) in list(&all["displays"]).iter().enumerate().filter(|(n, _)| only.is_none_or(|o| o == *n)) {
        let (records, toolbar) = (case[0][0] == true, case[0][1] == true);
        let mut r = Run { d: Display::new(Options { records, toolbar, status: true }), size: (0.0, 0.0) };
        for (i, step) in list(&case[1]).iter().enumerate() {
            steps += 1;
            *kinds.entry(s(&step["op"][0]).into()).or_default() += 1;
            let (log, got) = r.go(&step["op"], &step["state"], &step["extra"]);
            let mut wrong = vec![];
            let (log, want) = (sorted(log), sorted(list(&step["log"]).to_vec()));
            if log != want {
                wrong.push(format!("events\n     rust {log:?}\n   python {want:?}"));
            }
            if let Some(g) = got.filter(|g| !same(g, &step["extra"], NEAR)) {
                wrong.push(format!("answer\n     rust {g}\n   python {}", step["extra"]));
            }
            let now = r.state(&step["state"]);
            for (k, v) in step["state"].as_object().unwrap() {
                if !same(&now[k], v, NEAR) {
                    wrong.push(format!("{k}\n     rust {}\n   python {v}", now[k]));
                }
            }
            if !wrong.is_empty() {
                bad += 1;
                if bad <= 30 || only.is_some() {
                    println!("display {n} step {i} {}\n  {}", step["op"].to_string().chars().take(200).collect::<String>(), wrong.join("\n  "));
                }
                break;
            }
        }
    }
    println!("{steps} steps: {kinds:?}");
    println!("== displays: {} cases, {steps} steps, {bad} differ", list(&all["displays"]).len());
    assert_eq!(bad, 0, "displays that differ from Python");
}

/// Size, device pixels per pixel and a sum over the pixels, R G B.
fn summed(p: Option<&Preview>) -> Value {
    let Some(p) = p else { return Value::Null };
    p.pixels.as_ref().map_or(json!([0, 0, 1.0, 0, 0]), |m| sum(m, p.dpr))
}
fn sum(m: &Mat, dpr: f64) -> Value {
    let (mut a, mut b, mut n) = (0i64, 0i64, 0i64);
    for y in 0..m.rows() {
        for q in m.row::<u8>(y).chunks_exact(m.channels()) {
            for v in if m.channels() >= 3 { [q[2], q[1], q[0]] } else { [q[0]; 3] } {
                n += 1;
                a += v as i64;
                b += v as i64 * (n % 9973);
            }
        }
    }
    json!([m.cols(), m.rows(), dpr, a, b])
}
#[test]
fn same_as_the_python_previews() {
    use std::cell::RefCell;
    use std::rc::Rc;
    let all = load();
    let folder = format!("{}.files", common::path());
    let (wake, woken) = std::sync::mpsc::channel();
    let c = PreviewCache::new(2, move || drop(wake.send(())));
    let landed: Rc<RefCell<Vec<Value>>> = Rc::default();
    c.on_ready({ let l = landed.clone(); move |k, p| l.borrow_mut().push(json!([k, summed(Some(p))])) });
    c.on_decoded({ let l = landed.clone(); move |k, m| l.borrow_mut().push(json!([k, m.map(|m| sum(m, 1.0))])) });
    let mut bad = 0;
    for (n, shot) in list(&all["previews"]).iter().enumerate() {
        let (op, now, later, kept) = (&shot[0], &shot[1], &shot[2], &shot[3]);
        let img = |v: &Value| picture(us(&v[0]), us(&v[1]), v[2] == true, us(&v[3]));
        let file = |v: &Value| Path::new(&folder).join(s(v));
        landed.borrow_mut().clear();
        let key = s(&op[1]);
        let got = match s(&op[0]) {
            "request" => c.request(key, &img(&op[2]), two(&op[3]), f(&op[4])),
            "crop" => c.crop(key, &img(&op[2]), std::array::from_fn(|i| f(&op[3][i])), two(&op[4]), f(&op[5]), f(&op[6])),
            "file" => c.request_file(key, &file(&op[2]), two(&op[3]), f(&op[4])),
            "decode" => {
                c.decode(key, std::fs::read(file(&op[2])).unwrap(), op[3].as_array().map(|v| (us(&v[0]), us(&v[1]))));
                None
            }
            _ => {
                c.forget(key);
                None
            }
        };
        if got.is_none() && op[0] != "forget" {
            woken.recv_timeout(std::time::Duration::from_secs(20)).expect("a picture");
            c.deliver();
        }
        let (got, landed) = (summed(got.as_ref()), json!(*landed.borrow()));
        if !same(&got, now, 0.0) || !same(&landed, later, 0.0) || c.kept() != us(kept) {
            bad += 1;
            if bad < 8 {
                println!("preview {n} {op}\n     rust {got} {landed} {}\n   python {now} {later} {kept}", c.kept());
            }
        }
    }
    println!("== previews: {}, {bad} differ", list(&all["previews"]).len());
    assert_eq!(bad, 0, "previews that differ from Python");
}

/// Ctrl+Z while the point it takes away is being dragged.
#[test]
fn undo_under_a_dragged_point() {
    let tool = |points: Value| [json!({"id": "a", "type": "presence", "params": {"roi": [50, 50, 200, 150], "shape": "polygon", "points": points, "enabled": true}})];
    let four = tool(json!([[50, 50], [250, 50], [250, 200], [50, 200]]));
    let five = tool(json!([[50, 50], [250, 50], [250, 200], [50, 200], [40, 120]]));
    let mut c = Canvas::new();
    c.resize(800.0, 600.0);
    c.set_image(Some(&picture(400, 300, false, 1)), false);
    c.sync_regions(&five, None);
    c.select_ids(&["a".into()]);
    let (at, to, none) = (c.from_picture(p(40.0, 120.0)), c.from_picture(p(60.0, 90.0)), Mods::default());
    c.press(at, Button::Left, &[Button::Left], none);
    c.moved(p(at.x + 8.0, at.y), &[Button::Left], none);
    assert!((c.region("a").unwrap().points()[4].x - 40.0).abs() > 1.0, "the point is held");
    c.sync_regions(&four, None);
    c.take_events();
    c.moved(to, &[Button::Left], none);
    c.release(to, Button::Left, &[], none);
    let left: Vec<_> = c.region("a").unwrap().points().iter().map(|v| (v.x, v.y)).collect();
    assert_eq!(left, [(50.0, 50.0), (250.0, 50.0), (250.0, 200.0), (50.0, 200.0)]);
}
