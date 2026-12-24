//! The example window, filled as `tools/look_canvas.py` fills Python's.
use serde_json::{json, Value};
use vs_canvas::{Event, Hub, Options, Record};
use vs_cv::Mat;

// library paths start at the workspace, where cargo runs the compiler
slint::slint! {
    #[edition = "1.19"]
    #[library_path(vs) = "crates/vs-ui/slint"]
    #[library_path(canvas) = "crates/vs-canvas/slint"]
    import { Example, Theme, Displays } from "examples/window/window.slint";
    export { Example, Theme, Displays }
}

/// A board with parts on it, all made up.
pub fn board(w: usize, h: usize) -> Mat {
    let mut v = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            let part = (x / 160 + y / 160) % 3 != 0 && x % 160 > 30 && y % 160 > 50;
            let n = ((x * 7 + y * 13) % 17) as u8;
            v.extend(if part { [150 + n, 160 + n, 165 + n] } else { [40 + n, 90 + n, 30 + n] });
        }
    }
    Mat::from_slice::<u8>(h, w, 3, &v)
}
pub fn job() -> (Vec<Value>, Vec<Value>) {
    let tool = |id: &str, q: Value| json!({ "id": id, "params": q });
    let tools = vec![
        tool("Connector", json!({ "roi": [180, 200, 300, 220] })),
        tool("Screw", json!({ "roi": [620, 180, 200, 200], "shape": "ellipse" })),
        tool("Label", json!({ "roi": [900, 480, 360, 160], "angle": 20 })),
        tool("Cable", json!({ "roi": [200, 620, 340, 260], "shape": "polygon", "points": [[200, 700], [380, 620], [540, 760], [420, 880], [230, 850]] })),
        tool("Pad", json!({ "roi": [700, 700, 120, 90], "locked": true })),
        tool("Off", json!({ "roi": [1100, 120, 160, 120], "enabled": false })),
    ];
    let bx = |x: i32, y: i32, w: i32, h: i32, st: &str| json!({ "kind": "poly", "points": [[x, y], [x + w, y], [x + w, y + h], [x, y + h]], "status": st, "role": "region" });
    let results = vec![
        json!({ "tool_id": "Connector", "status": "pass", "graphics": [bx(180, 200, 300, 220, "pass")], "caption": ["OK"] }),
        json!({ "tool_id": "Screw", "status": "fail", "graphics": [{ "kind": "circle", "points": [[720, 280], [790, 280]], "status": "fail" }, { "kind": "circle", "points": [[720, 280], [820, 280]], "status": "search" }], "caption": ["NG  Ø 3.25 mm", "expected: 4.00"] }),
        json!({ "tool_id": "Label", "status": "warn", "graphics": [{ "kind": "rect", "points": [[700, 860], [900, 1040]], "status": "warn" }], "caption": ["NG  read: AB12"] }),
        json!({ "tool_id": "Cable", "status": "pass", "graphics": [{ "kind": "line", "points": [[230, 700], [500, 800]], "status": "pass" }], "caption": ["OK  12.5 mm"] }),
        json!({ "tool_id": "Other", "status": "error", "graphics": [bx(1000, 760, 200, 140, "error")], "caption": ["ERROR"] }),
    ];
    (tools, results)
}

pub fn make() -> (Example, Hub) {
    let ui = Example::new().unwrap();
    vs_ui::follow_theme!(ui);
    let hub = vs_canvas::displays!(ui, crate::ui);
    let d = hub.display(0, Options::default());
    let (tools, results) = job();
    let picture = board(1440, 1080);
    d.edit(|v| {
        v.enable_drawing(true);
        v.set_records(vec![Record::new("Reference", Some(picture.clone()), vec![]), Record::new("LastRun.InputImage", Some(picture.clone()), results.clone())],
            Some("LastRun.InputImage"));
        v.canvas.sync_regions(&tools, Some(&json!({ "tools": results })));
        v.set_spaces(&[("Fixture".into(), [[1.0, 0.0, 100.0], [0.0, 1.0, 50.0]])]);
    });
    // the job a window keeps: what is drawn or moved becomes part of it
    let me = d.clone();
    d.on_event(move |e| match e {
        Event::ShapeDrawn(s) => {
            let (shape, mut q) = s.to_json();
            q["shape"] = json!(shape);
            if let Some(p) = q["points"].as_array().cloned() {
                q["roi"] = json!([p[0][0], p[0][1], 10, 10]);
            }
            let mut tools = job().0;
            tools.push(json!({ "id": "New", "params": q }));
            me.edit(|v| {
                v.canvas.sync_regions(&tools, None);
                v.canvas.select_ids(&["New".into()]);
            });
        }
        Event::NoteAction => me.edit(|v| v.set_note("", None)),
        Event::DeleteRequested(ids) => me.edit(|v| v.set_note(&format!("Delete {}?", ids.join(", ")), Some("Never mind"))),
        _ => {}
    });
    let plain = hub.display(1, Options { records: false, toolbar: false, status: false });
    plain.edit(|v| v.canvas.placeholder = "No picture yet. Press Run to take one.".into());
    (ui, hub)
}
