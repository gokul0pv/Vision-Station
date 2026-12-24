//! Picture settings against the Python panel, step by step: what it shows, the
//! picture, what it asks, what goes into the recipe.
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use vs_camera::fake::FakeBackend;
use vs_camera::{CameraSettings, CameraThread};
use vs_cv::Mat;
use vs_station::source::Camera;
use vs_ui::{dialogs, testing as t};
use vs_win_tools::{Host, PictureSettings, SidePanel};

mod common;
use common::*;

/// A camera whose pictures come when the test hands them over.
struct Gate {
    thread: Arc<CameraThread>,
    s: Mutex<Waits>,
}
#[derive(Default)]
struct Waits {
    frames: VecDeque<Option<Mat>>,
    /// exposure and gain it was asked for last
    want: Option<(Option<f64>, Option<f64>)>,
    quit: bool,
    error: String,
    stopped: bool,
}
impl Camera for Gate {
    fn backend(&self) -> Option<String> {
        self.thread.backend().map(String::from)
    }
    fn is_alive(&self) -> bool {
        true
    }
    fn last_error(&self) -> String {
        self.s.lock().unwrap().error.clone()
    }
    fn get_frame(&self) -> Option<Mat> {
        None
    }
    fn frame_after(&self, _: usize, _: f64) -> Option<Mat> {
        None
    }
    fn frame_at_exposure(&self, ms: Option<f64>, _: usize, _: f64, gain: Option<f64>) -> Option<Mat> {
        self.s.lock().unwrap().want = Some((ms, gain));
        loop {
            {
                let s = &mut *self.s.lock().unwrap();
                if s.quit {
                    return None;
                }
                if let Some(f) = s.frames.pop_front() {
                    return f;
                }
            }
            std::thread::sleep(Duration::from_millis(2));
        }
    }
    fn settings(&self) -> CameraSettings {
        self.thread.settings()
    }
    fn update_settings(&self, _: &CameraSettings) {}
    fn thread(&self) -> Option<Arc<CameraThread>> {
        Some(self.thread.clone())
    }
    fn stop(&self) {
        self.s.lock().unwrap().stopped = true;
        self.thread.stop();
    }
}

fn recipe(spec: &Value) -> Value {
    ["light_level", "camera_exposure_ms", "camera_gain", "image_source"].iter().map(|k| (k.to_string(), spec[*k].clone())).collect::<serde_json::Map<_, _>>().into()
}
fn state(p: &PictureSettings, ed: &Editor, b: &Bench) -> Value {
    let v = p.view();
    let file = std::fs::read_to_string(b.root.join("app/sides/a/project.json")).unwrap();
    json!({"stats": v.stats, "level": v.level, "level_slider": v.level, "lit": v.lit, "why": if v.lit { "" } else { "The light is not controlled by Vision Station (Settings > Light)" },
           "ms": v.ms, "ms_slider": v.ms_slider, "gain": v.gain, "gain_min": v.gain_min, "gain_max": v.gain_max, "gain_decimals": v.gain_decimals, "gain_unit": v.gain_unit,
           "gain_own": v.gain_own, "gain_on": !v.gain_own, "clear": v.clear, "black": v.black, "white": v.white, "colour": v.colour,
           "words": [v.black.to_string(), v.white.to_string(), format!("{} %", v.colour)], "colour_on": vec![v.clear; 4], "changed": p.changed(),
           "live": ed.live.borrow().as_ref().map(sum_of), "recipe": recipe(&Value::Object((*b.job().spec).clone())), "file": recipe(&serde_json::from_str(&file).unwrap()),
           "open": p.is_open(), "gone": ed.closed.get(), "held": usize::from(b.c.light().enabled() && b.c.light().lit() == Some(true) && p.is_open())})
}

fn session(s: &Value, dir: &std::path::Path, out: &mut Vec<String>) -> usize {
    let pic = |n: &Value| read(&dir.join(st(n)));
    let reference = (!s["reference"].is_null()).then(|| pic(&s["reference"]));
    let gate: Arc<Mutex<Option<Arc<Gate>>>> = Arc::default();
    let (g, family) = (gate.clone(), st(&s["camera"]).to_string());
    let b = Bench::new(s["spec"].clone(), reference.as_ref(), |setup| {
        setup.start_camera = Arc::new(move |_, _| {
            let thread = Arc::new(CameraThread::new(FakeBackend::with(&[&camera(&family)]), 0, None));
            thread.start();
            let new = Arc::new(Gate { thread, s: Mutex::default() });
            *g.lock().unwrap() = Some(new.clone());
            new
        });
        if let Some(base) = s["base"].as_array() {
            setup.settings.save_camera(0, &CameraSettings { exposure_ms: num(&base[0]), gain_db: num(&base[1]), ..Default::default() });
        }
    });
    if s["light"][0] == true {
        light_on(&b, &s["light"][1]);
    }
    let ed = Editor::new(&b.c);
    let host: Rc<dyn Host> = ed.clone();
    vs_win_tools::may_set_picture(&host, |yes| assert!(yes));
    let cam = || gate.lock().unwrap().clone().unwrap();
    let asked = || t::until(5.0, || gate.lock().unwrap().as_ref().is_some_and(|g| g.s.lock().unwrap().want.is_some()));
    let p = PictureSettings::new(ed.clone());
    assert!(asked(), "the camera is asked for a picture");
    t::wait(50);
    let mut n = 0;
    for (i, step) in list(&s["steps"]).iter().enumerate() {
        let (v, on) = (step["v"].as_f64().unwrap_or(0.0), step["on"] == true);
        let mut bad = vec![];
        let mut let_go = None;
        ed.takes.set(step["takes"] != false);
        match st(&step["op"]) {
            "open" => {}
            "frame" => {
                let before = ed.lives.get();
                cam().s.lock().unwrap().frames.push_back(Some(pic(&step["picture"])));
                assert!(t::until(5.0, || ed.lives.get() > before));
                let want = (step["want"]["ms"].as_f64(), step["want"]["gain"].as_f64());
                cam().s.lock().unwrap().want = None;
                if !t::until(3.0, || cam().s.lock().unwrap().want == Some(want)) {
                    bad.push(format!("want: rust {:?} python {want:?}", cam().s.lock().unwrap().want));
                }
            }
            "failed" => {
                let c = cam();
                {
                    let s = &mut *c.s.lock().unwrap();
                    s.error = if step["text"] == "the camera gave no picture" { String::new() } else { st(&step["text"]).into() };
                    s.frames.push_back(None);
                }
                assert!(t::until(5.0, || c.s.lock().unwrap().frames.is_empty()));
                t::wait(200);
            }
            "level" => {
                p.set_level(v as i64);
                t::wait(200);
            }
            "ms" => p.set_ms(v),
            "slide_ms" => p.slide_ms(v as i64),
            "gain" => p.set_gain(v),
            "gain_own" => p.set_gain_own(on),
            "clear" => p.set_clear(on),
            "black" => p.set_black(v as i64),
            "white" => p.set_white(v as i64),
            "colour" => p.set_saturation(v as i64),
            "auto" => p.auto_levels(),
            "run" => {
                b.c.light().send_level(1);
                p.run_finished();
            }
            "reference" => p.use_as_reference(),
            "save" => p.save(),
            "ask_close" => {
                let said = Rc::new(std::cell::Cell::new(None));
                let to = said.clone();
                p.clone().ask_close(Box::new(move |yes| to.set(Some(yes))));
                let_go = Some(said);
            }
            "ai" => {
                if let Some(new) = step["new"].as_object().cloned() {
                    *ed.ai.borrow_mut() = Some(Box::new(move |c| {
                        let mut src = vs_station::ImageSource::from_spec(Some(&c.job(PID).unwrap().source));
                        src.colour = vs_engine::picture_colour::Colour::of(&new["colour"]);
                        let mut keys = new.clone();
                        keys.shift_remove("colour");
                        keys.insert("image_source".into(), src.to_spec());
                        c.write_keys(PID, &keys);
                    }));
                }
                let old = cam();
                p.let_ai_choose();
                old.s.lock().unwrap().quit = true;
                assert!(t::until(8.0, || !p.view().busy && !Arc::ptr_eq(&old, &cam())), "the camera is taken up again");
                assert!(old.s.lock().unwrap().stopped);
                assert!(asked());
                t::wait(50);
            }
            "close" => p.close(),
            other => panic!("{other}?"),
        }
        // what it asks, one after another
        for q in list(&step["asked"]) {
            let mine = dialogs::asked().map(|(title, text, buttons)| json!({"title": title, "text": text, "buttons": buttons, "default": q["default"], "answer": q["answer"]}));
            differ(&json!(mine), q, "asked", &mut bad);
            if mine.is_some() {
                dialogs::answer(st(&q["answer"]));
            }
        }
        if dialogs::asked().is_some() {
            bad.push(format!("asks {:?}, Python does not", dialogs::asked()));
        }
        if !p.is_open() {
            let c = cam();
            c.s.lock().unwrap().quit = true;
            assert!(t::until(8.0, || ed.closed.get() > 0), "it lets the camera go");
            assert!(c.s.lock().unwrap().stopped);
        }
        if let Some(said) = let_go {
            differ(&json!(said.get()), &step["let_go"], "let_go", &mut bad);
        }
        if let Some(level) = step["sent"].as_i64() {
            if !t::until(2.0, || b.c.light().sent_level() == Some(level)) && p.is_open() {
                bad.push(format!("light: rust {:?} python {level}", b.c.light().sent_level()));
            }
        }
        if step["op"] != "open" {
            differ(&ed.references.borrow().iter().map(sum_of).collect(), &step["references"], "references", &mut bad);
            // the station's own word at its start is not the panel's
            let said: Vec<String> = b.said.lock().unwrap().iter().filter(|t| !t.starts_with("Ready - engines started")).cloned().collect();
            differ(&json!(said), &step["said"], "said", &mut bad);
        }
        differ(&state(&p, &ed, &b), &step["state"], "state", &mut bad);
        n += count(step);
        out.extend(bad.into_iter().map(|d| format!("{} step {i} {}: {d}", s["camera"], step["op"])));
    }
    if p.is_open() {
        p.close();
        cam().s.lock().unwrap().quit = true;
        assert!(t::until(8.0, || ed.closed.get() == 1));
    }
    n
}

#[test]
fn same_as_python() {
    t::no_screen();
    let (mut n, mut bad, all) = (0, vec![], recorded("picture"));
    for (dir, all) in &all {
        for s in all {
            n += session(s, dir, &mut bad);
        }
    }
    let all: Vec<_> = all.iter().flat_map(|a| &a.1).collect();
    report("picture settings", all.len(), all.iter().map(|s| list(&s["steps"]).len()).sum(), n, &bad);
}
