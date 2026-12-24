//! Python's own settings dialog, step by step: after every step every control
//! of every page, what is kept and what the main window was told are the same.
//! Recording: tools/record_win_settings.py.
use super::*;
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use vs_core::py::{equal, Dict};
use vs_station::settings as keys;
use vs_win_settings::form::{qt_round, Cell, Form, Kind, Look, Shape};
use vs_win_settings::pages::{Do, Edit, LightNow};
use vs_win_settings::state::{Pages, PAGES};

/// Dates, times, no-break spaces; the reader's own words about broken XML.
fn no_time(t: &str) -> String {
    let t = t.replace('\u{a0}', " ");
    let c: Vec<char> = t.chars().collect();
    let like = |at: usize, p: &str| p.chars().enumerate().all(|(i, p)| c.get(at + i).is_some_and(|c| if p == '0' { c.is_ascii_digit() } else { *c == p }));
    let (mut out, mut i) = (String::new(), 0);
    while i < c.len() {
        if like(i, "0000-00-00") {
            out += "<date>";
            i += 10;
        } else if like(i, "00:00:00") {
            out += "<time>";
            i += 8;
        } else {
            out.push(c[i]);
            i += 1;
        }
    }
    out
}
fn said(t: &str) -> String {
    const XML: &str = "not well-formed XML: ";
    let t = t.replace(&vs_light::firewall::program().display().to_string(), "C:/vs.exe");
    match t.find(XML) {
        Some(i) => format!("{}...", &t[..i + XML.len()]),
        None => t,
    }
}
fn cell(c: &Cell, f: &Form) -> Value {
    let names = || c.choices.iter().map(|c| c.0.clone()).collect::<Vec<_>>();
    let mut v = json!({"en": c.enabled, "tip": c.tip, "cap": c.caption});
    let more = match c.kind {
        Kind::Colour => {
            let p = f.colours.as_ref().unwrap();
            let p = if c.id == "ngColour" { &p.1 } else { &p.0 };
            let (taken, by) = p.blocked();
            json!({"k": "colour", "text": p.colour(), "items": p.recent(), "blocked": taken, "by": by})
        }
        Kind::Number => json!({"k": "number", "v": c.value, "lo": c.least, "hi": c.most, "dec": c.decimals, "step": c.step, "unit": c.unit,
                               "special": c.special, "w": c.width}),
        Kind::Choice => json!({"k": "choice", "items": names(), "i": c.index, "text": c.current(), "edit": c.editable, "w": c.width}),
        Kind::Text => json!({"k": "text", "text": c.text, "holder": c.placeholder, "w": c.width, "mono": c.look == Look::Mono}),
        Kind::Area => json!({"k": "area", "text": c.text}),
        Kind::Radio => json!({"k": "radio", "text": c.text, "on": c.on}),
        Kind::Switch => json!({"k": "switch", "on": c.on}),
        Kind::Button => json!({"k": "button", "text": c.text, "on": c.on, "w": c.width}),
        Kind::Words => {
            let look = match c.look { Look::Mono => "mono", Look::Help => "help", Look::Status => "status", Look::Plain => "plain" };
            json!({"k": "words", "text": no_time(&c.text), "tone": c.tone, "look": look})
        }
    };
    v.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
    v
}
type Flat = BTreeMap<String, Value>;
fn flat(v: &Value, at: String, out: &mut Flat) {
    match v {
        Value::Object(o) => o.iter().for_each(|(k, v)| flat(v, format!("{at}/{k}"), out)),
        Value::Array(a) if a.iter().any(Value::is_object) => {
            out.insert(format!("{at}/n"), json!(a.len()));
            a.iter().enumerate().for_each(|(i, v)| flat(v, format!("{at}/{i}"), out));
        }
        Value::Null => {}
        Value::String(t) => drop(out.insert(at, said(t).into())),
        v => drop(out.insert(at, v.clone())),
    }
}
fn look(p: &Pages) -> Flat {
    let mut out = Flat::new();
    for i in 0..PAGES.len() {
        let f = p.form(i);
        let groups: Vec<_> = f.groups.iter().map(|g| {
            let rows: Vec<_> = g.rows.iter().map(|r| json!({"label": r.label, "help": r.help, "wide": r.shape != Shape::Row, "shown": r.shown,
                                                            "cells": r.cells.iter().map(|c| cell(c, f)).collect::<Vec<_>>()})).collect();
            json!({"title": g.title, "footer": g.footer, "rows": rows})
        }).collect();
        flat(&json!({"title": f.title, "sub": f.subtitle, "restore": f.can_restore, "groups": groups}), format!("/{i}"), &mut out);
    }
    out.insert("/page".into(), json!(PAGES[p.current].0));
    out
}
/// Python writes what changed; null: gone.
fn follow(py: &mut Flat, see: &Value) {
    for (k, v) in see.as_object().unwrap() {
        if v.is_null() { py.remove(k); } else { py.insert(k.clone(), v.clone()); }
    }
}
fn light(v: &Value) -> LightNow {
    let v = &v["light"];
    LightNow { enabled: v["enabled"] == true, error: v["error"].as_str().unwrap().into(), connected: v["connected"] == true, port: v["port"].as_str().unwrap().into(),
               lit: v["lit"].as_bool(), is_on: v["is_on"].as_bool(), sent: v["sent"].as_i64(), level: v["level"].as_i64().unwrap() }
}
fn kept(c: &Controller) -> Dict {
    let mut out = Map::new();
    let mut names: Vec<String> = (0..8).flat_map(|i| ["settings", "exposure_ms", "gain", "auto_exposure"].map(|k| format!("camera{i}/{k}"))).collect();
    names.extend(["results/saving", "barcode/settings", "xml/settings", "light/settings", keys::THEME, keys::GLASS, keys::ADVANCED, keys::ADVANCED_TRAINING,
                  keys::TRAINING_SIZE, keys::VIVID].map(String::from));
    for k in names {
        if let Some(v) = c.settings().get(&k) {
            out.insert(k, v.as_str().and_then(|t| serde_json::from_str::<Value>(t).ok()).filter(Value::is_object).unwrap_or(v));
        }
    }
    out
}

struct Bench<'a> {
    c: Controller,
    p: Pages,
    told: Vec<Value>,
    need: bool,
    d: &'a Value,
}
impl Bench<'_> {
    /// As the window does it.
    fn act(&mut self, todo: Vec<Do>) {
        let (c, set) = (self.c.clone(), self.c.settings().clone());
        for d in todo {
            match d {
                Do::Theme(t) => {
                    self.told.push(json!(["theme", t]));
                    set.set(keys::THEME, t);
                }
                Do::Glass(on) => {
                    self.told.push(json!(["glass", on]));
                    set.set(keys::GLASS, on);
                }
                Do::Advanced(on) => {
                    self.told.push(json!(["advanced", on]));
                    set.set(keys::ADVANCED, on);
                }
                Do::Parallel(on) => {
                    self.told.push(json!(["parallel", on]));
                    c.set_parallel(on);
                }
                Do::Training(on) => {
                    self.told.push(json!(["training", on]));
                    c.set_advanced_training(on);
                }
                Do::TrainingSize(s) => {
                    self.told.push(json!(["size", s]));
                    set.set(keys::TRAINING_SIZE, s);
                }
                Do::Vivid(on) => set.set(keys::VIVID, on),
                Do::CheckInstallation => self.told.push(json!(["check"])),
                Do::OperatorMode => self.told.push(json!(["operator"])),
                Do::Password => self.told.push(json!(["password", null])),
                Do::LoadCamera(i) => {
                    self.p.load_camera(&c, i);
                    self.p.camera.offer_firewall(self.need);
                }
                Do::SendLevel => {}
                d => panic!("not recorded: {d:?}"),
            }
        }
    }
    fn step(&mut self) {
        let (d, c) = (self.d, self.c.clone());
        let text = |k: &str| d[k].as_str().unwrap_or("").to_string();
        let page = PAGES.iter().position(|p| d["page"] == p.0).unwrap_or(0);
        match text("op").as_str() {
            "edit" => {
                let (k, v) = d["e"].as_object().unwrap().iter().next().unwrap();
                let e = match k.as_str() {
                    "on" => Edit::On(v == true),
                    "number" => Edit::Number(v.as_f64().unwrap()),
                    "pick" => Edit::Pick(v.as_i64().unwrap() as i32),
                    "text" => Edit::Text(v.as_str().unwrap().into()),
                    "colour" => Edit::Colour(v.as_str().unwrap().into()),
                    _ => Edit::Click,
                };
                let todo = self.p.edit(&c, page, &text("id"), &e);
                self.act(todo);
            }
            "restore" => {
                assert_eq!((text("title").as_str(), text("text")), ("Restore defaults", self.p.restore_question(page)));
                if d["yes"] == true {
                    let todo = self.p.restore(&c, page, &light(d));
                    self.act(todo);
                }
            }
            "reload" => {
                self.p.reload(&c, &light(d));
                self.p.camera.offer_firewall(self.need);
                self.p.go(&text("page"));
            }
            "apply" => {
                let mut a = self.p.wanted().apply(&c);
                a.light = a.light.map(|_| light(d));
                assert_eq!(self.p.applied(a), d["ok"] == true, "apply");
            }
            k @ ("connect" | "connected" | "not_opened") => {
                self.p.camera.connecting();
                let w = self.p.wanted();
                c.apply_camera(w.camera().0, w.camera().1);
                match k {
                    "connected" => self.p.camera.connected(&text("backend"), d["d"].as_object()),
                    "not_opened" => self.p.camera.not_opened(&text("error")),
                    _ => {}
                }
            }
            "found" => {
                let got: Vec<Dict> = d["got"].as_array().map_or(vec![], |a| a.iter().map(|d| d.as_object().unwrap().clone()).collect());
                let rows = self.p.camera.found(d["got"].as_str().map_or(Ok(&got), |e| Err(e.into())));
                assert_eq!(json!(rows.iter().map(|r| &r.0).collect::<Vec<_>>()), d["menu"]);
                if let Some(i) = d["i"].as_u64() {
                    self.p.edit(&c, 1, "address", &Edit::Text(rows[i as usize].1.clone()));
                }
            }
            "stored" => self.p.camera.stored_ip(match &d["ip"] {
                Value::String(e) => Err(e.clone()),
                Value::Null => Ok(None),
                v => Ok(Some(v.clone())),
            }),
            "allowed" => {
                self.p.camera.changed("fwBtn");
                self.p.camera.firewall_answer(d["ok"] == true);
            }
            "balance" => {
                self.p.camera.form.set_text("address", text("address"));
                let save = d["save"] == true;
                let mut kept = c.settings().camera(self.p.camera.slot()).unwrap_or_default();
                if self.p.camera.may_balance(&kept, d["busy"] == true, d["open"] == true, save) {
                    self.p.camera.balanced(d["red"].as_f64().unwrap(), d["blue"].as_f64().unwrap(), save.then_some(&mut kept));
                    if save {
                        c.apply_camera(self.p.camera.slot(), &kept);
                    }
                }
            }
            "light_found" => self.p.light.found(&text("port")),
            "tested" => self.p.light.tested(d["on"] == true, &text("port"), Some(text("error")).filter(|e| !e.is_empty())),
            "scanner" => self.p.barcode.show_auto_state(&text("text")),
            op => panic!("{op}"),
        }
    }
}

#[test]
fn as_python() {
    compare("cases.jsonl");
}
#[test]
fn as_python_second_seed() {
    compare("second/cases.jsonl");
}
fn compare(file: &str) {
    let cases = std::fs::read_to_string(check(file)).expect("record first: tools/record_win_settings.py");
    let root = folder(&file.replace('/', "-"));
    // Apply makes the folders typed in, "FIC" and "C:/pictures" too: not in the source folder
    let here = std::env::temp_dir().join("vs-win-settings-typed");
    std::fs::create_dir_all(&here).unwrap();
    std::env::set_current_dir(&here).unwrap();
    let (mut b, mut py): (Option<Bench>, Flat) = (None, Flat::new());
    let mut told_once = std::collections::HashSet::new();
    let (mut compared, mut differ, mut steps, mut session) = (0usize, 0usize, 0, 0u64);
    let lines: Vec<Value> = cases.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    for (n, d) in lines.iter().enumerate() {
        session = d["session"].as_u64().unwrap_or(session);
        let mut wrong = |what: &str, k: &str, want: Option<&Value>, got: Option<&Value>| {
            differ += 1;
            // of a map only what differs
            let part = |a: Option<&Value>, b: Option<&Value>| match (a, b) {
                (Some(Value::Object(a)), Some(Value::Object(b))) => Some(Value::Object(a.iter().filter(|(k, v)| b.get(*k) != Some(v)).map(|(k, v)| (k.clone(), v.clone())).collect())),
                (a, _) => a.cloned(),
            };
            let (w, g) = (part(want, got), part(got, want));
            let (want, got) = (w.as_ref(), g.as_ref());
            // the same thing goes on being different: told once
            if told_once.insert(format!("{what} {k} {want:?} {got:?}")) && told_once.len() <= 40 {
                eprintln!("line {}, session {session}, {} {} {} {}: {what} {k}\n   Python {}\n   Rust   {}", n + 1, d["op"], d["page"], d["id"], d["e"],
                          want.unwrap_or(&Value::Null), got.unwrap_or(&Value::Null));
            }
        };
        if let Some(r) = d["rounds"].as_array() {
            for r in r {
                let (v, dec, want) = (r[0].as_f64().unwrap(), r[1].as_i64().unwrap() as i32, r[2].as_f64().unwrap());
                compared += 1;
                if qt_round(v, dec) != want {
                    wrong("rounding", &r.to_string(), Some(&r[2]), Some(&json!(qt_round(v, dec))));
                }
            }
            continue;
        }
        if d.get("session").is_some() {
            let set = Settings::in_memory();
            for (k, v) in d["kept"].as_object().unwrap() {
                set.set(k, v.clone());
            }
            set.set(keys::ADVANCED, d["state"]["advanced"].clone());
            set.set(keys::PARALLEL, d["state"]["parallel"].clone());
            let c = station(&root, set, Some(&d["spec"]).filter(|s| !s.is_null()), Arc::new(|_| Err("no port".into())), None);
            let ports: Vec<(String, String)> = serde_json::from_value(d["ports"].clone()).unwrap();
            let mut p = Pages::new(&c, &ports, &light(d));
            let why = d["train"][1].as_str().unwrap().to_string();
            p.general.set_pc(&Some(if d["train"][0] == true { Ok(why) } else { Err(why) }), "This PC");
            let need = d["firewall"] == true;
            p.camera.offer_firewall(need);
            p.go(d["see"]["/page"].as_str().unwrap());
            py.clear();
            b = Some(Bench { c, p, told: vec![], need, d });
        } else {
            let b = b.as_mut().unwrap();
            b.d = d;
            b.step();
            steps += 1;
        }
        let b = b.as_mut().unwrap();
        follow(&mut py, &d["see"]);
        let rs = look(&b.p);
        for k in py.keys().chain(rs.keys().filter(|k| !py.contains_key(*k))) {
            compared += 1;
            let (w, g) = (py.get(k), rs.get(k));
            if !w.zip(g).is_some_and(|(w, g)| equal(w, g)) {
                wrong("shows", k, w, g);
            }
        }
        let Some(want) = d["kept"].as_object().filter(|_| d.get("session").is_none()) else { continue };
        let told = Value::Array(std::mem::take(&mut b.told));
        compared += 1;
        if told != d["told"] {
            wrong("told", "", Some(&d["told"]), Some(&told));
        }
        let got = kept(&b.c);
        for k in want.keys().chain(got.keys().filter(|k| !want.contains_key(*k) && *k != keys::ADVANCED)) {
            compared += 1;
            let (w, g) = (want.get(k), got.get(k));
            if !w.zip(g).is_some_and(|(w, g)| equal(w, g)) {
                wrong("kept", k, w, g);
            }
        }
        if let Some(spec) = d["spec"].as_object() {
            let file: Value = serde_json::from_str(&std::fs::read_to_string(root.join("app/job.json")).unwrap()).unwrap();
            for k in ["output", "comms"] {
                compared += 1;
                let (w, g) = (spec.get(k), file.get(k));
                if !equal(w.unwrap_or(&Value::Null), g.unwrap_or(&Value::Null)) {
                    wrong("application", k, w, g);
                }
            }
        }
    }
    let _ = std::fs::remove_dir_all(&root);
    println!("{file}: {steps} steps, {compared} compared, {differ} differ");
    assert!(steps > 4000 && differ == 0, "{differ} of {compared} differ");
}
