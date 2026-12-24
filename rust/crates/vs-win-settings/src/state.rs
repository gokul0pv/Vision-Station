//! The settings window without its window: all pages together, and what Apply
//! and Done do, in Python's order.
use crate::form::Form;
use crate::pages::*;
use serde_json::Value;
use vs_camera::CameraSettings;
use vs_core::py::{equal, Dict};
use vs_station::{settings as keys, Controller};

/// Python's names of the pages, their titles in the list and their icons.
pub const PAGES: [(&str, &str, &str); 8] = [
    ("general", "General", "sliders"), ("camera", "Camera", "image_source"), ("light", "Light", "light"), ("results", "Results", "photo"),
    ("barcode", "Barcode", "barcode"), ("xml", "XML", "export"), ("line", "Line connection", "network"), ("security", "Security", "lock"),
];
pub const CAMERA: usize = 1;
const LIGHT: usize = 2;
const RESULTS: usize = 3;
const BARCODE: usize = 4;
const XML: usize = 5;
const LINE: usize = 6;
pub const SECURITY: usize = 7;

pub struct Pages {
    pub general: GeneralPage,
    pub camera: CameraPage,
    pub light: LightPage,
    pub results: ResultsPage,
    pub barcode: BarcodePage,
    pub xml: XmlPage,
    pub line: LinePage,
    pub security: SecurityPage,
    pub current: usize,
}

/// Everything Apply saves, taken from the pages at one moment.
#[derive(Clone)]
pub struct Wanted {
    camera: (i64, CameraSettings),
    results: Dict,
    output: Option<Dict>,
    barcode: Dict,
    xml: Dict,
    xml_problem: String,
    light: Dict,
    line: Option<Dict>,
}
/// How far it came.
#[derive(Default)]
pub struct Applied {
    results: Option<String>,
    output: Option<Dict>,
    xml: Option<String>,
    pub light: Option<LightNow>,
    line: Option<String>,
}

pub fn general_now(c: &Controller) -> GeneralNow {
    let s = c.settings();
    GeneralNow {
        theme: s.theme(), glass: s.yes(keys::GLASS, false), advanced: s.yes(keys::ADVANCED, false), parallel: c.view().parallel,
        training: s.yes(keys::ADVANCED_TRAINING, false), vivid: s.vivid(), size: s.training_size(), trains: None, pc: String::new(),
    }
}
/// The open application's settings of the line; empty without one, or when
/// they cannot be read: then with why.
pub fn comms(c: &Controller) -> (Dict, &'static str) {
    if c.view().app.is_none() {
        return (Dict::new(), "");
    }
    let v = c.comms_settings();
    let why = if v.is_empty() { UNREAD } else { "" };
    (v, why)
}
const UNREAD: &str = "The application's file (job.json) cannot be read at the moment, so nothing can be changed here and nothing is saved. Close this window and open it again.";
fn gate(c: &Controller) -> bool {
    barcode(c).get("enabled").is_some_and(|v| vs_core::py::truthy(Some(v)))
}
pub fn barcode(c: &Controller) -> Dict {
    c.settings().barcode().unwrap_or_else(|_| vs_core::barcode::defaults())
}
fn xml(c: &Controller) -> Dict {
    c.settings().xml().unwrap_or_else(|_| vs_core::xml_report::defaults())
}

impl Pages {
    /// `ports`: this PC's serial ports, (name, description).
    pub fn new(c: &Controller, ports: &[(String, String)], light: &LightNow) -> Pages {
        let names: Vec<String> = ports.iter().map(|p| p.0.clone()).collect();
        let folder = vs_core::py::str_or_empty(c.settings().results().get("folder"));
        let (line, why) = comms(c);
        let mut p = Pages {
            general: GeneralPage::new(&general_now(c)), camera: CameraPage::new(), light: LightPage::new(ports),
            results: ResultsPage::new(c.view().app.is_some().then(|| c.result_output())), barcode: BarcodePage::new(&names, &folder),
            xml: XmlPage::new(), line: LinePage::new(&line, why), security: SecurityPage::new(), current: 0,
        };
        p.show_kept(c, light);
        p
    }
    fn show_kept(&mut self, c: &Controller, light: &LightNow) {
        let s = c.settings();
        self.camera.load(s.camera(self.camera.slot()));
        self.results.show_values(&s.results());
        self.light.show_values(&s.light(), light);
        self.barcode.show_values(&barcode(c));
        self.xml.show_values(&xml(c), gate(c));
    }
    /// Shown again: the values as they are now. What was changed and not
    /// applied last time is gone, as after Cancel.
    pub fn reload(&mut self, c: &Controller, light: &LightNow) {
        self.general.reload(&general_now(c));
        self.show_kept(c, light);
        let (line, why) = comms(c);
        self.line.reload(&line, why);
    }
    pub fn go(&mut self, page: &str) {
        self.current = PAGES.iter().position(|p| p.0 == page).unwrap_or(0);
    }
    pub fn form(&self, i: usize) -> &Form {
        [&self.general.form, &self.camera.form, &self.light.form, &self.results.form, &self.barcode.form, &self.xml.form, &self.line.form,
         &self.security.form][i]
    }
    fn form_mut(&mut self, i: usize) -> &mut Form {
        match i {
            0 => &mut self.general.form,
            CAMERA => &mut self.camera.form,
            LIGHT => &mut self.light.form,
            RESULTS => &mut self.results.form,
            BARCODE => &mut self.barcode.form,
            XML => &mut self.xml.form,
            LINE => &mut self.line.form,
            _ => &mut self.security.form,
        }
    }
    /// The user did something on page `i`; what is left for the window to do.
    pub fn edit(&mut self, c: &Controller, i: usize, id: &str, e: &Edit) -> Vec<Do> {
        if !put(self.form_mut(i), id, e) {
            return vec![];
        }
        match i {
            0 => self.general.changed(id),
            CAMERA => self.camera.changed(id),
            LIGHT => self.light.changed(id),
            RESULTS => self.results.changed(id),
            BARCODE => self.barcode.changed(id),
            XML => self.xml.changed(id, gate(c)),
            LINE => vec![],
            _ => self.security.changed(id),
        }
    }
    /// The camera number changed.
    pub fn load_camera(&mut self, c: &Controller, index: i64) {
        self.camera.load(c.settings().camera(index));
    }

    /// The question before Restore defaults.
    pub fn restore_question(&self, i: usize) -> String {
        let f = self.form(i);
        let mut t = format!("Restore the {} settings to their defaults?", f.title);
        if !f.keeps.is_empty() {
            t += &format!("\n\nKept as they are: {}.", f.keeps);
        }
        t + if f.now { "\n\nThis takes effect at once." } else { "\n\nNothing is saved until Apply or Done - Cancel keeps the current settings." }
    }
    /// All but Security, which asks for its password.
    pub fn restore(&mut self, c: &Controller, i: usize, light: &LightNow) -> Vec<Do> {
        match i {
            0 => return self.general.restore_defaults(),
            CAMERA => self.camera.restore_defaults(),
            LIGHT => self.light.restore_defaults(light),
            RESULTS => self.results.restore_defaults(),
            BARCODE => self.barcode.restore_defaults(),
            XML => self.xml.restore_defaults(gate(c)),
            LINE => self.line.restore_defaults(),
            _ => {}
        }
        vec![]
    }

    pub fn wanted(&self) -> Wanted {
        Wanted {
            camera: (self.camera.slot(), self.camera.settings()), results: self.results.values(), output: self.results.new_output(),
            barcode: self.barcode.values(), xml: self.xml.values(), xml_problem: self.xml.layout_problem(),
            light: self.light.values(), line: self.line.available.then(|| self.line.values()),
        }
    }
    /// Shows what went wrong; true: everything is saved.
    pub fn applied(&mut self, a: Applied) -> bool {
        if let Some(e) = a.results {
            self.go("results");
            self.camera.say(e, "fail");
            return false;
        }
        if let Some(o) = a.output {
            self.results.output_saved(o);
        }
        if let Some((e, broken)) = a.xml.map(|e| { let b = e.starts_with(BROKEN); (e, b) }) {
            self.go("xml");
            if broken {
                self.xml.edit_mode(true);
            }
            self.xml.say(&e, "fail");
            return false;
        }
        if let Some(l) = a.light {
            self.light.show_state(&l);
        }
        if let Some(e) = a.line {
            self.go("line");
            self.line.say(&e);
            return false;
        }
        true
    }
}
const UNSAVED: &str = "Not saved: the application's file (job.json) cannot be read at the moment. Press Apply again.";
const BROKEN: &str = "The XML layout is not valid: ";

impl Wanted {
    pub fn camera(&self) -> (i64, &CameraSettings) {
        (self.camera.0, &self.camera.1)
    }
    /// Saves and applies. A new camera address, the light's port and a folder
    /// on the network take time: not on the window's thread.
    pub fn apply(&self, c: &Controller) -> Applied {
        let mut a = Applied::default();
        c.apply_camera(self.camera.0, &self.camera.1);
        a.results = c.apply_results(&self.results).err();
        if a.results.is_some() {
            return a;
        }
        if let Some(o) = &self.output {
            let on = |k: &str| o[k] == true;
            if c.set_result_output(o["folder"].as_str().unwrap_or(""), on("show"), on("only_failures")).is_ok() {
                a.output = Some(o.clone());
            }
        }
        c.apply_barcode(&self.barcode);
        a.xml = self.xml_error();
        if a.xml.is_some() {
            return a;
        }
        c.apply_xml(&self.xml);
        let light = c.light();
        c.apply_light(&LightPage::to_save(&self.light, &light.cfg()));
        a.light = Some(LightNow::of(light));
        a.line = self.line.as_ref().and_then(|v| {
            let now = c.comms_settings();
            if now.is_empty() {
                return Some(UNSAVED.into());
            }
            let same = v.iter().all(|(k, v)| now.get(k).is_some_and(|n| equal(n, v)));
            if same { None } else { c.communication(v["enabled"] == true, v["port"].as_u64().unwrap_or(3000) as u16, v["broadcast"] == true).err() }
        });
        a
    }
    /// A broken layout is never saved: it would reach the company's system.
    fn xml_error(&self) -> Option<String> {
        if !self.xml_problem.is_empty() {
            return Some(format!("{BROKEN}{}", self.xml_problem));
        }
        ["pickup_folder", "archive_folder"].iter().filter_map(|k| self.xml[*k].as_str()).filter(|f| self.xml["enabled"] == Value::Bool(true) && !f.is_empty())
            .find_map(|f| std::fs::create_dir_all(f).err().map(|e| format!("The XML folder cannot be created: {}", vs_station::source::os_error(&e, f.as_ref()))))
    }
}
