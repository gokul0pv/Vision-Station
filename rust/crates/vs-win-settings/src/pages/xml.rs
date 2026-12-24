use super::*;
use vs_core::py::strip;
use vs_core::xml_report::{self as x, Board, JobLine};

/// One XML file for each scanned board: its serial number (the barcode) and
/// PASS or FAIL, once every job has its picture.
pub struct XmlPage {
    pub form: Form,
    /// empty: the built-in layout
    template: String,
}
impl XmlPage {
    pub fn new() -> XmlPage {
        let folder = |id, empty| field(id, 300.0).holder(empty);
        let show = |id| button(id, "Show").tip("Open the folder in Explorer");
        let g = vec![
            Group::new("XML result files", "Needs Settings > Barcode on: the scanned barcode is the serial number. One file per board, written once every job of \
                the application has its picture inspected. PASS only when every job passed; any rejected job makes the board FAIL. A cancelled board writes no file.")
                .row("Write an XML file for each board", "", [switch("enabled", false)])
                .wide([words("example", "", Look::Mono)])
                .row("Layout", "", [button("editBtn", "Edit layout...").tip("Change the XML the company's system receives"),
                                    button("resetBtn", "Reset to default").tip("Back to the built-in layout"), words("layoutNote", "", Look::Status)])
                .wide([area("editor")])
                .wide([words("", "A pass is written", Look::Plain), field("passWord", 110.0), words("", "  a fail", Look::Plain), field("failWord", 110.0)])
                .wide([words("help", "Placeholders: {SerialNo}  {Result}  {DateTime}  {Date}  {Time}  {Application}  {JobCount}.  Repeated once per job: \
                    {each job} ... {JobName} {JobResult} ... {end}.  Values are escaped for XML when they are put in; a layout that is not well-formed XML \
                    cannot be saved.", Look::Status)]),
            Group::new("Company pickup folder", "The company's system reads the XML files from here and deletes each one when it has fetched it. Every file is \
                written complete under a temporary name and then renamed, so a half-written file is never picked up.")
                .row("Folder", "", [folder("pickup", "Not written"), button("pickupBrowse", "Browse..."), show("pickupOpen")]),
            Group::new("Archive folder on this PC", "A copy of every XML file, kept at least three months; older files are deleted automatically - when the \
                application starts, after every board, and every six hours while it runs. Only .xml files in this folder are ever deleted.")
                .row("Folder", "", [folder("archive", "Not kept"), button("archiveBrowse", "Browse..."), show("archiveOpen")])
                .row("Keep files for", "Three months at the least", [number("keep", 3.0, 120.0, 0, 1.0, " months")])
                .wide([words("status", "", Look::Status)]),
        ];
        let mut p = XmlPage {
            form: Form { keeps: "the two folders",
                         ..Form::new("XML", "An XML file for each board: its serial number and PASS or FAIL, written when every job has been inspected.", g) },
            template: String::new(),
        };
        p.edit_mode(false);
        p
    }
    /// `gate`: codes are checked (Settings > Barcode), as saved.
    pub fn show_values(&mut self, d: &Dict, gate: bool) {
        let d = vs_core::py::merged(&x::defaults(), Some(d));
        let f = &mut self.form;
        let or = |k: &str, or: &str| Some(string(&d, k)).filter(|s| !s.is_empty()).unwrap_or(or.into());
        f.set_on("enabled", yes(&d, "enabled", false));
        f.set_text("pickup", string(&d, "pickup_folder"));
        f.set_text("archive", string(&d, "archive_folder"));
        f.set_num("keep", (whole(&d, "keep_days", 90) as f64 / 30.0).round_ties_even().max(3.0));
        f.set_text("passWord", or("pass_word", "PASS"));
        f.set_text("failWord", or("fail_word", "FAIL"));
        self.template = string(&d, "template");
        f.set_text("editor", if self.template.is_empty() { x::DEFAULT_TEMPLATE } else { &self.template });
        self.update(gate);
    }
    fn word(&self, id: &str, or: &str) -> String {
        Some(self.form.trimmed(id)).filter(|w| !w.is_empty()).unwrap_or(or.into())
    }
    pub fn values(&self) -> Dict {
        let f = &self.form;
        dict(json!({"enabled": f.on("enabled"), "pickup_folder": f.trimmed("pickup"), "archive_folder": f.trimmed("archive"),
                    "keep_days": f.num("keep") as i64 * 30, "template": self.template, "pass_word": self.word("passWord", "PASS"),
                    "fail_word": self.word("failWord", "FAIL")}))
    }
    /// What is wrong with the edited layout, or "" (checked on Apply).
    pub fn layout_problem(&self) -> String {
        x::check(&self.template, &self.word("passWord", "PASS"), &self.word("failWord", "FAIL"))
    }
    pub fn edit_mode(&mut self, on: bool) {
        let f = &mut self.form;
        f.set_on("editBtn", on);
        for id in ["editor", "passWord", "help"] {
            f.show_row(id, on);
        }
        f.set_text("editBtn", if on { "Close editor" } else { "Edit layout..." });
    }
    pub fn changed(&mut self, id: &str, gate: bool) -> Vec<Do> {
        match id {
            "editBtn" => self.edit_mode(!self.form.on("editBtn")),
            "editor" | "passWord" | "failWord" => {
                let text = self.form.text("editor");
                // the built-in layout typed back in unchanged is no edit at all
                self.template = if strip(text) == strip(x::DEFAULT_TEMPLATE) { String::new() } else { text.into() };
                self.update(gate);
            }
            "resetBtn" => {
                self.template.clear();
                self.form.set_text("passWord", "PASS");
                self.form.set_text("failWord", "FAIL");
                self.form.set_text("editor", x::DEFAULT_TEMPLATE);
                self.update(gate);
            }
            "pickupBrowse" => return vec![Do::Browse("pickup")],
            "archiveBrowse" => return vec![Do::Browse("archive")],
            "pickupOpen" | "archiveOpen" => {
                let d = self.form.trimmed(id.trim_end_matches("Open"));
                return Some(d).filter(|d| !d.is_empty()).map(Do::Open).into_iter().collect();
            }
            "enabled" | "pickup" | "archive" => self.update(gate),
            _ => {}
        }
        vec![]
    }
    fn update(&mut self, gate: bool) {
        let (v, problem) = (self.values(), self.layout_problem());
        let edited = !self.template.is_empty();
        let other_words = [("passWord", "PASS"), ("failWord", "FAIL")].iter().any(|(id, d)| !["", *d].contains(&self.form.trimmed(id).as_str()));
        let f = &mut self.form;
        let on = f.on("enabled");
        for id in ["pickup", "archive", "keep"] {
            f.enable(id, on);
        }
        if problem.is_empty() {
            let job = |n: &str| JobLine { name: n.into(), verdict: "PASS".into() };
            let b = Board { serial: "FIC12345678", result: "PASS", jobs: &[job("Top"), job("Bottom")], application: "demo_led_panel", when: x::now() };
            if let Ok(text) = x::make(&v, &b) {
                f.set_text("example", strip(&text));
            }
            let (text, tone) = if edited { ("Edited layout", "warn") } else { ("Built-in layout", "") };
            f.say("layoutNote", text, tone);
        } else {
            // the last good example stays
            f.say("layoutNote", format!("Not valid: {problem}"), "fail");
        }
        f.enable("resetBtn", edited || other_words);
        let (text, tone) = if !on {
            ("", "")
        } else if v["pickup_folder"] == "" && v["archive_folder"] == "" {
            ("Choose at least one folder - no XML is written without one.", "warn")
        } else if gate {
            ("", "")
        } else {
            ("Settings > Barcode is off: no board has a serial number, so no XML is written until it is on.", "warn")
        };
        f.say("status", text, tone);
    }
    pub fn say(&mut self, text: &str, tone: &'static str) {
        self.form.say("status", text, tone);
    }
    pub fn restore_defaults(&mut self, gate: bool) {
        let (v, mut d) = (self.values(), x::defaults());
        for k in ["pickup_folder", "archive_folder"] {
            d.insert(k.into(), v[k].clone());
        }
        self.show_values(&d, gate);
    }
}
impl Default for XmlPage {
    fn default() -> Self {
        Self::new()
    }
}
