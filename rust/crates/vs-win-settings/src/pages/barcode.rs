use super::*;
use std::path::Path;
use vs_core::{barcode as rules, xml_report};

/// BarcodeForm of barcode_panel.py: Settings > Barcode, and the Run view's
/// own dialog.
pub struct BarcodePage {
    pub form: Form,
    results: String,
    /// keys not on the page are kept as they were
    cfg: Dict,
}
impl BarcodePage {
    /// `ports`: this PC's serial ports; `results`: the folder of the result pictures.
    pub fn new(ports: &[String], results: &str) -> BarcodePage {
        let some = |first: (&str, Value), rest: Vec<(String, Value)>| [(first.0.to_string(), first.1)].into_iter().chain(rest).collect::<Vec<_>>();
        let speeds = [9600, 19200, 38400, 57600, 115200].map(|b| (b.to_string(), json!(b))).to_vec();
        let g = vec![
            Group::new("Barcode check", "When this is on, the Run view inspects a part only after its barcode has been scanned and passes the rule below, \
                and keeps that part's result pictures in a folder named after the barcode. When it is off, inspection works as before. Runs from a job \
                editor, while teaching, are never held for a barcode.")
                .row("Check the barcode before inspecting", "", [switch("enabled", false)]),
            Group::new("Rule", "Example: starts with FIC, 11 characters - FIC12345678 passes; FIC1234 and ABC12345678 do not.")
                .row("Starts with", "The first letters every valid code has. Empty: any start.", [field("prefix", 200.0).holder("e.g. FIC").look(Look::Mono)])
                .row("Length", "The whole code, the starting letters included", [number("length", 0.0, 200.0, 0, 1.0, " characters").special("Any length").wide(200.0)])
                .row("Capital letters must match", "Off: fic12345678 passes a rule written FIC", [switch("match_case", false)]),
            Group::new("Try a code", "").stack([field("trial", 0.0).holder("Scan or type a code to test the rule").look(Look::Mono), words("trialResult", "", Look::Status)]),
            Group::new("Scanner and pictures", "")
                .row("Inspect as soon as a valid code is scanned", "Off: a valid scan waits for Run (F5) or the line's trigger", [switch("auto_run", true)])
                .row("One job at a time", "An application with several jobs: a scan starts the board, each job's picture is taken in turn (Capture or F5), with \
                     Undo for a board placed the wrong way. The next barcode is taken only when every job of this board is inspected. With barcodes off, Run \
                     takes one job and the next Run the next job.", [switch("one_by_one", true)])
                .row("Scanning", "Both read the scanner on its COM (RS-232) port. Auto: the station triggers a fixed reader (Keyence SR-1000...) whenever it \
                     waits for a board. Either way the next barcode is taken only when every job of this board is inspected.", [choice("mode",
                     list(&[("Manual - the operator presses the scanner", "manual"), ("Auto - the station triggers the reader", "auto")]), 320.0)])
                .row("Read the code", "When Scan is pressed: nothing is read until the operator presses Scan (Run view or result app) - opening the program never \
                     starts a board, and Scan reads the same board again after its result was deleted. Automatically: the reader reads whenever the station \
                     waits for a board.", [choice("trigger", list(&[("When Scan is pressed", "button"), ("Automatically, whenever a board is wanted", "always")]), 320.0)])
                .row("Scan looks for a code for", "After this long with no valid code, Scan stops and waits to be pressed again",
                     [number("scanSecs", 2.0, 120.0, 0, 1.0, " s").wide(120.0)])
                .row("Scanner port", "Find automatically: every COM port but the light's is tried at the usual speeds; the scanner answers. A hand scanner that \
                     does not answer needs its port, speed and parity chosen here.", [
                    choice("autoPort", some(("Find automatically", json!("")), ports.iter().map(|p| (p.clone(), json!(p))).collect()), 170.0),
                    choice("baud", some(("Any speed", json!(0)), speeds), 110.0),
                    choice("parity", list(&[("Any parity", ""), ("No parity", "N"), ("Even", "E"), ("Odd", "O")]), 110.0)])
                .row("Read time per try", "How long one trigger looks for a code before it tries again", [number("readMs", 200.0, 10000.0, 0, 100.0, " ms").wide(120.0)])
                .wide([words("autoState", "", Look::Help)])
                .wide([words("whereLabel", "", Look::Help)]),
        ];
        let mut p = BarcodePage {
            form: Form { keeps: "the scanning mode, the scanner's port (speed, parity) and the folder",
                         ..Form::new("Barcode", "Inspect a part only after its barcode is scanned, and keep its pictures in a folder named after it.", g) },
            results: results.into(),
            cfg: rules::defaults(),
        };
        p.show_values(&rules::defaults());
        p
    }
    pub fn show_values(&mut self, cfg: &Dict) {
        let merged = vs_core::py::merged(&rules::defaults(), Some(cfg));
        let cfg = rules::migrate(merged.clone()).unwrap_or(merged);
        let f = &mut self.form;
        let or = |k: &str, or: &str| Some(string(&cfg, k)).filter(|s| !s.is_empty()).unwrap_or(or.into());
        f.pick_or_first("mode", &json!(or("mode", "manual")));
        f.pick_or_add("autoPort", &string(&cfg, "auto_port"));
        f.pick_or_first("baud", &json!(whole(&cfg, "auto_baud", 0)));
        f.pick_or_first("parity", &json!(string(&cfg, "auto_parity")));
        f.set_num("readMs", whole(&cfg, "auto_read_ms", 1000) as f64);
        f.pick_or_first("trigger", &json!(or("auto_trigger", "button")));
        f.set_num("scanSecs", whole(&cfg, "auto_scan_s", 10) as f64);
        f.set_text("prefix", string(&cfg, "prefix"));
        f.set_num("length", whole(&cfg, "length", 0) as f64);
        for (id, k, or) in [("enabled", "enabled", false), ("match_case", "match_case", false), ("auto_run", "auto_run", true),
                            ("one_by_one", "one_job_at_a_time", true)] {
            f.set_on(id, yes(&cfg, k, or));
        }
        self.cfg = cfg;
        self.update();
    }
    pub fn values(&self) -> Dict {
        let (f, mut out) = (&self.form, self.cfg.clone());
        let (port, baud, parity) = (f.data_str("autoPort"), f.data("baud").as_i64().unwrap_or(0), f.data_str("parity"));
        if (&port, baud, &parity) != (&string(&out, "auto_port"), whole(&out, "auto_baud", 0), &string(&out, "auto_parity")) {
            out.insert("auto_found".into(), json!([])); // chosen by hand: found again within it
        }
        out.extend(dict(json!({"enabled": f.on("enabled"), "prefix": f.trimmed("prefix"), "length": f.num("length") as i64, "match_case": f.on("match_case"),
            "auto_run": f.on("auto_run"), "one_job_at_a_time": f.on("one_by_one"), "mode": f.data("mode"), "source": "serial", "auto_port": port,
            "auto_baud": baud, "auto_parity": parity, "auto_read_ms": f.num("readMs") as i64, "auto_trigger": f.data("trigger"),
            "auto_scan_s": f.num("scanSecs") as i64, "folder": ""})));
        out
    }
    /// What the scanner's port is doing: connected on COM1, looking...
    pub fn show_auto_state(&mut self, text: &str) {
        self.form.set_text("autoState", text);
    }
    pub fn changed(&mut self, _id: &str) -> Vec<Do> {
        self.update();
        vec![]
    }
    fn update(&mut self) {
        let v = self.values();
        let on = yes(&v, "enabled", false);
        let auto = v["mode"] == "auto";
        let f = &mut self.form;
        // one job at a time holds without barcodes too: Run takes one job
        for id in ["prefix", "length", "match_case", "mode", "autoPort", "readMs", "parity", "baud", "trial", "trigger", "scanSecs"] {
            f.enable(id, on);
        }
        // auto reads only when the board is wanted: the scan always starts it
        f.enable("auto_run", on && !auto);
        f.show_row("readMs", auto);
        f.show_row("trigger", auto);
        f.show_row("scanSecs", auto && v["auto_trigger"] == "button");
        let rule = rules::describe(&v).unwrap_or_else(|e| e);
        if vs_core::py::strip(f.text("trial")).is_empty() {
            f.say("trialResult", format!("Rule: {rule}"), "");
        } else {
            let (ok, why) = rules::check(f.text("trial"), &v).unwrap_or_else(|e| (false, e));
            let (text, tone) = if ok { (format!("Passes - {rule}"), "pass") } else { (format!("Refused: {why}"), "fail") };
            f.say("trialResult", text, tone);
        }
        let prefix = string(&v, "prefix");
        let day = xml_report::local(xml_report::now()).format("%Y-%m-%d").to_string();
        let place = Path::new(&self.results).join(day).join(format!("{}...", if prefix.is_empty() { "CODE" } else { &prefix }));
        f.set_text("whereLabel", if !on {
            String::new()
        } else if self.results.is_empty() {
            "No result pictures are kept: choose a folder in Settings > Results".into()
        } else {
            format!("Each part's pictures go in a folder named after its barcode, e.g. {}", place.display())
        });
    }
    pub fn restore_defaults(&mut self) {
        let (v, mut d) = (self.values(), rules::defaults());
        for k in ["mode", "auto_port", "auto_baud", "auto_parity", "auto_found", "auto_read_ms", "folder"] {
            if let Some(v) = v.get(k) {
                d.insert(k.into(), v.clone());
            }
        }
        self.show_values(&d);
    }
}
