use super::*;
use vs_engine::annotate::{self, DEFAULT_NG, DEFAULT_OK};
use vs_station::settings::{result_defaults, LINE_SCALES};
use vs_ui::picker::{Pair, Picker};

pub struct ResultsPage {
    pub form: Form,
    /// what an exported job file does with its results, as last saved
    exported: Option<Dict>,
}
impl ResultsPage {
    /// `output`: the open application's; None without one.
    pub fn new(output: Option<Dict>) -> ResultsPage {
        let scales = LINE_SCALES.iter().map(|(v, name)| (format!("{name}  (x{})", vs_core::py::g(*v, 6)), json!(v)));
        let mut g = vec![
            Group::new("Result pictures", "Pictures are written in the background, so saving never slows an inspection. Each day has its own folder, and a \
                scanned part its own folder inside it: 2026-11-17\\143502_118_Top_REJECT.jpg, or 2026-11-17\\FIC12345678\\143502_118_Top_REJECT.jpg. \
                Find one with Find picture (Ctrl+F).")
                .row("Folder", "", [field("folder", 300.0).holder("Not saved"), button("browse", "Choose..."), button("openBtn", "Show").tip("Open the folder in Explorer")])
                .row("Save", "", [choice("which", list(&[("Every part", "all"), ("Rejected parts only", "fail"), ("Accepted parts only", "pass")]), 220.0)])
                .row("Clean picture of every part", "Every part is saved clean - nothing drawn on it - and, as chosen under Save with markings (below the \
                     colours), also marked where it passed or failed. Off: the Annotated / Original switches below decide", [switch("cleanGood", true)])
                .row("Annotated picture", "The result page's boxes and verdict on the full-resolution image", [switch("annotated", true)])
                .row("Results in words", "OK / NG, the text read, sizes in mm - beside each check", [choice("labels",
                     [("Every check", json!(true)), ("Failed checks only", json!("failed")), ("None - outlines only", json!(false))], 220.0)])
                .row("Verdict banner above the picture", "", [switch("banner", true)])
                .row("Original picture", "Exactly what the camera delivered - full resolution, nothing drawn", [switch("original", false)])
                .row("File format", "AVIF quality 55 keeps a 20-megapixel picture under 1 MB and differs from the camera's picture less than its own noise \
                     does. Lossless (PNG) cannot be made small: the camera's noise is most of the picture", [choice("format",
                     list(&[("AVIF - small, about 1 MB", "avif"), ("JPEG - about 3-6 MB", "jpg"), ("PNG - lossless, about 24 MB", "png")]), 220.0)])
                .row("Quality", "AVIF 55 / JPEG 90 suggested", [number("quality", 30.0, 100.0, 0, 1.0, "").wide(90.0)]),
            Group::new("Result colours and lines", "Used on screen and in saved result pictures. Solid colours only. OK and NG can never share a colour: the \
                one chosen for OK is greyed out for NG, and the other way round. Pictures already saved keep their colours.")
                .row("OK colour", "", [colour("okColour")])
                .row("NG colour", "", [colour("ngColour")])
                .row("Save with markings", "Pressed: that kind of part is also saved with its markings drawn in the OK / NG colours above. The clean picture is \
                     always kept", [button("markedGood", "Good pictures").wide(130.0).tip("Good parts: also saved with their markings"),
                                    button("markedNg", "NG pictures").wide(130.0).tip("NG parts: also saved marked where they failed")])
                .row("Line thickness", "Outlines of every check; the words keep their size", [choice("lineScale", scales, 220.0)])
                .row("OK labels on every check", "On: the Run View labels every good check OK, however many checks the job has. Off: with more than 12 checks \
                     only the failed ones are labelled, so an NG is not lost among the OKs. Saved pictures are unchanged; every outline is always drawn",
                     [switch("okTags", false)])
                .row("", "", [button("resetLook", "Restore default colours and lines")]),
        ];
        if let Some(o) = &output {
            let mut folder = field("expFolder", 300.0).holder("Not saved");
            folder.text = string(o, "folder");
            g.push(Group::new("Exported job files", "What a job file exported from this application does with each result - saved with the application.")
                .row("Folder for annotated pictures", "", [folder, button("expBrowse", "Choose...")])
                .row("Rejected parts only", "", [switch("expFail", yes(o, "only_failures", false))])
                .row("Show each result in a window", "", [switch("expShow", yes(o, "show", true))]));
        }
        let both = [DEFAULT_OK, DEFAULT_NG];
        let mut form = Form { keeps: "the folders pictures are saved in", ..Form::new("Results", "Where each inspected part's picture is kept.", g) };
        form.colours = Some(Pair::new(Picker::new(DEFAULT_OK, &both, "OK"), Picker::new(DEFAULT_NG, &both, "NG")));
        ResultsPage { form, exported: output }
    }
    pub fn show_values(&mut self, d: &Dict) {
        let f = &mut self.form;
        f.set_text("folder", string(d, "folder"));
        f.pick_or_first("which", d.get("which").unwrap_or(&json!("all")));
        f.pick("labels", match d.get("labels") {
            Some(v) if v == "failed" => 1,
            None | Some(Value::Bool(true)) => 0,
            _ => 2,
        });
        f.pick_or_first("format", d.get("format").unwrap_or(&json!("avif")));
        f.set_num("quality", whole(d, "quality", 55) as f64);
        for (id, k, or) in [("annotated", "annotated", true), ("original", "original", false), ("banner", "banner", true), ("cleanGood", "clean_good", true),
                            ("markedGood", "marked_good", false), ("markedNg", "marked_ng", true), ("okTags", "ok_tags", false)] {
            f.set_on(id, yes(d, k, or));
        }
        self.show_look(&string(d, "ok_colour"), &string(d, "ng_colour"), d.get("line_scale"));
        self.sync();
    }
    fn show_look(&mut self, ok: &str, ng: &str, scale: Option<&Value>) {
        let or = |v: &str, or: &str| if v.is_empty() { or.to_string() } else { v.to_string() };
        if let Some(p) = &mut self.form.colours {
            p.set_pair(&or(ok, DEFAULT_OK), &or(ng, DEFAULT_NG), DEFAULT_NG);
        }
        let s = scale.map_or(1.0, |s| annotate::line_scale(Some(s)));
        // a value between the steps: the nearest, the thinner of two
        let near = (0..LINE_SCALES.len()).min_by(|a, b| (LINE_SCALES[*a].0 - s).abs().total_cmp(&(LINE_SCALES[*b].0 - s).abs())).unwrap_or(1);
        self.form.pick("lineScale", near as i32);
    }
    /// Words on the marking buttons, and what can be chosen: with clean
    /// pictures of every part the Annotated and Original switches say
    /// nothing, the marking buttons do.
    fn sync(&mut self) {
        let f = &mut self.form;
        for (id, name) in [("markedGood", "Good pictures"), ("markedNg", "NG pictures")] {
            let t = format!("{}{name}", if f.on(id) { "\u{2713}  " } else { "" });
            f.set_text(id, t);
        }
        f.enable("quality", f.data("format") != "png");
        let own = !f.on("cleanGood");
        for (id, on) in [("annotated", own), ("original", own), ("markedGood", !own), ("markedNg", !own)] {
            f.enable(id, on);
        }
        let marks = !own || f.on("annotated");
        f.enable("labels", marks);
        f.enable("banner", marks);
    }
    pub fn changed(&mut self, id: &str) -> Vec<Do> {
        let f = &mut self.form;
        match id {
            "browse" => return vec![Do::Browse("folder")],
            "expBrowse" => return vec![Do::Browse("expFolder")],
            "openBtn" => return Some(f.trimmed("folder")).filter(|d| !d.is_empty()).map(Do::Open).into_iter().collect(),
            "markedGood" | "markedNg" => {
                let on = !f.on(id);
                f.set_on(id, on);
            }
            "format" => {
                // each format's own sensible quality when switched to it
                let (kind, q) = (f.data_str(id), f.num("quality"));
                if kind == "avif" && q > 80.0 {
                    f.set_num("quality", 55.0);
                } else if kind == "jpg" && q < 70.0 {
                    f.set_num("quality", 90.0);
                }
            }
            "resetLook" => self.show_look(DEFAULT_OK, DEFAULT_NG, None),
            _ => {}
        }
        self.sync();
        vec![]
    }
    pub fn restore_defaults(&mut self) {
        let mut d = result_defaults();
        d.insert("folder".into(), json!(self.form.trimmed("folder")));
        self.show_values(&d);
        if self.exported.is_some() {
            self.form.set_on("expFail", false);
            self.form.set_on("expShow", true);
        }
    }
    pub fn values(&self) -> Dict {
        let f = &self.form;
        let (ok, ng) = f.colours.as_ref().map_or((DEFAULT_OK, DEFAULT_NG), |p| (p.0.colour(), p.1.colour()));
        dict(json!({"folder": f.trimmed("folder"), "which": f.data("which"), "annotated": f.on("annotated"), "original": f.on("original"),
                    "clean_good": f.on("cleanGood"), "marked_good": f.on("markedGood"), "marked_ng": f.on("markedNg"), "format_v": 2,
                    "labels": f.data("labels"), "banner": f.on("banner"), "format": f.data("format"), "quality": f.num("quality") as i64,
                    "ok_colour": ok, "ng_colour": ng, "line_scale": f.data("lineScale"), "ok_tags": f.on("okTags")}))
    }
    /// {"folder", "show", "only_failures"}, when they were changed.
    pub fn new_output(&self) -> Option<Dict> {
        let (f, was) = (&self.form, self.exported.as_ref()?);
        let v = dict(json!({"folder": f.trimmed("expFolder"), "show": f.on("expShow"), "only_failures": f.on("expFail")}));
        (!vs_core::py::equal(&Value::Object(v.clone()), &Value::Object(was.clone()))).then_some(v)
    }
    pub fn output_saved(&mut self, v: Dict) {
        self.exported = Some(v);
    }
}
