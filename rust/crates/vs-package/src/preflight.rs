//! What this PC has and what is missing, before a line relies on it: a job
//! made on a PC with everything, run on one without, would read worse and
//! nothing in its results would say why. Nothing here is fatal; what is
//! missing is named with what it costs and how to get it.
//!
//! Python's rows for its own packages (Qt, NumPy, other text engines, bar
//! code readers) are gone: those are part of this program or not ported.
use vs_engine::{infer, part_finder, paths, reader, tools::learned};

/// Something that can be missing on a PC.
#[derive(Debug, Clone, Default)]
pub struct Row {
    pub name: String,
    pub ok: bool,
    /// what it is for
    pub why: String,
    /// nothing works without it
    pub required: bool,
    /// how to get it
    pub fix: String,
}
/// The text reader as it will really run; no device when it does not.
#[derive(Debug, Clone, Default)]
pub struct Reader {
    pub device: Option<String>,
    pub models: Vec<String>,
    pub error: Option<String>,
}
#[derive(Debug, Clone, Default)]
pub struct Found {
    pub program: String,
    pub platform: String,
    pub folder: String,
    pub rows: Vec<Row>,
    pub reader: Reader,
    /// the graphics-card routes of the network runtime; none: processor only
    pub gpu: Vec<String>,
    /// the deep model of the trained surface check is here
    pub deep: bool,
    /// the Find parts model is here
    pub parts: bool,
    /// what did not start, and why
    pub reasons: Vec<(String, String)>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level {
    Good,
    Warn,
    Bad,
}

/// Looks at this PC. The text networks are loaded, so the answer is what an
/// inspection gets; off the window's thread, then. `camera`: why Basler
/// cameras cannot be used (`vs_camera::Backend::unavailable`).
pub fn look(camera: Option<String>) -> Found {
    let runtime = infer::unavailable();
    let row = |name: &str, bad: &Option<String>, why: &str, fix: &str| Row {
        name: name.into(), ok: bad.is_none(), why: why.into(), required: false, fix: fix.into() };
    let rows = vec![
        row("onnxruntime", &runtime, "Read text, Verify text, the deep Trained surface check and Detect with YOLO. \
             The onnxruntime-directml build runs them on the GPU", "put onnxruntime beside the program"),
        row("Basler pylon", &camera, "Basler GigE and USB3 cameras. Without it only ordinary webcams work, through OpenCV",
            "install the Basler Pylon SDK from baslerweb.com"),
    ];
    let mut reasons: Vec<(String, String)> = [("onnxruntime", runtime.clone()), ("Basler pylon", camera)].into_iter()
        .filter_map(|(n, e)| Some((n.into(), e?))).collect();
    let mut read = Reader::default();
    if reader::available() {
        let (device, error) = reader::status();
        read = Reader { models: if device.is_some() { reader::models() } else { vec![] }, device: device.map(String::from), error };
        if let (None, None, Some(e)) = (&read.device, &runtime, &read.error) {
            reasons.push(("PP-OCR".into(), e.clone()));
        }
    }
    Found {
        program: format!("Vision Station {}", env!("CARGO_PKG_VERSION")), platform: vs_os::system_name(),
        folder: paths::home().display().to_string(), rows, reader: read,
        gpu: infer::gpu_providers().into_iter().map(String::from).collect(),
        deep: learned::deep_available(), parts: part_finder::available(), reasons,
    }
}

impl Found {
    /// The text engine that will be used.
    pub fn engine(&self) -> Option<String> {
        self.reader.device.as_ref().map(|d| format!("PP-OCR on the {}", if d == "GPU" { "GPU" } else { "CPU" }))
    }
    pub fn missing_required(&self) -> Vec<&str> {
        self.rows.iter().filter(|r| r.required && !r.ok).map(|r| r.name.as_str()).collect()
    }
    /// In short, for when the program starts.
    pub fn summary(&self) -> Vec<(Level, String)> {
        let need = self.missing_required();
        if !need.is_empty() {
            return vec![(Level::Bad, format!("Cannot run without: {}", need.join(", ")))];
        }
        let mut out = vec![];
        match (&self.reader.device, &self.reader.error) {
            (Some(_), Some(e)) => out.push(format!("Text reading fell back to the CPU: {e}")),
            (None, _) => out.push("No text reader available, so Read text and Verify text will not work. Put the OCR models in models/ocr".into()),
            _ => {}
        }
        out.extend(self.rows.iter().filter(|r| !r.ok).map(|r| format!("{} missing, so {} is unavailable. {}", r.name, r.why, r.fix)));
        if !self.parts {
            out.push("The Find parts model (models/parts/parts_general.onnx) is missing, so Find parts (AI) is unavailable.".into());
        }
        if out.is_empty() {
            return vec![(Level::Good, "Everything is installed.".into())];
        }
        out.into_iter().map(|s| (Level::Warn, s)).collect()
    }
    /// The whole report, and whether the program can run at all.
    pub fn report(&self) -> (String, bool) {
        let mut s = vec!["Vision Station preflight".to_string(), "=".repeat(68)];
        s.extend([format!("  Program  {}", self.program), format!("  Platform {}", self.platform), format!("  Folder   {}", self.folder), String::new()]);
        let width = self.rows.iter().map(|r| r.name.chars().count()).max().unwrap_or(0);
        s.extend(self.rows.iter().map(|r| {
            let mark = if r.ok { "yes" } else if r.required { "MISSING" } else { "no" };
            format!("  {:<width$}  {mark:<8} {}", r.name, r.why)
        }));
        s.push(String::new());
        let gpu = if self.gpu.is_empty() { "none - trained models and text reading run on the CPU".into() } else { self.gpu.join(", ") };
        s.push(format!("  GPU runtime: {gpu}"));
        s.push(format!("  Text reading will use: {}", self.engine().as_deref().unwrap_or("nothing - no engine available")));
        if self.reader.device.is_some() {
            s.push(format!("     models: {}", self.reader.models.join(", ")));
            s.extend(self.reader.error.as_ref().map(|e| format!("     {e}")));
        }
        let deep = if self.deep { "deep model available" } else { "statistical model only (models/backbone is empty)" };
        s.push(format!("  Trained surface check: {deep}"));
        let parts = if self.parts { "model available (models/parts)" } else { "unavailable - models/parts/parts_general.onnx is missing" };
        s.push(format!("  Find parts (AI): {parts}"));
        s.extend(self.reasons.iter().map(|(name, why)| format!("     {name} did not start: {why}")));
        s.push(String::new());
        let need: Vec<&Row> = self.rows.iter().filter(|r| r.required && !r.ok).collect();
        if !need.is_empty() {
            s.push("  CANNOT RUN. Install these first:".into());
            s.extend(need.iter().map(|r| format!("     {}", r.fix)));
            return (s.join("\n") + "\n", false);
        }
        let lacks: Vec<&str> = self.rows.iter().filter(|r| !r.ok).map(|r| r.name.as_str()).collect();
        s.push(if lacks.is_empty() { "  Everything is installed.".into() } else {
            format!("  The application will run. Not part of this package (optional): {}", lacks.join(", "))
        });
        s.extend([String::new(), format!("  Start with:  VisionStation{}", std::env::consts::EXE_SUFFIX)]);
        (s.join("\n") + "\n", true)
    }
}
