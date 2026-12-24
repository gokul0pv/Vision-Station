//! Every command of the main window: the menu bar (advanced), More (simple),
//! Run's own menu, a job's menu, the command bar, and what an operator may
//! use. Words, order and states as in main_window.py; each command has an id,
//! which `MainWindow::act` runs.

#[derive(Debug, Clone, Default, PartialEq)]
pub struct State {
    pub advanced: bool,
    pub operator: bool,
    pub parallel: bool,
    /// Settings > General > Use advanced model for training
    pub training: bool,
    pub teach: bool,
    pub running: bool,
    pub barcode: bool,
    /// the project holds jobs that can be added and removed
    pub job_app: bool,
    pub undo: Option<String>,
    pub redo: Option<String>,
    /// Operator Mode was left: Python then has Undo and Redo on until the next change
    pub unlocked: bool,
    pub theme: String,
    pub sidebar: bool,
    pub queue: bool,
}
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Row {
    pub id: &'static str,
    pub text: String,
    pub icon: &'static str,
    pub keys: &'static str,
    /// the id of the row it is under; "" at the top
    pub under: &'static str,
    pub separator: bool,
    pub submenu: bool,
    pub enabled: bool,
    pub checked: bool,
}

/// Not in Python: Slint's free licence asks for its AboutSlint in a window
/// that the menu reaches, for an operator too.
pub const ABOUT: &str = "About Vision Station";
/// What an operator may use (OPERATOR_ALLOWED).
const OPERATORS: &[&str] = &[
    "exit", "run", "continuous", "stop", "history", "operator", "queue-all", "queue-failures", "run-view", "sidebar", "getting-started", "shortcuts",
    "check", "find", "about",
];
pub fn allowed(id: &str, s: &State) -> bool {
    !s.operator || OPERATORS.contains(&id)
}

struct Rows<'a>(Vec<Row>, &'a State, &'static str);
impl Rows<'_> {
    fn add(&mut self, id: &'static str, icon: &'static str, text: &str) -> &mut Row {
        let (text, keys) = text.split_once("   (").map_or((text, ""), |(t, k)| (t, k.trim_end_matches(')')));
        let on = allowed(id, self.1);
        self.0.push(Row { id, icon, text: text.into(), keys: key(keys), under: self.2, enabled: on, ..Row::default() });
        self.0.last_mut().unwrap()
    }
    fn line(&mut self) {
        self.0.push(Row { separator: true, under: self.2, ..Row::default() });
    }
    fn menu(&mut self, id: &'static str, text: &str) {
        self.2 = "";
        self.0.push(Row { id, text: text.into(), submenu: true, enabled: true, ..Row::default() });
        self.2 = id;
    }
}
fn key(k: &str) -> &'static str {
    ["F5", "F6", "F2", "Ctrl+F", "Ctrl+J", "add, rename, delete"].into_iter().find(|x| *x == k).unwrap_or("")
}
fn operator(s: &State) -> &'static str {
    if s.operator { "Leave Operator Mode" } else { "Operator Mode" }
}

/// The menu bar: File, Run, Edit, Window, View, Help.
pub fn menu_bar(s: &State) -> Vec<Row> {
    let mut m = Rows(vec![], s, "");
    m.menu("file", "File");
    m.add("new", "add", "New Application...");
    m.add("open", "open", "Open Application...");
    m.add("save-all", "save", "Save All");
    m.line();
    m.add("export", "export", "Export Package...");
    m.add("import", "import", "Import Package...");
    m.add("results", "output", "Result Output...");
    m.add("settings", "gear", "Settings...");
    m.line();
    m.add("jobs", "job", "Jobs...   (add, rename, delete)");
    m.add("rename-project", "rename", "Rename Project...");
    m.add("posted", "grid_results", "Configure Posted Items...");
    m.line();
    m.add("exit", "", "Exit");
    m.menu("run-menu", "Run");
    m.add("run", "run", "Run Once   (F5)");
    m.add("continuous", "run_continuous", "Run Continuously   (F6)");
    m.add("stop", "stop", "Stop");
    m.add("parallel", "", "Run Jobs in Parallel").checked = s.parallel;
    m.line();
    m.add("history", "history", "Production History");
    m.add("find", "find_picture", "Find Picture...   (Ctrl+F)");
    m.line();
    m.add("operator", "job", operator(s));
    m.add("password", "", "Set Supervisor Password...");
    m.line();
    m.add("line", "output", "Communication...");
    m.menu("edit", "Edit");
    for (id, icon, word, what) in [("undo", "reset", "Undo", &s.undo), ("redo", "", "Redo", &s.redo)] {
        let text = what.as_ref().map_or(word.to_string(), |w| format!("{word} {w}"));
        let on = what.is_some() || s.unlocked;
        m.add(id, icon, &text).enabled &= on;
    }
    m.menu("window", "Window");
    m.add("run-view", "job", "Run View");
    m.add("close-editors", "", "Close all editors");
    m.menu("view", "View");
    m.add("queue-all", "", "Results queue: all runs");
    m.add("queue-failures", "", "Results queue: failures only");
    m.line();
    m.add("sidebar", "", "Sidebar").checked = s.sidebar;
    m.add("queue", "", "Results queue").checked = s.queue;
    m.line();
    m.0.push(Row { id: "theme", text: "Theme".into(), submenu: true, enabled: true, under: "view", ..Row::default() });
    for (id, mode, text) in [("theme-system", "system", "Use Windows setting"), ("theme-light", "light", "Light"), ("theme-dark", "dark", "Dark")] {
        let r = m.add(id, "", text);
        (r.under, r.checked) = ("theme", s.theme == mode);
    }
    m.line();
    m.add("advanced", "", "Advanced mode").checked = s.advanced;
    m.add("reset-layout", "layout", "Reset Layout");
    m.menu("help", "Help");
    m.add("getting-started", "help", "Getting started");
    m.add("shortcuts", "", "Keyboard shortcuts");
    m.add("check", "test", "Check installation...");
    m.add("about", "", ABOUT);
    m.0
}
/// More: what the menu bar holds, in the simple view.
pub fn more(s: &State) -> Vec<Row> {
    let mut m = Rows(vec![], s, "");
    m.add("new", "add", "New project...");
    m.add("open", "open", "Open project...");
    m.add("save-all", "save", "Save all");
    m.line();
    m.add("jobs", "job", "Jobs...   (add, rename, delete)");
    m.add("rename-project", "rename", "Rename project...");
    m.add("reset", "counts", "Reset counts");
    m.line();
    m.add("export", "export", "Export package...");
    m.add("import", "import", "Import package...");
    m.line();
    m.add("operator", "job", operator(s));
    m.add("settings", "gear", "Settings...");
    m.line();
    m.add("getting-started", "help", "Getting started");
    m.add("shortcuts", "", "Keyboard shortcuts");
    m.add("about", "", ABOUT);
    m.0
}
pub const TEACH_ON: &str = "Takes pictures of the good part and trains the job's own AI model";
pub const TEACH_OFF: &str = "Switch on Settings > General > Use advanced model for training first";
/// The menu at Run's arrow.
pub fn run_menu(s: &State) -> Vec<Row> {
    let mut m = Rows(vec![], s, "");
    let normal = m.add("run-normal", "", "Normal run");
    (normal.checked, normal.enabled) = (!s.teach, true);
    let teach = m.add("run-teach", "", "Model teaching run");
    (teach.checked, teach.enabled) = (s.teach, s.training);
    m.0
}
/// A job as its menu needs it.
#[derive(Debug, Clone, Default)]
pub struct Job {
    pub trained: bool,
    pub uses_camera: bool,
}
/// The right button on a job, or beside the jobs.
pub fn job_menu(s: &State, job: Option<&Job>) -> Vec<Row> {
    let mut m = Rows(vec![], s, "");
    if let Some(j) = job {
        m.add("job-open", "", "Open Job Editor");
        m.add("job-rename", "rename", "Rename...   (F2)");
        m.add("job-picture", "exposure", "Picture settings...");
        if s.job_app {
            m.add("job-remove", "", "Remove...");
        }
        m.line();
        if s.training {
            m.add("job-teach", "", if j.trained { "Model teaching run (retrain)..." } else { "Model teaching run..." }).enabled = !s.running;
        }
        if j.trained {
            m.add("job-live", "", "Live test on camera...").enabled = !s.running && j.uses_camera;
            m.add("job-untrain", "", "Remove advanced model...");
        }
        m.line();
    }
    m.add("add-job", "add", "Add Job...   (Ctrl+J)").enabled = s.job_app;
    m.0
}

/// A button of the command bar, in its order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Tool {
    pub id: &'static str,
    pub text: &'static str,
    pub tip: &'static str,
    pub enabled: bool,
    pub checked: bool,
}
pub fn bar(s: &State) -> Vec<Tool> {
    let t = |id, text, tip| Tool { id, text, tip, enabled: allowed(id, s), checked: false };
    let mut v = vec![if s.teach {
        t("run", "Teach model", "Model teaching run: take pictures of the good part and train the job's own AI model")
    } else {
        t("run", "Run", "Inspect once - the job in front, or every job   (F5)")
    }];
    v.push(t("continuous", "Continuous", "Inspect every part as it comes, until pressed again   (F6)"));
    if s.advanced {
        v.push(t("open", "Open Application...", "Open another application   (Ctrl+O)"));
        v.push(t("save-all", "Save All", "Save every changed job   (Ctrl+S)"));
        v.push(t("reset", "Reset Counts", "Zero the counts and clear the results queue"));
    }
    v.push(t("add-job", "Add job", "Add a job (an inspection) to this project - a picture of a good part from the camera or a file   (Ctrl+J)"));
    v.push(t("live", "Live Camera", "Live Camera - the camera's picture for aiming, positioning the part, focus and exposure. Nothing is inspected."));
    v.push(Tool {
        checked: s.barcode,
        ..t("barcode", "Barcode", "Barcode check - inspect a part only after its barcode is scanned, and keep its pictures in a folder named after it")
    });
    v.push(t("find", "Find picture", "Find picture - type or scan a barcode and see its pictures; double-click one to open its folder   (Ctrl+F)"));
    v.push(t("settings", "Settings", "Settings - camera, result pictures, line connection, appearance and security   (Ctrl+,)"));
    v
}
pub const MODES: [&str; 3] = ["Run", "Build", "History"];
pub const MODE_ICONS: [&str; 3] = ["job", "build", "history"];
pub const MODE_TIPS: [&str; 3] =
    ["Watch parts being inspected  (Ctrl+1)", "Set up what to check  (Ctrl+2)", "Yield, and the checks that reject most  (Ctrl+3)"];
pub const BUILD_LOCKED: &str = "Operator Mode - building is locked. More > Leave Operator Mode unlocks it.";

pub const GETTING_STARTED: &str = "Three views, on the switch at the top left:\n\n\
    RUN  -  watch parts being inspected. Run (F5) inspects one part; Continuous\n\
    (F6) inspects every part as it comes. The verdict and its reasons are at\n\
    the top; recent parts are in the list below.\n\n\
    BUILD  -  set up what to check. The guide on the right walks through it:\n\
    a picture of a good part, a Locate check so the others follow the part,\n\
    then Add a check - pick the question, drag the blue box over the feature,\n\
    and say what to expect. Press Run to test, Ctrl+S to save.\n\n\
    HISTORY  -  yield over time and the checks that reject most parts.\n\n\
    More (top right) holds projects, packages, the line connection, Operator\n\
    Mode (locks Build for the line) and Advanced mode - the full engineering\n\
    view with every tool, setting and terminal.";
/// "keys\\twhat they do"; a line without a tab is a heading.
pub const SHORTCUTS: &str = "F5\tRun once - the job in front, or every job\n\
    F6\tRun continuously / stop\n\
    Ctrl+S\tSave the job in front, or all\n\
    Ctrl+O\tOpen application\n\
    Ctrl+Z / Ctrl+Y\tUndo / redo\n\
    \n\
    In a Job Editor's tool list:\n\
    Enter\tOpen the tool\n\
    F2\tRename it\n\
    Del\tDelete it (Ctrl+Z brings it back)\n\
    \n\
    On an image - as in a drawing application:\n\
    V\tPointer; hold the left button on the picture to drag it\n\
    Space / middle\tDrag the picture, over regions too\n\
    Shift-drag\tOn empty picture: select several regions\n\
    R / E / P\tDraw a rectangle / ellipse / polygon region\n\
    Drag a handle\tResize; Shift keeps proportions, Alt from the centre\n\
    Grip or corner\tDrag the round grip, or just outside a corner, to rotate;\n\
    \tShift snaps to 15°\n\
    [  ]\tRotate 1° (Shift: 15°)\n\
    Shift-drag\tMove along one axis; Ctrl turns snapping off\n\
    Shift-click\tAdd to or remove from the selection\n\
    Alt-drag\tDuplicate (or Ctrl+D)\n\
    Arrows\tNudge 1 px (Shift: 10 px)\n\
    Ctrl+A\tSelect every region\n\
    Ctrl+0 / 1 / 2\tFit / actual size / zoom to the selection\n\
    Right-click\tRotate, align, distribute, lock\n\
    Wheel\tZoom about the pointer";
