//! What this PC remembers: one JSON file with the keys Python kept in
//! `QSettings("VisionStation", "QuickBuild")`. On Windows, Python's own values
//! are read once, when the file is not there yet.
use serde_json::{json, Map, Value};
use sha2::Sha256;
use std::collections::BTreeMap;
use std::fs::{File, TryLockError};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime};
use vs_camera::CameraSettings;
use vs_core::py::{int_or, merged, str_or_empty, truthy, Dict};
use vs_core::{barcode, xml_report};
use vs_engine::py::{float, str_of};

pub const THEME: &str = "theme";
pub const GLASS: &str = "glass";
pub const ADVANCED: &str = "advanced";
pub const TABBED: &str = "tabbed";
pub const PARALLEL: &str = "parallel_jobs";
pub const VIVID: &str = "vivid_pictures";
pub const ADVANCED_TRAINING: &str = "advanced_training/use";
pub const TRAINING_SIZE: &str = "advanced_training/model";
pub const PASSWORD: &str = "supervisor_password";
pub const RECENT: &str = "recent_project_folders";
pub const RECENT_MAX: usize = 10;
/// The trainer's sizes a person can choose.
pub const SIZES: [&str; 3] = ["small", "medium", "large"];
/// A line's thickness as Settings > Results names it.
pub const LINE_SCALES: [(f64, &str); 5] =
    [(0.5, "Thin"), (1.0, "Standard"), (1.5, "Thick"), (2.0, "Extra thick"), (3.0, "Heavy")];

/// Safe to use from any thread; every change is on disk when `set` returns, or
/// `on_fault` hears why not. Several programs may share the file (Vision
/// Station started twice): each writes only the keys it changes, and reads the
/// file again when another has written it.
pub struct Settings {
    path: Option<PathBuf>,
    kept: Mutex<Kept>,
    faults: Mutex<Faults>,
}
#[derive(Default)]
struct Kept {
    all: Dict,
    /// Changed here and not on disk yet; None: removed.
    owed: BTreeMap<String, Option<Value>>,
    /// The file is there and could not be read the last time.
    refused: bool,
    /// The file's time and size when it was read. None: read it again.
    seen: Option<(SystemTime, u64)>,
}
impl Kept {
    /// What is owed, put over what the file says.
    fn over(&self, mut file: Dict) -> Dict {
        for (key, v) in &self.owed {
            match v {
                Some(v) => drop(file.insert(key.clone(), v.clone())),
                None => drop(file.shift_remove(key)),
            }
        }
        file
    }
}
type Heard = Arc<dyn Fn(String) + Send + Sync>;
#[derive(Default)]
struct Faults {
    heard: Option<Heard>,
    early: Vec<String>,
    last: String,
}
enum Read {
    There(Dict),
    Nothing,
    Broken(String),
    Refused(String),
}
/// A virus scanner or a backup holds a file for a moment: tried again so long.
fn read(p: &Path, patience: Duration) -> Read {
    let end = Instant::now() + patience;
    loop {
        match std::fs::read(p) {
            Ok(b) => return serde_json::from_slice(&b).map_or_else(|e| Read::Broken(e.to_string()), Read::There),
            Err(e) if e.kind() == ErrorKind::NotFound => return Read::Nothing,
            Err(e) if Instant::now() >= end => return Read::Refused(e.to_string()),
            Err(_) => std::thread::sleep(Duration::from_millis(50)),
        }
    }
}
fn beside(p: &Path, end: &str) -> PathBuf {
    let mut n = p.as_os_str().to_owned();
    n.push(end);
    n.into()
}
/// One program at a time reads, changes and writes the file. None where files
/// cannot be locked (some network folders).
fn alone(p: &Path) -> Result<Option<File>, String> {
    // not append: Windows locks no file that was opened only for that
    let f = match File::options().create(true).truncate(false).read(true).write(true).open(beside(p, ".lock")) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("[settings] not locked: {e}");
            return Ok(None);
        }
    };
    let end = Instant::now() + Duration::from_secs(2);
    loop {
        match f.try_lock() {
            Ok(()) => return Ok(Some(f)),
            Err(TryLockError::WouldBlock) if Instant::now() < end => std::thread::sleep(Duration::from_millis(1)),
            Err(TryLockError::WouldBlock) => return Err("another program is using it".into()),
            Err(TryLockError::Error(e)) => {
                eprintln!("[settings] not locked: {e}");
                return Ok(None);
            }
        }
    }
}

/// Where the file is: `VS_SETTINGS`, or the user's own settings folder.
pub fn default_path() -> PathBuf {
    if let Some(p) = std::env::var_os("VS_SETTINGS") {
        return p.into();
    }
    let home = || PathBuf::from(std::env::var_os("HOME").unwrap_or_default());
    let base = if cfg!(windows) {
        std::env::var_os("APPDATA").map(PathBuf::from).unwrap_or_default()
    } else if cfg!(target_os = "macos") {
        home().join("Library/Application Support")
    } else {
        std::env::var_os("XDG_CONFIG_HOME").map(PathBuf::from).unwrap_or_else(|| home().join(".config"))
    };
    base.join("VisionStation").join("QuickBuild.json")
}

/// A yes or no the way Python's settings files spell it.
pub fn yes(v: Option<&Value>, default: bool) -> bool {
    match v {
        None | Some(Value::Null) => default,
        Some(Value::Bool(b)) => *b,
        Some(v) => matches!(str_of(v).to_lowercase().as_str(), "true" | "1" | "yes"),
    }
}

impl Settings {
    /// Kept nowhere: for tests and programs that must not touch this PC's.
    pub fn in_memory() -> Settings {
        Settings { path: None, kept: Mutex::default(), faults: Mutex::default() }
    }
    /// Only where there is no file yet is this a first start. One that cannot
    /// be read is waited for, about two seconds, and never written over unread.
    pub fn open(path: &Path) -> Settings {
        let s = Settings { path: Some(path.into()), kept: Mutex::default(), faults: Mutex::default() };
        let mut k = s.held();
        let fault = match read(path, Duration::from_secs(2)) {
            Read::There(d) => {
                k.all = d;
                None
            }
            Read::Nothing => {
                k.all = python_values();
                if k.all.is_empty() { None } else { s.write(&mut k).unwrap_or_else(Some) }
            }
            Read::Broken(why) => Some(format!("{} is not readable ({why}). Vision Station starts with its standard settings; \
                                               the file is put aside before the first change is saved.", path.display())),
            Read::Refused(why) => {
                k.refused = true;
                Some(format!("{} could not be read: {why}. Vision Station starts with its standard settings and leaves the file as it is.", path.display()))
            }
        };
        drop(k);
        s.tell(fault);
        s
    }
    fn held(&self) -> MutexGuard<'_, Kept> {
        self.kept.lock().unwrap_or_else(|e| e.into_inner())
    }
    /// Told what goes wrong with the file, each fault once, from any thread;
    /// also what went wrong before.
    pub fn on_fault(&self, f: impl Fn(String) + Send + Sync + 'static) {
        let early = {
            let mut all = self.faults.lock().unwrap_or_else(|e| e.into_inner());
            all.heard = Some(Arc::new(f));
            std::mem::take(&mut all.early)
        };
        let heard = self.faults.lock().unwrap_or_else(|e| e.into_inner()).heard.clone();
        early.into_iter().for_each(|why| heard.iter().for_each(|f| f(why.clone())));
    }
    fn tell(&self, fault: Option<String>) {
        let mut all = self.faults.lock().unwrap_or_else(|e| e.into_inner());
        let Some(why) = fault else { return all.last.clear() };
        if all.last == why {
            return;
        }
        eprintln!("[settings] {why}");
        all.last.clone_from(&why);
        match all.heard.clone() {
            Some(f) => {
                drop(all);
                f(why);
            }
            None => all.early.push(why),
        }
    }
    /// What was changed here put into the file as it is now. An error: it
    /// stays owed and is tried again with the next change. Ok: something to say.
    fn write(&self, k: &mut Kept) -> Result<Option<String>, String> {
        let Some(p) = &self.path else {
            k.owed.clear();
            return Ok(None);
        };
        let not = |why: String| format!("Settings not saved to {}: {why}", p.display());
        p.parent().map_or(Ok(()), std::fs::create_dir_all).map_err(|e| not(e.to_string()))?;
        let _alone = alone(p).map_err(not)?;
        let (mut there, mut note) = (None, None);
        let new = match read(p, Duration::from_millis(if k.refused { 0 } else { 500 })) {
            Read::There(d) => {
                let new = k.over(d.clone());
                there = Some(d);
                new
            }
            Read::Nothing => k.all.clone(),
            Read::Refused(why) => {
                k.refused = true;
                return Err(not(why));
            }
            Read::Broken(why) => {
                let now = vs_core::xml_report::local(std::time::UNIX_EPOCH.elapsed().map_or(0.0, |d| d.as_secs_f64()));
                let name = format!(".not-readable-{}", now.format("%Y%m%d-%H%M%S"));
                let aside = (0..).map(|n| beside(p, &if n == 0 { name.clone() } else { format!("{name}-{n}") })).find(|a| !a.exists()).expect("a free name");
                std::fs::rename(p, &aside).map_err(|e| not(format!("it is not readable and cannot be put aside: {e}")))?;
                note = Some(format!("The settings file was not readable ({why}). It is kept as {}.", aside.display()));
                k.all.clone()
            }
        };
        if there.as_ref() != Some(&new) {
            let done = vs_store::atomic::write_json(p, &Value::Object(new.clone()), Some(2));
            done.map_err(|e| not([Some(e.to_string()), note.clone()].into_iter().flatten().collect::<Vec<_>>().join(". ")))?;
        }
        // not its time now: another program may have written since
        (k.all, k.refused, k.seen) = (new, false, None);
        k.owed.clear();
        Ok(note)
    }
    fn change(&self, key: &str, v: Option<Value>) {
        let mut k = self.held();
        match &v {
            Some(v) => drop(k.all.insert(key.into(), v.clone())),
            None => drop(k.all.shift_remove(key)),
        }
        k.owed.insert(key.into(), v);
        let said = self.write(&mut k);
        drop(k);
        self.tell(said.unwrap_or_else(Some));
    }
    /// What could not be saved yet is tried once more: for the end.
    pub fn flush(&self) {
        let mut k = self.held();
        if !k.owed.is_empty() {
            let said = self.write(&mut k);
            drop(k);
            self.tell(said.unwrap_or_else(Some));
        }
    }
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }
    /// As the file is now; a file that is gone, held or no JSON changes nothing.
    fn fresh(&self) -> MutexGuard<'_, Kept> {
        let mut k = self.held();
        let Some(p) = &self.path else { return k };
        let now = std::fs::metadata(p).ok().and_then(|m| Some((m.modified().ok()?, m.len())));
        if now.is_some() && now != k.seen {
            match read(p, Duration::ZERO) {
                Read::There(d) => (k.all, k.refused, k.seen) = (k.over(d), false, now),
                Read::Broken(_) => k.seen = now, // said when it was opened, or with the next change
                Read::Nothing | Read::Refused(_) => {}
            }
        }
        k
    }
    pub fn get(&self, key: &str) -> Option<Value> {
        self.fresh().all.get(key).cloned().filter(|v| !v.is_null())
    }
    pub fn set(&self, key: &str, v: impl Into<Value>) {
        self.change(key, Some(v.into()));
    }
    pub fn remove(&self, key: &str) {
        self.change(key, None);
    }
    pub fn yes(&self, key: &str, default: bool) -> bool {
        yes(self.get(key).as_ref(), default)
    }
    pub fn text(&self, key: &str, default: &str) -> String {
        self.get(key).filter(|v| truthy(Some(v))).map_or(default.into(), |v| str_of(&v))
    }
    /// A group of settings. Python kept each as JSON text; both forms are read.
    fn group(&self, key: &str) -> Option<Dict> {
        match self.get(key)? {
            Value::Object(o) => Some(o),
            Value::String(s) => serde_json::from_str(&s).ok(),
            _ => None,
        }
    }

    // ------------------------------------------------------------ camera
    /// What is kept for camera `index`; None when nothing is. Live Camera
    /// writes exposure, gain and auto exposure alone: those win.
    pub fn camera(&self, index: i64) -> Option<CameraSettings> {
        let key = |k: &str| format!("camera{index}/{k}");
        let whole = self.group(&key("settings"));
        let ms = self.get(&key("exposure_ms"));
        if self.get(&key("settings")).is_none() && ms.is_none() {
            return None;
        }
        let mut s = whole.map(|d| CameraSettings::from_dict(&d)).unwrap_or_default();
        if let Some(Ok(ms)) = ms.as_ref().map(float) {
            s.exposure_ms = ms;
            if let Ok(g) = self.get(&key("gain")).map_or(Ok(s.gain_db), |g| float(&g)) {
                s.gain_db = g;
                s.auto_exposure = self.get(&key("auto_exposure")).is_some_and(|v| str_of(&v).to_lowercase() == "true");
            }
        }
        Some(s)
    }
    pub fn save_camera(&self, index: i64, s: &CameraSettings) {
        let key = |k: &str| format!("camera{index}/{k}");
        self.set(&key("settings"), Value::Object(s.to_dict()));
        self.save_live(index, s.exposure_ms, s.gain_db, s.auto_exposure);
    }
    /// Live Camera's three.
    pub fn save_live(&self, index: i64, exposure_ms: f64, gain_db: f64, auto_exposure: bool) {
        let key = |k: &str| format!("camera{index}/{k}");
        self.set(&key("exposure_ms"), exposure_ms);
        self.set(&key("gain"), gain_db);
        self.set(&key("auto_exposure"), auto_exposure);
    }

    // ------------------------------------------------------------ results, barcode, XML, light
    pub fn results(&self) -> Dict {
        let saved = self.group("results/saving").unwrap_or_default();
        let mut out = merged(&result_defaults(), Some(&saved));
        if !saved.is_empty() && int_or(saved.get("format_v"), 0).unwrap_or(0) < 2 {
            // from before AVIF: PNG and JPEG 97 grew by gigabytes a day; once
            out.extend([("format".into(), json!("avif")), ("quality".into(), json!(55)), ("format_v".into(), json!(2))]);
        }
        out
    }
    pub fn save_results(&self, d: &Dict) {
        self.set("results/saving", Value::Object(d.clone()));
    }
    pub fn barcode(&self) -> Result<Dict, String> {
        barcode::migrate(merged(&barcode::defaults(), self.group("barcode/settings").as_ref()))
    }
    pub fn save_barcode(&self, d: &Dict) {
        self.set("barcode/settings", Value::Object(merged(&barcode::defaults(), Some(d))));
    }
    pub fn xml(&self) -> Result<Dict, String> {
        at_least_three_months(merged(&xml_report::defaults(), self.group("xml/settings").as_ref()))
    }
    pub fn save_xml(&self, d: &Dict) -> Result<(), String> {
        self.set("xml/settings", Value::Object(at_least_three_months(merged(&xml_report::defaults(), Some(d)))?));
        Ok(())
    }
    pub fn light(&self) -> Dict {
        merged(&vs_light::light::defaults(), self.group("light/settings").as_ref())
    }
    pub fn save_light(&self, d: &Dict) {
        self.set("light/settings", Value::Object(merged(&vs_light::light::defaults(), Some(d))));
    }

    // ------------------------------------------------------------ general
    /// "system" | "light" | "dark"
    pub fn theme(&self) -> String {
        self.text(THEME, "system")
    }
    /// The AI reference picture sets clearer levels and colour for the job.
    pub fn vivid(&self) -> bool {
        self.get(VIVID).is_none_or(|v| !matches!(str_of(&v).to_lowercase().as_str(), "0" | "false" | "no"))
    }
    pub fn training_size(&self) -> String {
        let v = self.text(TRAINING_SIZE, "small").replace("26-", "");
        if SIZES.contains(&v.as_str()) || v == "xlarge" { v } else { "small".into() }
    }

    // ------------------------------------------------------------ supervisor password
    pub fn has_password(&self) -> bool {
        truthy(self.get(PASSWORD).as_ref())
    }
    /// Kept as a salted hash, never as the password; empty removes it.
    pub fn set_password(&self, password: &str) {
        self.set(PASSWORD, if password.is_empty() { String::new() } else { hash_password(password, None) });
    }
    /// True with no password set.
    pub fn password_ok(&self, password: &str) -> bool {
        let kept = self.text(PASSWORD, "");
        kept.is_empty() || check_password(password, &kept)
    }

    // ------------------------------------------------------------ projects opened from elsewhere
    pub fn recent(&self) -> Vec<PathBuf> {
        let v = match self.get(RECENT) {
            Some(Value::String(s)) => vec![s],
            Some(Value::Array(a)) => a.iter().filter_map(Value::as_str).map(String::from).collect(),
            _ => vec![],
        };
        v.into_iter().map(PathBuf::from).filter(|p| is_project(p)).collect()
    }
    pub fn remember(&self, folder: &Path) {
        let folder = absolute(folder);
        let mut v = vec![folder.clone()];
        v.extend(self.recent().into_iter().filter(|p| !same_path(p, &folder)));
        v.truncate(RECENT_MAX);
        self.set(RECENT, v.iter().map(|p| p.to_string_lossy().into_owned()).collect::<Vec<_>>());
    }
}

fn at_least_three_months(mut d: Dict) -> Result<Dict, String> {
    let keep = int_or(d.get("keep_days"), xml_report::MIN_KEEP_DAYS)?.max(xml_report::MIN_KEEP_DAYS);
    d.insert("keep_days".into(), json!(keep));
    Ok(d)
}
pub fn result_defaults() -> Dict {
    use vs_engine::annotate::{DEFAULT_NG, DEFAULT_OK};
    let v = json!({"folder": "", "which": "all", "annotated": true, "original": false, "clean_good": true,
        "marked_good": false, "marked_ng": true, "format": "avif", "quality": 55, "format_v": 2, "per_day": true,
        "labels": true, "banner": true, "ok_colour": DEFAULT_OK, "ng_colour": DEFAULT_NG, "line_scale": 1.0,
        "ok_tags": false});
    match v {
        Value::Object(o) => o,
        _ => Map::new(),
    }
}

/// `os.path.abspath`: also without `.` and `..`.
pub fn absolute(p: &Path) -> PathBuf {
    use std::path::Component::*;
    let mut out = PathBuf::new();
    for c in std::path::absolute(p).unwrap_or_else(|_| p.into()).components() {
        match c {
            CurDir => {}
            ParentDir => {
                out.pop();
            }
            c => out.push(c),
        }
    }
    out
}
/// The same place, by the rules of this system's file names.
pub fn same_path(a: &Path, b: &Path) -> bool {
    let k = |p: &Path| {
        let s = absolute(p).to_string_lossy().into_owned();
        if cfg!(windows) { s.replace('/', "\\").to_lowercase() } else { s }
    };
    k(a) == k(b)
}
/// A folder with a job or a single model in it.
pub fn is_project(folder: &Path) -> bool {
    !folder.as_os_str().is_empty() && ["job.json", "project.json"].iter().any(|f| folder.join(f).is_file())
}
/// A project's own name, else its folder's.
pub fn project_name(folder: &Path) -> String {
    let own = folder.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned());
    let file = ["job.json", "project.json"].iter().map(|f| folder.join(f)).find(|p| p.is_file());
    let spec: Option<Value> = file.and_then(|p| std::fs::read(p).ok()).and_then(|b| vs_store::atomic::parse(&b).ok());
    let name = spec.map_or(String::new(), |s| str_or_empty(s.get("name")));
    if name.is_empty() { own } else { name }
}

const ROUNDS: u32 = 120_000;
/// `salt$digest`, as Python writes it.
pub fn hash_password(password: &str, salt: Option<&str>) -> String {
    let hex = |b: &[u8]| b.iter().map(|b| format!("{b:02x}")).collect::<String>();
    let salt = salt.map_or_else(|| {
        let mut b = [0u8; 8];
        // without the system's random numbers a password must not be set
        getrandom::fill(&mut b).expect("the system gives random numbers");
        hex(&b)
    }, String::from);
    let mut out = [0u8; 32];
    pbkdf2::pbkdf2_hmac::<Sha256>(password.as_bytes(), salt.as_bytes(), ROUNDS, &mut out);
    format!("{salt}${}", hex(&out))
}
pub fn check_password(password: &str, stored: &str) -> bool {
    let Some((salt, _)) = stored.split_once('$') else { return false };
    let mine = hash_password(password, Some(salt));
    // the same time whatever differs
    mine.len() == stored.len() && mine.bytes().zip(stored.bytes()).fold(0, |d, (a, b)| d | (a ^ b)) == 0
}

/// Python's values in the registry; window layouts are left out.
#[cfg(windows)]
fn python_values() -> Dict {
    use winreg::enums::{HKEY_CURRENT_USER, REG_DWORD, REG_MULTI_SZ, REG_QWORD, REG_SZ};
    use winreg::{types::FromRegValue, RegKey};
    fn walk(k: &RegKey, at: &str, out: &mut Dict) {
        for (name, v) in k.enum_values().flatten() {
            let got = match v.vtype {
                REG_SZ => String::from_reg_value(&v).ok().filter(|s| !s.starts_with("@ByteArray") && !s.starts_with("@Variant")).map(Value::from),
                REG_MULTI_SZ => Vec::<String>::from_reg_value(&v).ok().map(Value::from),
                REG_DWORD => u32::from_reg_value(&v).ok().map(|n| Value::from(n as i32)),
                REG_QWORD => u64::from_reg_value(&v).ok().map(|n| Value::from(n as i64)),
                _ => None,
            };
            if let Some(v) = got {
                out.insert(format!("{at}{name}"), v);
            }
        }
        for sub in k.enum_keys().flatten() {
            if let Ok(s) = k.open_subkey(&sub) {
                walk(&s, &format!("{at}{sub}/"), out);
            }
        }
    }
    let mut out = Dict::new();
    if let Ok(k) = RegKey::predef(HKEY_CURRENT_USER).open_subkey("Software\\VisionStation\\QuickBuild") {
        walk(&k, "", &mut out);
    }
    out
}
#[cfg(not(windows))]
fn python_values() -> Dict {
    Dict::new()
}
