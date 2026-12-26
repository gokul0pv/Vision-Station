//! Applications and jobs made, renamed, removed, exported; operator mode; history.
use super::*;
use crate::recipe::{starter_tools, tools_of};
use crate::settings::ADVANCED_TRAINING;
use crate::source::{name_of, os_error};
use crate::view::HistoryJob;
use crate::words::{fmt_ms, fmt_value};
use vs_engine::imio;
use vs_package::Export;
use vs_store::job::{Job, REMOVE_WAIT};
use vs_store::result_images::alnum;

impl Controller {
    /// The first picture from a file: errors have been said.
    pub fn first_picture_file(&self, title: &str, path: &Path) -> Option<FirstPicture> {
        let Some(image) = crate::source::load(path) else {
            self.s.with(|c| c.warn(title, format!("Could not read {} as an image.", name_of(path))));
            return None;
        };
        let level = imio::read_info(path).get("light_level").and_then(|v| int_or(Some(v), 0).ok());
        let extra = level.map(|n| ("light_level".to_string(), json!(n))).into_iter().collect();
        Some(FirstPicture { image, extra, message: String::new() })
    }
    /// A new application with a first job, opened. It is made first, as in
    /// Python: the questions are those of `open_application`, and Cancel leaves
    /// it made but not opened.
    pub fn new_application(&self, name: &str, first: &FirstPicture, said: &Said) -> Asked<Option<String>> {
        let name = strip(name);
        if name.is_empty() {
            return Ok(None);
        }
        let from = format!("new {name} {:p}", first.image.row::<u8>(0).as_ptr());
        self.s.with(|c| {
            let app = match c.made_before(&from, said) {
                Some(app) => app,
                None => match c.make_application(name, first) {
                    Ok(app) => app,
                    Err(e) => {
                        c.warn("New application", e);
                        return Ok(None);
                    }
                },
            };
            c.open_made(from, &app, said)?;
            c.said_with(first);
            Ok(Some(app))
        })
    }
    /// Unsaved edits and an open board, asked about before a long dialog.
    pub fn may_leave(&self, said: &Said) -> Asked<bool> {
        self.s.with(|c| c.may_leave(said))
    }
    /// Whether a job of this name (None: not known yet) can be added now;
    /// says why not. Asks about unsaved edits; `add_job` about an open board.
    pub fn may_add_job(&self, name: Option<&str>, said: &Said) -> Asked<bool> {
        self.s.with(|c| c.may_add_job(name, said))
    }
    /// The new job's id. As with `new_application` it is made first: the board
    /// is asked about after, and No leaves the job made but not shown.
    pub fn add_job(&self, name: &str, first: &FirstPicture, said: &Said) -> Asked<Option<String>> {
        let from = format!("add {} {:p}", strip(name), first.image.row::<u8>(0).as_ptr());
        self.s.with(|c| {
            let pid = match c.made_before(&from, said) {
                Some(pid) => pid,
                None => {
                    if !c.may_add_job(Some(name), said)? {
                        return Ok(None);
                    }
                    let (Some(app), Some(folder)) = (c.st.app.clone(), c.st.folder()) else { return Ok(None) };
                    let side = match c.make_job(&folder, None, strip(name), first) {
                        Ok(s) => s,
                        Err(e) => {
                            c.warn("Add job", format!("{} could not be added:\n{e}", strip(name)));
                            return Ok(None);
                        }
                    };
                    c.clear_drafts();
                    c.dirty.clear();
                    format!("{app}/{side}")
                }
            };
            c.open_made(from, &pid, said)?;
            c.said_with(first);
            Ok(Some(pid))
        })
    }
    /// Asks for the name (`Q::Name`) when it is not in `said`.
    pub fn rename_job(&self, pid: &str, said: &Said) -> Asked<bool> {
        self.s.with(|c| {
            if c.st.job(pid).is_none() || c.locked_out() {
                return Ok(false);
            }
            let old = c.st.name(pid);
            let name = said.text_of(Q::Name).ok_or_else(|| ask_name("Rename job", "New name for this job:", &old))?;
            let name = strip(&name);
            if name.is_empty() || (pid.contains('/') && c.name_taken(name, "Rename job", Some(pid))) {
                return Ok(false);
            }
            match pid.split_once('/') {
                // a single model: its recipe's name, and the project's too
                None if !c.rename_project(name) => return Ok(false),
                None => {}
                Some((_, side)) => {
                    let folder = c.st.folder().unwrap_or_default();
                    if let Err(e) = Job::load(&folder).and_then(|mut j| j.rename_side(side, name)) {
                        c.not_renamed("Rename job", &old, os_error(&e, &folder.join("job.json")));
                        return Ok(false);
                    }
                }
            }
            if let Some(j) = c.st.job_mut(pid) {
                j.name = name.into();
            }
            c.new_tiles();
            c.errors.clear();
            c.tell(Event::JobChanged { pid: pid.into() });
            c.say(format!("Job renamed to {name}"), 5000);
            Ok(true)
        })
    }
    /// The project's name as the window and Open project show it; its folder
    /// keeps its own: packages, results and the line refer to it.
    pub fn rename_project(&self, said: &Said) -> Asked<bool> {
        self.s.with(|c| {
            if c.st.app.is_none() || c.locked_out() {
                return Ok(false);
            }
            let name = said.text_of(Q::Name).ok_or_else(|| ask_name("Rename project", "New name for this project:", &c.app_name))?;
            Ok(!strip(&name).is_empty() && c.rename_project(strip(&name)))
        })
    }
    /// Every question first; the folder is kept under removed/. Waits for a
    /// running inspection: call it from a thread of its own. Every editor is
    /// closed on the way: open again those of the other jobs.
    pub fn remove_job(&self, pid: &str, said: &Said) -> Asked<bool> {
        let Some(mine) = self.s.with(|c| c.may_remove(pid, said))? else { return Ok(false) };
        self.wait(Duration::from_secs(30));
        Ok(self.s.with(|c| c.remove_job(pid, mine)))
    }
    /// Asks about unsaved edits: the package is built from the files on disk.
    pub fn export_package(&self, path: &Path, training: bool, said: &Said) -> Asked<bool> {
        let folder = self.s.with(|c| Ok(if c.settle_edits(said, true)? { c.st.folder() } else { None }))?;
        let Some(folder) = folder else { return Ok(false) };
        let made = vs_package::export_package(&folder, path, Export { training, ..Default::default() });
        Ok(self.s.with(|c| match made {
            Ok(m) => {
                let kb = std::fs::metadata(path).map_or(0, |m| m.len() / 1024);
                c.say(format!("Exported {} - {} job(s), {kb} kB", name_of(path), m["jobs"].as_array().map_or(0, Vec::len)), 6000);
                true
            }
            Err(e) => {
                c.warn("Export package", e.msg);
                false
            }
        }))
    }
    /// The application's id, as `new_application`.
    pub fn import_package(&self, path: &Path, said: &Said) -> Asked<Option<String>> {
        let from = format!("import {}", path.display());
        let before = self.s.with(|c| c.made_before(&from, said));
        let got = before.map_or_else(|| vs_package::import_package(path, &self.root()), Ok);
        self.s.with(|c| match got {
            Ok(app) => {
                c.st.left_names.clear();
                c.open_made(from, &app, said)?;
                Ok(Some(app))
            }
            Err(e) => {
                c.warn("Import package", e.msg);
                Ok(None)
            }
        })
    }
    /// {"folder", "show", "only_failures"}: where an exported package's run puts its results.
    pub fn result_output(&self) -> Dict {
        output_of(&self.s.read(|c| c.app_spec()).unwrap_or_default())
    }
    pub fn set_result_output(&self, folder: &str, show: bool, only_failures: bool) -> Result<(), String> {
        self.s.with(|c| {
            let mut o = output_of(&c.app_spec()?);
            o.extend([("folder".into(), json!(folder)), ("show".into(), json!(show)), ("only_failures".into(), json!(only_failures))]);
            c.write_app("output", Value::Object(o))
        })
    }

    // -------------------------------------------------------- operator mode
    /// Asks about unsaved edits and the operator's name.
    pub fn enter_operator_mode(&self, said: &Said) -> Asked<bool> {
        self.s.with(|c| {
            if !c.settle_edits(said, true)? {
                return Ok(false);
            }
            // as Python: the edits are saved or gone by now, name or not
            let who = said.text_of(Q::Name).ok_or_else(|| ask_name("Operator Mode", "Operator name:", ""))?;
            c.tell(Event::CloseEditors { pids: None });
            c.st.operator = strip(&who).into();
            c.operator_mode = true;
            c.say("Operator Mode - running only; editing is locked", 6000);
            Ok(true)
        })
    }
    /// Asks for the supervisor password when there is one.
    pub fn exit_operator_mode(&self, said: &Said) -> Asked<bool> {
        if self.set.has_password() {
            let kind = AskKind::Text { value: String::new(), secret: true };
            let word = said.text_of(Q::Password).ok_or_else(|| Ask::new(Q::Password, kind, "Leave Operator Mode", "Supervisor password:"))?;
            if !self.set.password_ok(&word) {
                self.s.with(|c| c.warn("Leave Operator Mode", "That password is not right."));
                return Ok(false);
            }
        }
        self.s.with(|c| {
            c.operator_mode = false;
            c.st.operator.clear();
        });
        Ok(true)
    }
    /// True, having said so, when editing is locked.
    pub fn locked_out(&self) -> bool {
        self.s.with(|c| c.locked_out())
    }

    // -------------------------------------------------------- posted items, history, pictures
    pub fn posted(&self) -> Vec<String> {
        self.s.read(|c| c.st.posted.clone())
    }
    /// What the last runs gave that can be shown: (job, [(check, values)]).
    pub fn postable(&self) -> Vec<(String, Vec<(String, Vec<Postable>)>)> {
        self.s.read(|c| c.st.jobs.iter().map(|j| {
            let last = j.last.as_ref().map_or(&[][..], |r| r.tools());
            (j.name.clone(), Postable::of(&j.pid, tools_of(&j.spec), last, &c.st.posted))
        }).collect())
    }
    /// Shown as columns of the results queue; kept with the application.
    pub fn set_posted(&self, mut items: Vec<String>) -> Result<(), String> {
        items.sort();
        self.s.with(|c| {
            c.write_app("posted", json!(items))?;
            c.st.posted = items;
            Ok(())
        })
    }
    /// From the results logs, for so many hours back (None: everything). Reads
    /// a database: not on the window's thread when the log is long.
    pub fn history(&self, hours: Option<f64>) -> History {
        let logs = self.logs();
        for l in &logs {
            l.2.flush(Duration::from_secs(5));
        }
        let mut out = History::default();
        for (pid, name, log) in logs {
            match log.summary(now(), hours) {
                Ok(s) => {
                    let (total, passed) = (s["total"].as_i64().unwrap_or(0), s["passed"].as_i64().unwrap_or(0));
                    let or = |t: String| if total > 0 { t } else { "-".into() };
                    out.jobs.push(HistoryJob { name: name.clone(), total, passed, yield_text: or(format!("{:.1}%", s["yield_pct"].as_f64().unwrap_or(0.0))),
                                               cycle: or(fmt_ms(s["avg_ms"].as_f64().unwrap_or(0.0))) });
                }
                Err(e) => eprintln!("[results] {pid}: {e}"),
            }
            for p in log.pareto(now(), hours, 12).unwrap_or_default() {
                out.failing.push((name.clone(), self.s.read(|c| c.check_name(&pid, text(&p, "tool_id"))), p["count"].as_i64().unwrap_or(0)));
            }
        }
        out.failing.sort_by_key(|r| -r.2);
        out
    }
    /// One CSV per job.
    pub fn export_history(&self, folder: &Path, hours: Option<f64>) -> Result<Vec<PathBuf>, String> {
        std::fs::create_dir_all(folder).map_err(|e| os_error(&e, folder))?;
        let mut out = vec![];
        for (_, name, log) in self.logs() {
            log.flush(Duration::from_secs(5));
            let safe: String = name.chars().map(|c| if alnum(c) || c == '-' || c == '_' { c } else { '_' }).collect();
            let path = folder.join(format!("{safe}_history.csv"));
            log.export_csv(&path, now(), hours)?;
            out.push(path);
        }
        if !out.is_empty() {
            self.status(&format!("Exported {} file(s) to {}", out.len(), folder.display()), 8000);
        }
        Ok(out)
    }
    /// Every job's results log: id, name, log.
    #[allow(clippy::type_complexity)]
    pub fn logs(&self) -> Vec<(String, String, Arc<vs_store::results::ResultStore>)> {
        self.s.read(|c| c.st.jobs.iter().filter_map(|j| Some((j.pid.clone(), j.name.clone(), j.log.clone()?))).collect())
    }
    /// Every saved result picture, for Find picture.
    pub fn pictures(&self) -> Arc<PictureIndex> {
        self.s.read(|c| c.st.pictures.clone())
    }
    pub fn picture_folders(&self) -> Vec<PathBuf> {
        self.s.read(|c| c.st.picture_folders())
    }
}
/// A value that can be shown in the results queue.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Postable {
    /// "<job id>/<check>.<value>"
    pub item: String,
    pub name: String,
    pub value: String,
    pub posted: bool,
}
impl Postable {
    /// The checks of one job with a result, and the numbers in it.
    pub fn of(pid: &str, tools: &[Value], last: &[Value], posted: &[String]) -> Vec<(String, Vec<Postable>)> {
        tools.iter().filter_map(|t| {
            let id = text(t, "id");
            let r = last.iter().rev().find(|r| text(r, "tool_id") == id)?;
            let one = |k: &str, v: &Value| {
                let item = format!("{pid}/{id}.{k}");
                Postable { posted: posted.contains(&item), item, name: k.into(), value: fmt_value(v) }
            };
            let values = r.get("values").and_then(Value::as_object).into_iter().flatten().filter(|(_, v)| v.is_number()).map(|(k, v)| one(k, v));
            Some((id.to_string(), std::iter::once(one("score", &r["score"])).chain(values).collect()))
        }).collect()
    }
}
fn ask_name(title: &str, what: &str, now: &str) -> Ask {
    Ask::new(Q::Name, AskKind::Text { value: now.into(), secret: false }, title, what)
}

impl Core {
    pub(super) fn may_leave(&mut self, said: &Said) -> Asked<bool> {
        if self.dirty.is_empty() || said.get(Q::Unsaved).is_some() {
            self.settle_board(said, "Open application", "Open another application and drop it?")?;
        }
        self.settle_edits(said, false)
    }
    fn may_add_job(&mut self, name: Option<&str>, said: &Said) -> Asked<bool> {
        if self.locked_out() {
            return Ok(false);
        }
        if !self.st.is_job_app() {
            self.inform("Add job", "This application is a single model. Use File > New Application for a multi-job application.");
            return Ok(false);
        }
        if !self.settle_edits(said, false)? {
            return Ok(false);
        }
        Ok(name.is_none_or(|n| !strip(n).is_empty() && !self.name_taken(n, "Add job", None)))
    }
    /// Another job already has this name, in any letter case: said, and true.
    fn name_taken(&mut self, name: &str, title: &str, but: Option<&str>) -> bool {
        let key = |s: &str| strip(s).to_lowercase();
        let other = self.st.jobs.iter().find(|j| Some(&*j.pid) != but && key(&j.name) == key(name)).map(|j| j.name.clone());
        if let Some(o) = &other {
            self.inform(title, format!("This project already has a job called {o}.\nChoose another name."));
        }
        other.is_some()
    }
    /// The one an answer to its question belongs to.
    fn made_before(&mut self, from: &str, said: &Said) -> Option<String> {
        self.made.take().filter(|m| m.0 == from && *said != Said::nothing()).map(|m| m.1)
    }
    /// `made`: an application, or a job of one.
    fn open_made(&mut self, from: String, made: &str, said: &Said) -> Asked<bool> {
        let app = made.split('/').next().unwrap_or(made);
        let opened = self.open_application(app, said);
        if opened.is_err() {
            self.made = Some((from, made.into()));
        }
        opened
    }
    fn make_application(&mut self, name: &str, first: &FirstPicture) -> Result<String, String> {
        let base: String = name.to_lowercase().chars().map(|c| if alnum(c) { c } else { '_' }).collect();
        let base = Some(base.trim_matches('_')).filter(|b| !b.is_empty()).unwrap_or("app");
        let root = &self.st.store.root;
        let app = std::iter::once(base.to_string()).chain((2..).map(|n| format!("{base}_{n}"))).find(|a| !root.join(a).exists()).expect("numbers do not end");
        let folder = root.join(&app);
        self.st.left_names.clear();
        Job::create(&folder, name).map_err(|e| os_error(&e, &folder))?;
        if let Err(e) = self.make_job(&folder, Some("job_1"), "Job 1", first) {
            let _ = std::fs::remove_dir_all(&folder); // made just above
            return Err(e);
        }
        Ok(app)
    }
    /// A job of an application's folder made from a picture of a good part.
    /// One that cannot be finished leaves nothing, unlike in Python.
    fn make_job(&self, folder: &Path, side: Option<&str>, name: &str, first: &FirstPicture) -> Result<String, String> {
        let mut j = Job::load(folder).map_err(|e| os_error(&e, folder))?;
        let side = side.map_or_else(|| j.unique_side_id(name), String::from);
        let at = j.side_folder(&side);
        let new = !at.exists();
        let made = self.fill_job(&mut j, &side, name, first, &at);
        if made.is_err() && new {
            let _ = std::fs::remove_dir_all(&at);
        }
        made.map(|()| side)
    }
    fn fill_job(&self, j: &mut Job, side: &str, name: &str, first: &FirstPicture, at: &Path) -> Result<(), String> {
        std::fs::create_dir_all(at).map_err(|e| os_error(&e, at))?;
        if !imio::imwrite(&at.join("reference.png"), &first.image, &[], None) {
            return Err(format!("could not write the reference image in {}", at.display()));
        }
        let mut extra = first.extra.clone();
        if self.set.yes(ADVANCED_TRAINING, false) {
            extra.insert("advanced".into(), json!({"requested": true, "trained": false}));
        }
        // where its pictures come from is in the recipe before the job is
        // listed (Python: after, and a full disk makes a job that always passes)
        j.add_side_with(side, name, &starter_tools(&first.image), &extra).map_err(|e| os_error(&e, at))
    }
    fn said_with(&mut self, first: &FirstPicture) {
        if !first.message.is_empty() {
            self.say(first.message.clone(), 15000);
        }
    }
    fn not_renamed(&mut self, title: &str, name: &str, why: String) {
        self.warn(title, format!("{name} was not renamed:\n{why}\n\nNothing was changed."));
    }
    fn rename_project(&mut self, name: &str) -> bool {
        let Some(path) = self.st.app_file() else { return false };
        let done = crate::station::read_app(&path).and_then(|mut spec| {
            spec.insert("name".into(), json!(name));
            vs_store::atomic::write_json(&path, &Value::Object(spec), Some(2)).map_err(|e| os_error(&e, &path))
        });
        if let Err(why) = done {
            let old = self.app_name.clone();
            self.not_renamed("Rename project", &old, why);
            return false;
        }
        if !self.st.is_job_app() {
            if let Some(j) = self.st.jobs.first_mut() {
                Arc::make_mut(&mut j.spec).insert("name".into(), json!(name)); // the row keeps its name until it is opened again
                let _ = self.st.store.reload(&j.pid); // the list of applications has the new one
            }
        }
        self.app_name = name.into();
        self.say(format!("Project renamed to {name}"), 5000);
        true
    }
    /// The questions of `remove_job`; whether the job had unsaved edits, which
    /// go with it. None: not to be removed.
    fn may_remove(&mut self, pid: &str, said: &Said) -> Asked<Option<bool>> {
        if self.locked_out() || self.st.job(pid).is_none() || !pid.contains('/') || !self.st.is_job_app() {
            return Ok(None);
        }
        let name = self.st.name(pid);
        if self.st.jobs.len() <= 1 {
            self.inform("Remove job", format!("{name} is the only job of this project. A project keeps at least one job."));
            return Ok(None);
        }
        if said.get(Q::Sure) != Some(&Answer::Yes) {
            return Err(Ask::new(Q::Sure, AskKind::YesNo, "Remove job",
                                format!("Remove {name} from the application?\n\nIts folder is kept under removed/ and can be moved back.")));
        }
        self.settle_board(said, "Remove job", &format!("Remove {name} and drop the board?"))?;
        // the others' unsaved edits are asked about
        let mine = self.dirty.remove(pid);
        let go = self.settle_edits(said, false);
        if mine && !matches!(go, Ok(true)) {
            self.dirty.insert(pid.into());
        }
        if !go? {
            return Ok(None);
        }
        self.st.stop();
        Ok(Some(mine))
    }
    fn remove_job(&mut self, pid: &str, mine: bool) -> bool {
        let (Some(app), Some(folder)) = (self.st.app.clone(), self.st.folder()) else { return false };
        let name = self.st.name(pid);
        // Windows will not move a folder holding an open file: its log
        if let Some(j) = self.st.job_mut(pid) {
            if let Some(l) = j.log.take() {
                l.flush(Duration::from_secs(4));
            }
            j.source.stop_camera();
        }
        self.tell(Event::CloseEditors { pids: Some(vec![pid.into()]) });
        let side = pid.split_once('/').map_or(pid, |p| p.1);
        let moved = Job::load(&folder).and_then(|mut j| j.remove_side(side, now(), REMOVE_WAIT));
        if let Err(e) = &moved {
            self.st.open_logs(); // nothing changed: logged on
            if mine {
                self.dirty.insert(pid.into());
            }
            self.warn("Remove job", format!("{name} was not removed: the project's job.json could not be written.\n\n{}\n\nNothing was changed.",
                                            os_error(e, &folder)));
            return false;
        }
        self.clear_draft(pid);
        self.open(&app);
        if matches!(moved, Ok(false)) {
            self.say(format!("{name} removed. Another program is using its folder: it is moved to removed/ when the project is opened again."), 12000);
        }
        true
    }
}
/// Where an exported package's run puts its results, as the application says.
fn output_of(app: &Dict) -> Dict {
    app.get("output").and_then(Value::as_object).filter(|o| !o.is_empty()).cloned().unwrap_or_else(|| {
        Dict::from_iter([("folder".to_string(), json!("results")), ("show".to_string(), json!(true)), ("only_failures".to_string(), json!(false))])
    })
}
