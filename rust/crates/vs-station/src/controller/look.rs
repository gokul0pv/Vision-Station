//! The view: everything shown, worked out again after every command.
use super::*;
use crate::view::*;
use crate::words::{fmt_ms, fmt_value, friendly, lowest_first, reason_rows, short_name, Reason};
use crate::{recipe, words};
use vs_light::State;

impl Core {
    pub(crate) fn look(&mut self) -> View {
        self.look_queue();
        let (banner, failed, failed_title) = self.banner();
        let (line, line_tone) = self.line_text.clone();
        let mut title = if self.st.app.is_some() { format!("{} - Vision Station", self.app_name) } else { "Vision Station".into() };
        if self.operator_mode {
            let who = &self.st.operator;
            title += &format!("   [Operator: {}]", if who.is_empty() { "unnamed" } else { who });
        }
        let warming = self.st.warming();
        View {
            title, app: self.st.app.clone(), app_name: self.app_name.clone(), is_job_app: self.st.is_job_app(),
            jobs: self.st.jobs.iter().map(|j| self.row(j)).collect(), banner, failed, failed_title, counts: self.counts(),
            queue: self.queue.clone(), board: self.board(), barcode: self.barcode(), xml: self.xml.clone(), line, line_tone,
            running: self.st.running, continuous: self.st.continuous, parallel: self.st.parallel, warming,
            engine: if warming { "Starting engines...".into() } else { "Engines ready".into() },
            teach_mode: self.teach_mode, operator_mode: self.operator_mode, operator: self.st.operator.clone(), dirty: !self.dirty.is_empty(),
            devices: self.devices(),
        }
    }
    fn row(&self, j: &crate::station::Job) -> JobRow {
        let dirty = self.dirty.contains(&j.pid);
        let last = j.last.as_deref();
        let result = last.map_or("", |r| if r.passed() { "Accept" } else { "Reject" });
        let mut tip = format!("{}{}", j.name, if dirty { "  (unsaved changes)" } else { "" });
        if let Some(r) = last {
            tip += &format!("\nLast run: {result}, {}", fmt_ms(r.total_ms()));
        }
        tip += "\nDouble-click to open the Job Editor";
        let steps = self.steps.get(&j.pid);
        JobRow {
            pid: j.pid.clone(), name: j.name.clone(), dirty, result, tone: last.map_or(Tone::Idle, |r| Tone::of(r.text("verdict"))),
            cycle: last.map_or(String::new(), |r| fmt_ms(r.total_ms())), tip, tile: self.tiles.get(&j.pid).cloned().unwrap_or_default(),
            undo: steps.filter(|s| s.can_undo()).map(|s| s.undo_label().into()),
            redo: steps.filter(|s| s.can_redo()).map(|s| s.redo_label().into()),
            uses_camera: j.source.uses_camera(),
            tags_only_failures: recipe::tags_only_failures(last.map_or(recipe::tools_of(&j.spec).len(), |r| r.tools().len()), &self.st.writer.cfg()),
        }
    }
    fn counts(&self) -> Counts {
        let (a, r) = (self.st.accept, self.st.reject);
        let all = a + r;
        let y = (all > 0).then(|| 100.0 * a as f64 / all as f64);
        let yield_text = y.map_or("-".into(), |y| format!("{y:.1}%"));
        Counts {
            accept: a, reject: r, line: format!("Accept {a}    Reject {r}    Total {all}    Yield {yield_text}"), yield_text,
            yield_tone: y.and_then(|y| if y >= 99.0 { Some(Tone::Pass) } else if y < 90.0 { Some(Tone::Fail) } else { None }),
            cycle: self.cycle_ms.filter(|_| all > 0).map_or("-".into(), fmt_ms),
        }
    }
    /// The verdict in words: every job's last result, and any job that could
    /// not be inspected.
    fn banner(&self) -> (Banner, Vec<Reason>, String) {
        let plain = |word: &str, text: &str, sub: String| Banner { word: word.into(), text: text.into(), sub, ..Default::default() };
        let jobs = &self.st.jobs;
        let nothing = (vec![], String::new());
        if jobs.is_empty() {
            return (plain("READY", "Open or start a project to begin.", String::new()), nothing.0, nothing.1);
        }
        let c = self.cycle.as_ref().or(self.last_cycle.as_ref()).filter(|_| self.st.barcode.enabled());
        // one board at a time: only this board's pictures count, not the last
        // board's on jobs not taken yet
        let result = |j: &crate::station::Job| match c {
            Some(c) => c.result(&j.pid).cloned(),
            None => j.last.as_ref().map(|r| (*r.json).clone()),
        };
        let results: Vec<_> = jobs.iter().map(|j| (j, result(j))).collect();
        if let Some((c, cur)) = c.filter(|c| !c.done()).and_then(|c| Some((c, c.current()?))) {
            let mut rows: Vec<Reason> = results.iter().filter_map(|(j, r)| Some((j, r.as_ref().filter(|r| r["verdict"] != "PASS")?)))
                .flat_map(|(j, r)| reason_rows(&j.name, r, recipe::tools_of(&j.spec))).collect();
            lowest_first(&mut rows);
            let say = match &c.capturing {
                Some(p) => format!("Board {}: taking {}...", or_none(&c.code), c.name_of(p)),
                None => format!("Board {}: place it for {} and press Capture.", or_none(&c.code), cur.name),
            };
            let mut b = plain(&format!("JOB {} OF {}", c.index() + 1, c.total()), &say, format!("{} of {} pictures taken", c.taken(), c.total()));
            b.tone = if rows.is_empty() { Tone::Idle } else { Tone::Fail };
            let title = if rows.is_empty() { String::new() } else { rows.len().to_string() };
            return (b, rows, title);
        }
        if results.iter().all(|r| r.1.is_none()) && self.errors.is_empty() {
            let say = "Press Run (F5) to inspect one part, or Continuous (F6) to inspect every part as it comes.";
            return (plain("READY", say, format!("{} job{}", jobs.len(), if jobs.len() == 1 { "" } else { "s" })), nothing.0, nothing.1);
        }
        let (mut tone, mut lines, mut rows, mut total, mut checks) = (Tone::Pass, vec![], vec![], 0.0, 0);
        let mut failed: Vec<&str> = vec![];
        let many = jobs.len() > 1;
        for (j, r) in &results {
            if let Some(e) = self.errors.get(&j.pid) {
                tone = if tone == Tone::Fail { Tone::Fail } else { Tone::Warn };
                let say = friendly(&json!({"status": "error", "message": e}));
                lines.push(if many { format!("{} - {say}", j.name) } else { say });
                continue;
            }
            let Some(r) = r else { continue };
            total += r["total_ms"].as_f64().unwrap_or(0.0);
            checks += r["tools"].as_array().map_or(0, Vec::len);
            if r["verdict"] != "PASS" {
                tone = Tone::Fail;
                failed.push(&j.name);
                let mut got = reason_rows(&j.name, r, recipe::tools_of(&j.spec));
                let ng = str_or_empty(r.get("barcode_ng"));
                if got.is_empty() && !ng.is_empty() {
                    got = vec![Reason { job: j.name.clone(), check: "Barcode".into(), value: ng, limit: String::new() }];
                }
                rows.extend(got);
            }
        }
        let n = rows.len();
        let one = failed.first().filter(|_| failed.len() == 1);
        let (word, sub) = match tone {
            Tone::Pass => ("ACCEPT", format!("{}{checks} checks passed", if many { format!("{} jobs · ", jobs.len()) } else { String::new() })),
            Tone::Fail => ("REJECT", format!("{}{n} of {checks} checks failed", one.map_or(String::new(), |j| format!("{j} · ")))),
            _ => ("NOT INSPECTED", "not inspected".into()),
        };
        lines.truncate(3);
        lowest_first(&mut rows);
        let title = one.map_or(if n > 0 { n.to_string() } else { String::new() }, |j| format!("{j} · {n}"));
        (Banner { tone, word: word.into(), text: lines.join("\n"), sub, cycle_ms: Some(total) }, rows, title)
    }

    fn look_queue(&mut self) {
        type Rows = std::collections::VecDeque<Arc<crate::station::Entry>>;
        let codes = |q: &Rows| self.st.barcode.enabled() || q.iter().any(|e| !text(&e.result, "barcode").is_empty());
        let (codes, in_failures) = (codes(&self.st.queue), codes(&self.st.failures));
        let advanced = self.advanced();
        let (job, failed) = if advanced { ("Job", "Failed tools") } else { ("Inspection", "Failed checks") };
        let heads = |codes: bool| -> Vec<String> {
            let some = ["Time", job, "Result", "Cycle", failed].into_iter().chain(codes.then_some("Barcode")).map(String::from);
            some.chain(self.st.posted.iter().map(|p| self.posted_label(p))).collect()
        };
        let (heads, failure_heads) = (heads(codes), heads(in_failures));
        // names of jobs and checks may change with every edit
        let mut key = [&heads[..], &failure_heads].concat();
        for j in &self.st.jobs {
            key.push(j.name.clone());
            key.push(format!("{:p}", Arc::as_ptr(&j.spec)));
        }
        let key = (self.st.queue_no, key);
        if self.queue_seen.as_ref() == Some(&key) {
            return;
        }
        let rows = |q: &Rows, codes: bool| Arc::new(q.iter().rev().map(|e| {
            let failed = self.failed_in(&e.pid, &e.result);
            let passed = e.result["verdict"] == "PASS";
            let mut cells = vec![e.time.clone(), self.st.name(&e.pid), if passed { "Accept" } else { "Reject" }.into(),
                                 fmt_ms(e.result["total_ms"].as_f64().unwrap_or(0.0)), failed.join(", ")];
            if codes {
                cells.push(text(&e.result, "barcode").into());
            }
            cells.extend(self.st.posted.iter().map(|p| match e.posted.iter().find(|x| x.0 == *p) {
                Some((_, v)) if !v.is_null() => fmt_value(v),
                _ => String::new(),
            }));
            QueueRow { key: e.key, pid: e.pid.clone(), passed, cells }
        }).collect::<Vec<_>>());
        self.queue = Queue {
            heads, failure_heads, posted: self.st.posted.clone(), all: rows(&self.st.queue, codes), failures: rows(&self.st.failures, in_failures),
        };
        self.queue_seen = Some(key);
    }
    /// 'app/side/tool.key' as 'Side name - tool.key'.
    pub(super) fn posted_label(&self, item: &str) -> String {
        let (owner, rest) = item.rsplit_once('/').unwrap_or(("", item));
        if self.st.jobs.len() > 1 { format!("{} - {rest}", self.st.name(owner)) } else { rest.into() }
    }
    /// A check's name as shown; its id when it is gone from the recipe, and in
    /// Advanced mode.
    pub(super) fn check_name(&self, pid: &str, tool: &str) -> String {
        self.st.job(pid).filter(|_| !self.advanced()).and_then(|j| words::find(recipe::tools_of(&j.spec), tool)).map_or(tool.into(), short_name)
    }

    fn board(&self) -> Option<Board> {
        if !self.panel {
            return None;
        }
        if let Some(label) = &self.cancelled {
            return Some(Board { title: format!("Board {label}"), next: format!("Board {label} cancelled  -  scan the next board"), ..Default::default() });
        }
        let c = self.cycle.as_ref().or(self.last_cycle.as_ref())?;
        let (n, k, open) = (c.total(), c.taken(), !c.done());
        let chips = c.jobs.iter().map(|j| Chip { name: j.name.clone(), state: c.state_of(&j.pid) }).collect();
        let at = format!("Job {} of {n}", c.index() + 1);
        let cur = c.current();
        let (tone, next) = if !open {
            if c.verdict() == "PASS" {
                (Tone::Pass, "ACCEPT  -  every job passed".into())
            } else {
                let bad: Vec<_> = c.jobs.iter().filter(|j| c.state_of(&j.pid) == "fail").map(|j| j.name.as_str()).collect();
                (Tone::Fail, format!("REJECT  -  rejected: {}", bad.join(", ")))
            }
        } else if let Some(p) = &c.capturing {
            (Tone::Idle, format!("{at}: {}  -  taking the picture and inspecting...", c.name_of(p)))
        } else {
            (Tone::Idle, format!("{at}: {}  -  place the board for this job, then Capture", cur.map_or("", |j| &j.name)))
        };
        let busy = self.st.running;
        Some(Board {
            title: format!("Board {}", c.label()), done: k, of: n, tone, next, spin: open, chips, open,
            count: if open { format!("Pictures {k} / {n}") } else {
                format!("Pictures {n} / {n}  -  {}", if c.code.is_some() { "scan the next board" } else { "Run for the next board" })
            },
            capture: cur.map_or("Capture".into(), |j| format!("Capture {}", j.name)), can_capture: open && !c.busy() && !busy,
            undo: if c.can_undo() { format!("Undo {}", c.jobs[c.index() - 1].name) } else { "Undo last job".into() },
            can_undo: c.can_undo() && !busy, can_cancel: open && !c.busy(),
        })
    }
    fn barcode(&self) -> Barcode {
        let g = &self.st.barcode;
        Barcode {
            visible: self.bar.camera || g.enabled(), enabled: g.enabled(), camera: self.bar.camera, field: self.bar.field.clone(),
            text: self.bar.text.clone(), tone: self.bar.tone, folder: self.bar.folder.clone(), at: self.scan_loop(),
            rule: format!("Rule: {}", barcode::describe(&g.cfg).unwrap_or_else(|e| e)),
        }
    }
    /// Read code, Take jobs, Result, Next board: where the loop is.
    fn scan_loop(&self) -> Loop {
        let g = &self.st.barcode;
        let auto = barcode::is_auto(&g.cfg);
        let held = self.scan.held_code();
        let base = Loop { stage: "off", held: held.clone(), auto, ..Default::default() };
        let at = |stage, step, text: String| Loop { stage, step, text, ..base.clone() };
        if !g.enabled() {
            return base;
        }
        if self.st.camera_reads_code(None) {
            return at("camera", None, "the camera reads each part's code".into());
        }
        if let Some(c) = self.open_cycle() {
            let how = match (c.current(), &c.capturing) {
                (_, cap) if c.busy() || self.st.running => format!("inspecting {}", cap.as_ref().map_or(String::new(), |p| self.st.name(p))),
                (Some(cur), _) if self.st.job(&cur.pid).is_some_and(|j| j.source.waiting()) => format!("waiting for {}'s picture in its folder", cur.name),
                (Some(cur), _) => format!("place it for {}, then Capture", cur.name),
                _ => String::new(),
            };
            return at("board", Some(1), format!("board {}: {} of {} taken - {}", or_none(&c.code), c.taken(), c.total(), strip(&how)));
        }
        if self.st.running || self.st.continuous {
            return at("busy", Some(2), "inspecting".into());
        }
        let button = barcode::on_button(&g.cfg);
        let at = |stage, step, text| Loop { button, ..at(stage, step, text) };
        match self.scan.state() {
            (State::Finding, t) => return at("finding", Some(0), format!("scanner: {t}...")),
            (State::Error, t) => return at("error", Some(0), format!("scanner: {t}")),
            _ => {}
        }
        if let Some(p) = &g.pending {
            return at("busy", Some(1), format!("{p} ready - press Run"));
        }
        let last = self.last_cycle.as_ref().map_or_else(|| g.last.as_ref().map(|l| l.0.clone()), |c| c.code.clone()).filter(|l| !l.is_empty())
            .map_or(String::new(), |l| format!(" (last: {l})"));
        if button {
            // nothing is read until Scan; Scan also takes the same board again
            let left = self.scan_until.map_or(0.0, |t| t.saturating_duration_since(Instant::now()).as_secs_f64());
            if left > 0.0 {
                return at("scanning", Some(0), format!("scanning - {} s left", ((left + 0.99) as i64).max(1)));
            }
            return Loop { can_scan: true, ..at("wait", Some(0), format!("put the board under the scanner and press Scan (F6){last}")) };
        }
        if let Some(h) = held.filter(|_| self.held_seen) {
            // the board just taken, or cancelled, is still under the reader
            let code = barcode::pick_code(&h, &g.cfg).ok().and_then(|p| p.0).unwrap_or(h);
            let done = self.last_cycle.as_ref().is_some_and(|c| c.code.as_ref() == Some(&code)) || !self.cycles_on();
            return Loop { can_read_again: true, ..at("held", Some(3), format!("{code} is {} - take the board away{}, or Read again to {}",
                if done { "done" } else { "cancelled" }, if auto { "" } else { " and scan the next one" }, if done { "inspect it again" } else { "start it again" })) };
        }
        at("wait", Some(0), format!("{}{last}", if auto { "reading - put the next board under the scanner" } else { "scan the next board's code" }))
    }
    /// Each camera the jobs use, the light and the scanner when they are on.
    fn devices(&self) -> Vec<Device> {
        let mut out = vec![];
        let used: Vec<_> = self.st.jobs.iter().map(|j| &j.source).filter(|s| s.uses_camera()).collect();
        let cams: BTreeSet<i64> = used.iter().map(|s| s.camera_index).collect();
        for i in &cams {
            let cam = used.iter().filter(|s| s.camera_index == *i).find_map(|s| s.camera.clone());
            let (open, err, model) = cam.map_or((false, String::new(), String::new()), |c| (c.backend().is_some(), c.last_error(), c.model()));
            let alive = used.iter().filter(|s| s.camera_index == *i).find_map(|s| s.camera.as_ref()).is_some_and(|c| c.is_alive());
            out.push(Device {
                key: format!("cam{i}"), icon: "image_source", label: if cams.len() == 1 { "Camera".into() } else { format!("Camera {}", i + 1) },
                state: if open && alive { "ok" } else if err.is_empty() { "idle" } else { "error" },
                detail: [err, if open { model } else { String::new() }, "Opens with the first part".into()].into_iter().find(|s| !s.is_empty()).unwrap_or_default(),
            });
        }
        let lt = &self.st.light;
        if lt.enabled() {
            let err = lt.error();
            out.push(Device {
                key: "light".into(), icon: "light", label: format!("Light{}", lt.sent_level().map_or(String::new(), |n| format!(" · {n}"))),
                state: if err.is_empty() { "ok" } else { "error" }, detail: if err.is_empty() { format!("Light controller on {}", lt.port()) } else { err },
            });
        }
        if self.st.barcode.enabled() {
            let (state, said) = self.scan.state();
            out.push(Device {
                key: "scanner".into(), icon: "barcode", label: format!("Scanner{}", self.scan.port().map_or(String::new(), |p| format!(" · {p}"))),
                state: match state {
                    State::Ok => "ok",
                    State::Error => "error",
                    _ => "idle",
                },
                detail: if said.is_empty() { "Barcode scanner".into() } else { said },
            });
        }
        out
    }
}
