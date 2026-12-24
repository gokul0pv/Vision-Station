//! Result logging and traceability, in the same `results.db` as the Python app.
//! Port of `core/results.py`: a queue and one writer thread, so logging never
//! slows an inspection; when the disk stalls the oldest waiting run is dropped.
use crate::result_images::day_folder;
use rusqlite::{params, params_from_iter, types::Value as Sql, Connection};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};
use vs_core::pyjson;
use vs_core::xml_report::{local, now};

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS runs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    run_uid     TEXT,
    ts          REAL    NOT NULL,
    iso         TEXT    NOT NULL,
    project     TEXT    NOT NULL,
    verdict     TEXT    NOT NULL,
    total_ms    REAL,
    source      TEXT,
    image_path  TEXT,
    operator    TEXT,
    barcode     TEXT
);
CREATE INDEX IF NOT EXISTS idx_runs_ts      ON runs(ts);
CREATE INDEX IF NOT EXISTS idx_runs_verdict ON runs(verdict);

CREATE TABLE IF NOT EXISTS tool_results (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id   INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    tool_id  TEXT    NOT NULL,
    type     TEXT,
    status   TEXT,
    score    REAL,
    ms       REAL,
    message  TEXT,
    values_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_tr_run    ON tool_results(run_id);
CREATE INDEX IF NOT EXISTS idx_tr_tool   ON tool_results(tool_id, status);
";

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Archive {
    None,
    Fail,
    All,
}

/// Writes the run's picture to the path; false when it could not.
pub type SavePicture = Box<dyn FnOnce(&Path) -> bool + Send>;

enum Item {
    Run { result: Value, picture: Option<SavePicture>, operator: String, saved: String },
    Remove(String),
}

#[derive(Default)]
struct Queue {
    items: VecDeque<Item>,
    writing: bool,
    stop: bool,
    dropped: usize,
    written: usize,
    failed: usize,
    archived: usize,
    last_error: String,
}

struct Shared {
    q: Mutex<Queue>,
    wake: Condvar,
    path: PathBuf,
    folder: PathBuf,
    images: PathBuf,
    project: String,
    max_archived: usize,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Queue> {
        self.q.lock().unwrap_or_else(PoisonError::into_inner)
    }
    fn connect(&self) -> rusqlite::Result<Connection> {
        let c = Connection::open(&self.path)?;
        c.busy_timeout(Duration::from_secs(5))?;
        // WAL lets the UI read while the writer is committing
        c.execute_batch("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;")?;
        Ok(c)
    }
}

pub struct ResultStore {
    s: Arc<Shared>,
    archive: Archive,
    depth: usize,
    writer: Option<std::thread::JoinHandle<()>>,
}

fn text(v: &Value, k: &str) -> String {
    v.get(k).and_then(Value::as_str).unwrap_or("").into()
}
fn num(v: &Value, k: &str) -> f64 {
    v.get(k).and_then(Value::as_f64).unwrap_or(0.0)
}

fn write_one(s: &Shared, c: &mut Connection, r: &Value, picture: Option<SavePicture>,
             operator: &str, saved: String) -> rusqlite::Result<bool> {
    let ts = Some(num(r, "timestamp")).filter(|t| *t != 0.0).unwrap_or_else(now);
    let dt = local(ts);
    let mut img = saved;
    let mut archived = false;
    if let Some(save) = picture {
        let dir = s.images.join(day_folder(ts));
        let id: String = text(r, "id").chars().take(8).collect();
        let verdict = r.get("verdict").and_then(Value::as_str).unwrap_or("NA");
        let ms = dt.timestamp_subsec_millis();
        let full = dir.join(format!("{}_{ms:03}_{verdict}_{id}.jpg", dt.format("%H%M%S")));
        if std::fs::create_dir_all(&dir).is_ok() && save(&full) {
            img = full.strip_prefix(&s.folder).unwrap_or(&full).to_string_lossy().into_owned();
            archived = true;
        }
    }
    let t = c.transaction()?;
    t.execute(
        "INSERT INTO runs (run_uid, ts, iso, project, verdict, total_ms, source,
         image_path, operator, barcode) VALUES (?,?,?,?,?,?,?,?,?,?)",
        params![text(r, "id"), ts, dt.format("%Y-%m-%dT%H:%M:%S").to_string(), s.project,
                text(r, "verdict"), num(r, "total_ms"), text(r, "source"), img, operator,
                text(r, "barcode")],
    )?;
    let rid = t.last_insert_rowid();
    for x in r.get("tools").and_then(Value::as_array).into_iter().flatten() {
        let values = pyjson::dumps(x.get("values").unwrap_or(&json!({})), None);
        t.execute(
            "INSERT INTO tool_results (run_id, tool_id, type, status, score, ms,
             message, values_json) VALUES (?,?,?,?,?,?,?,?)",
            params![rid, text(x, "tool_id"), text(x, "type"), text(x, "status"),
                    num(x, "score"), num(x, "ms"), text(x, "message"), values],
        )?;
    }
    t.commit()?;
    Ok(archived)
}

fn pictures(dir: &Path, out: &mut Vec<(std::time::SystemTime, PathBuf)>) {
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let p = e.path();
        let ext = p.extension().map(|x| x.to_string_lossy().to_lowercase());
        if p.is_dir() {
            pictures(&p, out);
        } else if matches!(ext.as_deref(), Some("jpg" | "png" | "avif")) {
            out.extend(e.metadata().and_then(|m| m.modified()).ok().map(|m| (m, p)));
        }
    }
}

/// Oldest archived pictures go first once the cap is reached.
fn prune(s: &Shared) {
    let mut files = vec![];
    pictures(&s.images, &mut files);
    s.lock().archived = 0;
    files.sort();
    for (_, p) in &files[..files.len().saturating_sub(s.max_archived)] {
        let _ = std::fs::remove_file(p);
    }
}

fn writer(s: &Shared) {
    let mut conn = s.connect();
    loop {
        let item = {
            let mut q = s.lock();
            loop {
                if let Some(i) = q.items.pop_front() {
                    q.writing = true;
                    break i;
                }
                if q.stop {
                    return;
                }
                q = s.wake.wait(q).unwrap_or_else(PoisonError::into_inner);
            }
        };
        if conn.is_err() {
            conn = s.connect();
        }
        let done = match (&mut conn, item) {
            (Err(e), _) => Err(e.to_string()),
            (Ok(c), Item::Remove(uid)) => (|| {
                c.execute("DELETE FROM tool_results WHERE run_id IN
                           (SELECT id FROM runs WHERE run_uid = ?)", [&uid])?;
                c.execute("DELETE FROM runs WHERE run_uid = ?", [&uid])?;
                Ok(None)
            })().map_err(|e: rusqlite::Error| e.to_string()),
            (Ok(c), Item::Run { result, picture, operator, saved }) => {
                write_one(s, c, &result, picture, &operator, saved).map(Some).map_err(|e| e.to_string())
            }
        };
        let mut q = s.lock();
        match done {
            Ok(Some(archived)) => {
                q.written += 1;
                q.archived += usize::from(archived);
            }
            Ok(None) => {}
            Err(e) => {
                q.failed += 1;
                q.last_error = format!("results log not written ({} runs): {e}", q.failed);
            }
        }
        let full = q.archived >= 25;
        drop(q);
        if full {
            prune(s);
        }
        s.lock().writing = false;
        s.wake.notify_all();
    }
}

impl ResultStore {
    pub fn open(folder: &Path, project: &str, archive: Archive, max_archived: usize, depth: usize)
        -> Result<Self, String> {
        let dir = folder.join("results");
        let images = dir.join("images");
        std::fs::create_dir_all(&images).map_err(|e| e.to_string())?;
        let s = Arc::new(Shared {
            q: Mutex::default(), wake: Condvar::new(), path: dir.join("results.db"),
            folder: folder.into(), images, project: project.into(), max_archived,
        });
        (|| {
            let c = s.connect()?;
            c.execute_batch(SCHEMA)?;
            // a log from before the barcode was recorded: the column added
            let has: i64 = c.query_row(
                "SELECT COUNT(*) FROM pragma_table_info('runs') WHERE name='barcode'", [], |r| r.get(0))?;
            if has == 0 {
                c.execute("ALTER TABLE runs ADD COLUMN barcode TEXT", [])?;
            }
            Ok(())
        })().map_err(|e: rusqlite::Error| e.to_string())?;
        let t = s.clone();
        let writer = std::thread::Builder::new().name("results".into())
            .spawn(move || writer(&t)).map_err(|e| e.to_string())?;
        Ok(ResultStore { s, archive, depth, writer: Some(writer) })
    }

    fn put(&self, item: Item) {
        let mut q = self.s.lock();
        if q.items.len() >= self.depth {
            q.items.pop_front();
            q.dropped += 1;
            q.last_error = format!("results log falling behind: {} runs not recorded", q.dropped);
        }
        q.items.push_back(item);
        self.s.wake.notify_all();
    }

    /// From the inspection thread: never waits, never fails. `saved` is where
    /// the part's picture already is; then no copy is kept here.
    pub fn log(&self, result: Value, picture: Option<SavePicture>, operator: &str, saved: Option<&str>) {
        let keep = saved.is_none() && match self.archive {
            Archive::All => true,
            Archive::Fail => text(&result, "verdict") != "PASS",
            Archive::None => false,
        };
        self.put(Item::Run { result, picture: picture.filter(|_| keep), operator: operator.into(),
                             saved: saved.unwrap_or("").into() });
    }
    /// Undo: a run still waiting to be written is removed after it is.
    pub fn remove_run(&self, uid: &str) {
        self.put(Item::Remove(uid.into()));
    }
    pub fn flush(&self, timeout: Duration) {
        let end = Instant::now() + timeout;
        let mut q = self.s.lock();
        while !q.items.is_empty() || q.writing {
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break;
            }
            q = self.s.wake.wait_timeout(q, left).unwrap_or_else(PoisonError::into_inner).0;
        }
        let any = q.archived > 0;
        drop(q);
        if any {
            prune(&self.s);
        }
    }
    pub fn stats(&self) -> Value {
        let q = self.s.lock();
        json!({"written": q.written, "dropped": q.dropped, "failed": q.failed,
               "pending": q.items.len(), "error": q.last_error})
    }
    pub fn problem(&self) -> String {
        self.s.lock().last_error.clone()
    }

    fn rows<T>(&self, sql: &str, args: Vec<Sql>, f: impl FnMut(&rusqlite::Row) -> rusqlite::Result<T>)
        -> Result<Vec<T>, String> {
        (|| self.s.connect()?.prepare(sql)?.query_map(params_from_iter(args), f)?.collect::<Result<Vec<T>, _>>())()
            .map_err(|e: rusqlite::Error| e.to_string())
    }

    /// `now` and hours back to a cutoff; None or 0 hours means everything.
    fn since(now: f64, hours: Option<f64>) -> Option<Sql> {
        hours.filter(|h| *h != 0.0).map(|h| Sql::Real(now - h * 3600.0))
    }

    pub fn recent(&self, limit: i64, now: f64, hours: Option<f64>) -> Result<Vec<Value>, String> {
        let cut = Self::since(now, hours);
        let w = if cut.is_some() { " WHERE ts >= ?" } else { "" };
        let sql = format!("SELECT id, iso, verdict, total_ms, source, image_path, barcode, ts \
                           FROM runs{w} ORDER BY ts DESC LIMIT ?");
        self.rows(&sql, cut.into_iter().chain([Sql::Integer(limit)]).collect(), |r| {
            Ok(json!({"id": r.get::<_, i64>(0)?, "iso": r.get::<_, String>(1)?,
                "verdict": r.get::<_, String>(2)?, "total_ms": r.get::<_, Option<f64>>(3)?,
                "source": r.get::<_, Option<String>>(4)?, "image_path": r.get::<_, Option<String>>(5)?,
                "barcode": r.get::<_, Option<String>>(6)?.unwrap_or_default(), "ts": r.get::<_, f64>(7)?}))
        })
    }
    pub fn failed_tools_for(&self, run: i64) -> Result<Vec<Value>, String> {
        self.rows("SELECT tool_id, status, score, message FROM tool_results
                   WHERE run_id=? AND status IN ('fail','error')", vec![Sql::Integer(run)], |r| {
            Ok(json!({"tool_id": r.get::<_, String>(0)?, "status": r.get::<_, String>(1)?,
                      "score": r.get::<_, f64>(2)?, "message": r.get::<_, String>(3)?}))
        })
    }
    pub fn summary(&self, now: f64, hours: Option<f64>) -> Result<Value, String> {
        let cut = Self::since(now, hours);
        let w = if cut.is_some() { " WHERE ts >= ?" } else { "" };
        let sql = format!("SELECT COUNT(*), COALESCE(SUM(verdict='PASS'),0), AVG(total_ms) FROM runs{w}");
        let r = self.rows(&sql, cut.into_iter().collect(), |r| {
            Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?, r.get::<_, Option<f64>>(2)?))
        })?;
        let (total, passed, avg) = r.first().copied().unwrap_or((0, 0, None));
        let pct = if total > 0 { 100.0 * passed as f64 / total as f64 } else { 0.0 };
        Ok(json!({"total": total, "passed": passed, "failed": total - passed, "yield_pct": pct,
                  "avg_ms": pyjson::round(avg.unwrap_or(0.0), 1)}))
    }
    /// Which check rejects parts, most first; the share is of rejected parts.
    pub fn pareto(&self, now: f64, hours: Option<f64>, limit: i64) -> Result<Vec<Value>, String> {
        let cut = Self::since(now, hours);
        let and = |c: &str| if cut.is_some() { format!(" AND {c} >= ?") } else { String::new() };
        let args: Vec<Sql> = cut.iter().cloned().collect();
        let tot = self.rows(&format!("SELECT COUNT(*) FROM runs WHERE verdict!='PASS'{}", and("ts")),
                            args.clone(), |r| r.get::<_, i64>(0))?.first().copied().unwrap_or(0);
        let sql = format!("SELECT tr.tool_id, COUNT(*) FROM tool_results tr JOIN runs r ON r.id = tr.run_id \
            WHERE tr.status IN ('fail','error'){} GROUP BY tr.tool_id ORDER BY COUNT(*) DESC LIMIT ?", and("r.ts"));
        self.rows(&sql, args.into_iter().chain([Sql::Integer(limit)]).collect(), |r| {
            let n: i64 = r.get(1)?;
            let pct = if tot > 0 { pyjson::round(100.0 * n as f64 / tot as f64, 1) } else { 0.0 };
            Ok(json!({"tool_id": r.get::<_, String>(0)?, "count": n, "pct_of_rejects": pct}))
        })
    }
    pub fn hourly_yield(&self, now: f64, hours: f64) -> Result<Vec<Value>, String> {
        self.rows("SELECT strftime('%Y-%m-%d %H', datetime(ts,'unixepoch','localtime')), COUNT(*),
                   SUM(CASE WHEN verdict='PASS' THEN 1 ELSE 0 END) FROM runs WHERE ts >= ?
                   GROUP BY 1 ORDER BY 1", vec![Sql::Real(now - hours * 3600.0)], |r| {
            let (n, ok): (i64, i64) = (r.get(1)?, r.get(2)?);
            Ok(json!({"hour": r.get::<_, String>(0)?, "total": n, "passed": ok,
                      "yield_pct": pyjson::round(100.0 * ok as f64 / n as f64, 1)}))
        })
    }
    pub fn export_csv(&self, path: &Path, now: f64, hours: Option<f64>) -> Result<usize, String> {
        let cut = Self::since(now, hours);
        let w = if cut.is_some() { " WHERE r.ts >= ?" } else { "" };
        let sql = format!("SELECT r.iso, r.barcode, r.verdict, r.total_ms, r.source, r.image_path, \
            tr.tool_id, tr.status, tr.score, tr.message FROM runs r \
            LEFT JOIN tool_results tr ON tr.run_id = r.id{w} ORDER BY r.ts DESC");
        let rows = self.rows(&sql, cut.into_iter().collect(), |r| {
            (0..10).map(|i| Ok(match r.get::<_, Sql>(i)? {
                Sql::Null | Sql::Blob(_) => String::new(),
                Sql::Integer(n) => n.to_string(),
                Sql::Real(f) => pyjson::float_repr(f),
                Sql::Text(t) if t.contains([',', '"', '\r', '\n']) => format!("\"{}\"", t.replace('"', "\"\"")),
                Sql::Text(t) => t,
            })).collect::<rusqlite::Result<Vec<_>>>().map(|c| c.join(","))
        })?;
        let mut out = String::from("timestamp,barcode,verdict,cycle_ms,source,image,tool,tool_status,score,message\r\n");
        for r in &rows {
            out += r;
            out += "\r\n";
        }
        std::fs::File::create(path).and_then(|mut f| f.write_all(out.as_bytes())).map_err(|e| e.to_string())?;
        Ok(rows.len())
    }
    pub fn purge_older_than(&self, now: f64, days: f64) -> Result<usize, String> {
        let cut = now - days * 86400.0;
        (|| {
            let mut c = self.s.connect()?;
            let t = c.transaction()?;
            t.execute("DELETE FROM tool_results WHERE run_id IN (SELECT id FROM runs WHERE ts < ?)", [cut])?;
            let n = t.execute("DELETE FROM runs WHERE ts < ?", [cut])?;
            t.commit()?;
            c.execute_batch("VACUUM")?;
            Ok(n)
        })().map_err(|e: rusqlite::Error| e.to_string())
    }
}

impl Drop for ResultStore {
    fn drop(&mut self) {
        self.s.lock().stop = true;
        self.s.wake.notify_all();
        if let Some(w) = self.writer.take() {
            let _ = w.join();
        }
    }
}
