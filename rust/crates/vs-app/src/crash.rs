//! logs/crash.log: every start, every panic with its stack, and a native
//! library that takes the program down (`os::on_fatal`).
use chrono::Local;
use std::backtrace::Backtrace;
use std::fs::File;
use std::io::Write;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};
use vs_engine::paths;

static LOG: OnceLock<Mutex<File>> = OnceLock::new();

/// Opens the log and takes over panics. Without a log (a folder that cannot be
/// written) the program runs as well.
pub fn start() {
    let folder = paths::logs();
    let opened = std::fs::create_dir_all(&folder)
        .and_then(|()| File::options().create(true).append(true).open(folder.join("crash.log")));
    let Ok(f) = opened else { return };
    crate::os::on_fatal(&f);
    if LOG.set(Mutex::new(f)).is_err() {
        return;
    }
    let exe = std::env::current_exe().ok().and_then(|p| Some(p.file_name()?.to_string_lossy().into_owned())).unwrap_or_default();
    write(&format!("\n==== started {}  (Vision Station {}, PID {}, {exe}, build {})\n", Local::now().format("%Y-%m-%dT%H:%M:%S"),
                   env!("CARGO_PKG_VERSION"), std::process::id(), vs_light::light::build_stamp()));
    let before = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |p| {
        static SEEN: AtomicU32 = AtomicU32::new(0);
        let what = p.payload();
        let what = what.downcast_ref::<String>().map(String::as_str).or_else(|| what.downcast_ref::<&str>().copied()).unwrap_or("a panic");
        let at = p.location().map(|l| format!("{}:{}", l.file(), l.line())).unwrap_or_default();
        // the stack takes a second to name; the same fault over and over needs it once
        let stack = if SEEN.fetch_add(1, Ordering::Relaxed) < 5 { Backtrace::force_capture().to_string() } else { String::new() };
        let thread = std::thread::current();
        note(&format!("thread {}, {at}: {what}\n{stack}", thread.name().unwrap_or("?")));
        before(p);
        crate::start::say(format!("Something went wrong: {what}  (details in logs/crash.log)"));
    }));
}
/// One entry with its time.
pub fn note(text: &str) {
    write(&format!("[exception {}]\n{}\n", Local::now().format("%H:%M:%S"), text.trim_end()));
}
fn write(text: &str) {
    if let Some(f) = LOG.get() {
        let mut f = f.lock().unwrap_or_else(|e| e.into_inner());
        let _ = f.write_all(text.as_bytes()).and_then(|()| f.flush());
    }
}
