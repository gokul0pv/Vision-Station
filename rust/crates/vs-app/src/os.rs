//! What Windows wants of a program, and its last words when a native library
//! takes it down. Nothing here needs another part of Vision Station.
use std::fs::File;

/// Ends the program now that everything is written: threads of a camera
/// driver or a network still at work do not meet a half ended program.
pub fn leave(code: i32) -> ! {
    use std::io::Write;
    let _ = std::io::stdout().flush();
    sys::leave(code)
}
/// Prints to the command prompt it was started from, if any.
pub fn console() {
    sys::console();
}
/// The taskbar shows this program's own icon and groups its windows.
pub fn taskbar_name(name: &str) {
    sys::taskbar_name(name);
}
/// The command prompt it was started from closes (its X, Ctrl+C, log-off):
/// this is done first. Windows only, and it waits about 5 s at most.
pub fn on_console_close(f: impl Fn() + Send + Sync + 'static) {
    sys::on_console_close(Box::new(f));
}
/// Windows shuts down or its user logs off: this is done first, on a thread
/// of its own. A Mac asks the program to quit instead (`start::Quit`).
pub fn on_session_end(f: impl Fn() + Send + Sync + 'static) {
    sys::on_session_end(Box::new(f));
}
/// From now on a fatal fault is written to this file before the end.
pub fn on_fatal(log: &File) {
    sys::on_fatal(log);
}

#[cfg(unix)]
#[path = "os_unix.rs"]
mod sys;
#[cfg(windows)]
#[path = "os_windows.rs"]
mod sys;
