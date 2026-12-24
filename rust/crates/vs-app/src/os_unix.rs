use std::fs::File;
use std::os::fd::{AsRawFd, IntoRawFd};
use std::sync::atomic::{AtomicI32, Ordering};

pub fn leave(code: i32) -> ! {
    unsafe { libc::_exit(code) }
}
pub fn console() {}
pub fn taskbar_name(_: &str) {}
pub fn on_console_close(_: Box<dyn Fn() + Send + Sync>) {}
pub fn on_session_end(_: Box<dyn Fn() + Send + Sync>) {}

static LOG: AtomicI32 = AtomicI32::new(2);
const FAULTS: [(i32, &str); 5] = [(libc::SIGSEGV, "[fatal] segmentation fault\n"), (libc::SIGBUS, "[fatal] bus error\n"),
    (libc::SIGILL, "[fatal] illegal instruction\n"), (libc::SIGFPE, "[fatal] arithmetic fault\n"), (libc::SIGABRT, "[fatal] aborted\n")];

pub fn on_fatal(log: &File) {
    if let Ok(f) = log.try_clone() {
        LOG.store(f.into_raw_fd(), Ordering::SeqCst);
    }
    debug_assert!(log.as_raw_fd() >= 0);
    for (sig, _) in FAULTS {
        unsafe {
            let mut a: libc::sigaction = std::mem::zeroed();
            a.sa_sigaction = fatal as extern "C" fn(i32) as usize;
            a.sa_flags = libc::SA_ONSTACK | libc::SA_NODEFER;
            libc::sigaction(sig, &a, std::ptr::null_mut());
        }
    }
}
/// Only calls that are allowed in a signal handler.
extern "C" fn fatal(sig: i32) {
    unsafe {
        libc::signal(sig, libc::SIG_DFL);
        let to = LOG.load(Ordering::SeqCst);
        let words = FAULTS.iter().find(|f| f.0 == sig).map_or("[fatal]\n", |f| f.1);
        libc::write(to, words.as_ptr().cast(), words.len());
        #[cfg(any(target_os = "macos", all(target_os = "linux", target_env = "gnu")))]
        {
            let mut at = [std::ptr::null_mut(); 64];
            let n = libc::backtrace(at.as_mut_ptr(), 64);
            libc::backtrace_symbols_fd(at.as_ptr(), n, to);
        }
        libc::raise(sig);
    }
}
