//! Windows Firewall permission for GigE cameras. Port of `hardware/firewall.py`.
//!
//! A GigE camera sends its pictures as UDP packets to the program that asked,
//! and Windows lets those in only for programs it has a rule for. Without one
//! the camera opens, and no picture ever comes. `allow` adds the rule through
//! one administrator prompt; `has_rule` looks for it without needing one.
use std::path::{Path, PathBuf};

pub const RULE_PREFIX: &str = "Vision Station camera";
pub const EXPLANATION: &str = "Windows Firewall is keeping the camera's pictures from reaching this program. \
A GigE camera sends its pictures over the network, and Windows lets them in \
only for programs it has been told to allow - Python was, this program was \
not. Allow it once (Windows asks for an administrator) and the camera works \
from then on.";

/// What is asked of Windows, so that a test can answer.
pub trait System {
    /// "win32" in Python's words
    fn windows(&self) -> bool;
    /// the exit code; None when it could not be run or took over 10 s
    fn run(&self, program: &str, args: &[String]) -> Option<i32>;
    /// as administrator, waiting until it ends; false when declined
    fn elevated(&self, program: &str, args: &str, wait_ms: u32) -> bool;
}
pub struct ThisPc;

/// The program file the rule must name.
pub fn program() -> PathBuf {
    std::env::current_exe().unwrap_or_default()
}
/// The rule is named after the file, whichever way its folders are written.
pub fn rule_name(prog: &str) -> String {
    format!("{RULE_PREFIX} ({})", prog.rsplit(['\\', '/']).next().unwrap_or(prog))
}
fn text(prog: Option<&Path>) -> String {
    prog.map_or_else(program, Path::to_path_buf).to_string_lossy().into_owned()
}

/// Whether this program's own rule exists; None when it cannot be told.
pub fn has_rule_on(sys: &dyn System, prog: Option<&Path>) -> Option<bool> {
    if !sys.windows() {
        return None;
    }
    let args = ["advfirewall", "firewall", "show", "rule"].map(String::from).into_iter().chain([format!("name={}", rule_name(&text(prog)))]).collect::<Vec<_>>();
    // netsh's words are in the Windows language, its exit code is not
    sys.run("netsh", &args).map(|code| code == 0)
}
/// True when the rule is there afterwards.
pub fn allow_on(sys: &dyn System, prog: Option<&Path>, wait_s: f64) -> bool {
    if !sys.windows() {
        return false;
    }
    let prog = text(prog);
    let args = format!("advfirewall firewall add rule name=\"{}\" dir=in action=allow program=\"{prog}\" enable=yes profile=any", rule_name(&prog));
    sys.elevated("netsh", &args, (wait_s * 1000.0) as u32) && has_rule_on(sys, Some(Path::new(&prog))) == Some(true)
}
pub fn has_rule(prog: Option<&Path>) -> Option<bool> {
    has_rule_on(&ThisPc, prog)
}
/// Offer to add the rule: on Windows, when it is missing. (Python asked this of
/// the packaged program only; this one is always packaged.)
pub fn should_offer() -> bool {
    has_rule(None) == Some(false)
}
/// Adds the rule through Windows' administrator prompt, waiting up to a minute.
pub fn allow(prog: Option<&Path>) -> bool {
    allow_on(&ThisPc, prog, 60.0)
}

impl System for ThisPc {
    fn windows(&self) -> bool {
        cfg!(windows)
    }
    fn run(&self, program: &str, args: &[String]) -> Option<i32> {
        use std::process::Stdio;
        use std::time::{Duration, Instant};
        let mut c = vs_os::quiet(program).args(args).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn().ok()?;
        let end = Instant::now() + Duration::from_secs(10);
        loop {
            match c.try_wait() {
                Ok(Some(s)) => return s.code(),
                Ok(None) if Instant::now() < end => std::thread::sleep(Duration::from_millis(10)),
                _ => {
                    let _ = c.kill();
                    let _ = c.wait();
                    return None;
                }
            }
        }
    }
    #[cfg(windows)]
    fn elevated(&self, program: &str, args: &str, wait_ms: u32) -> bool {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Threading::WaitForSingleObject;
        use windows_sys::Win32::UI::Shell::{ShellExecuteExW, SEE_MASK_NOCLOSEPROCESS, SHELLEXECUTEINFOW};
        let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
        let (verb, file, params) = (wide("runas"), wide(program), wide(args));
        // SAFETY: a plain structure for which all zero is valid; the strings
        // outlive the call, and the process handle is closed once.
        unsafe {
            let mut i: SHELLEXECUTEINFOW = std::mem::zeroed();
            i.cbSize = std::mem::size_of::<SHELLEXECUTEINFOW>() as u32;
            i.fMask = SEE_MASK_NOCLOSEPROCESS;
            i.lpVerb = verb.as_ptr();
            i.lpFile = file.as_ptr();
            i.lpParameters = params.as_ptr();
            if ShellExecuteExW(&mut i) == 0 {
                return false;
            }
            if !i.hProcess.is_null() {
                WaitForSingleObject(i.hProcess, wait_ms);
                CloseHandle(i.hProcess);
            }
        }
        true
    }
    #[cfg(not(windows))]
    fn elevated(&self, _: &str, _: &str, _: u32) -> bool {
        false
    }
}
