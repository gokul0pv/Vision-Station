use std::fs::File;
use std::io::Write;
use std::sync::OnceLock;
use windows_sys::Win32::Foundation::{BOOL, FALSE, HWND, LPARAM, LRESULT, WPARAM};
use windows_sys::Win32::System::Console::{AttachConsole, SetConsoleCtrlHandler, ATTACH_PARENT_PROCESS};
use windows_sys::Win32::System::Diagnostics::Debug::{RtlCaptureStackBackTrace, SetUnhandledExceptionFilter, EXCEPTION_POINTERS};
use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
use windows_sys::Win32::System::Shutdown::ShutdownBlockReasonCreate;
use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
use windows_sys::Win32::UI::Shell::SetCurrentProcessExplicitAppUserModelID;
use windows_sys::Win32::UI::WindowsAndMessaging::{CreateWindowExW, DefWindowProcW, DispatchMessageW, GetMessageW, RegisterClassW, WM_ENDSESSION, WM_QUERYENDSESSION, WNDCLASSW};

pub fn leave(code: i32) -> ! {
    unsafe {
        TerminateProcess(GetCurrentProcess(), code as u32);
    }
    std::process::exit(code)
}
pub fn console() {
    unsafe {
        AttachConsole(ATTACH_PARENT_PROCESS);
    }
}
fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain([0]).collect()
}
pub fn taskbar_name(name: &str) {
    let wide = wide(name);
    unsafe {
        SetCurrentProcessExplicitAppUserModelID(wide.as_ptr());
    }
}

static CLOSE: OnceLock<Box<dyn Fn() + Send + Sync>> = OnceLock::new();
unsafe extern "system" fn closing(_: u32) -> BOOL {
    if let Some(f) = CLOSE.get() {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
    }
    FALSE                                    // and then end as Windows would
}
pub fn on_console_close(f: Box<dyn Fn() + Send + Sync>) {
    if CLOSE.set(f).is_ok() {
        unsafe {
            SetConsoleCtrlHandler(Some(closing), 1);
        }
    }
}

static SESSION: OnceLock<Box<dyn Fn() + Send + Sync>> = OnceLock::new();
unsafe extern "system" fn session(w: HWND, m: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    match m {
        WM_QUERYENDSESSION => 1,             // nothing is asked: edits not saved stay as drafts
        WM_ENDSESSION => {
            if let (true, Some(f)) = (wp != 0, SESSION.get()) {
                // Windows waits while there is a reason, and shows it
                ShutdownBlockReasonCreate(w, wide("Saving results and handing the light back").as_ptr());
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
            }
            0
        }
        _ => DefWindowProcW(w, m, wp, lp),
    }
}
/// Those two messages are sent to windows, past the event loop, and winit
/// leaves them alone: so a window for them, never shown, on its own thread.
/// (A message-only window would not be told.)
pub fn on_session_end(f: Box<dyn Fn() + Send + Sync>) {
    if SESSION.set(f).is_err() {
        return;
    }
    let _ = std::thread::Builder::new().name("session".into()).spawn(|| unsafe {
        let (name, none) = (wide("VisionStation.Session"), std::ptr::null_mut());
        let mut class: WNDCLASSW = std::mem::zeroed();
        class.lpfnWndProc = Some(session);
        class.hInstance = GetModuleHandleW(std::ptr::null());
        class.lpszClassName = name.as_ptr();
        RegisterClassW(&class);
        if CreateWindowExW(0, name.as_ptr(), name.as_ptr(), 0, 0, 0, 0, 0, none, none, class.hInstance, std::ptr::null()).is_null() {
            return;
        }
        let mut m = std::mem::zeroed();
        while GetMessageW(&mut m, none, 0, 0) > 0 {
            DispatchMessageW(&m);
        }
    });
}

static LOG: OnceLock<File> = OnceLock::new();
pub fn on_fatal(log: &File) {
    if let Ok(f) = log.try_clone() {
        if LOG.set(f).is_ok() {
            unsafe {
                SetUnhandledExceptionFilter(Some(fatal));
            }
        }
    }
}
/// Addresses, not names: the program may be too broken to look them up.
unsafe extern "system" fn fatal(e: *const EXCEPTION_POINTERS) -> i32 {
    if let (Some(mut f), Some(e)) = (LOG.get(), e.as_ref()) {
        if let Some(r) = e.ExceptionRecord.as_ref() {
            let _ = writeln!(f, "[fatal] exception 0x{:08X} at {:p}", r.ExceptionCode, r.ExceptionAddress);
        }
        let mut at = [std::ptr::null_mut(); 62];
        let n = RtlCaptureStackBackTrace(0, 62, at.as_mut_ptr(), std::ptr::null_mut());
        for a in &at[..n as usize] {
            let _ = writeln!(f, "  {a:p}");
        }
    }
    0                                        // EXCEPTION_CONTINUE_SEARCH: Windows' own report
}
