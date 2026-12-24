//! The trainer never outlives the application, and never runs twice on one
//! job. Two at once share the graphics card and write the same files: each
//! pass took 376-1022 s in place of 110.
use std::path::Path;
use std::process::Child;
use std::time::{Duration, Instant};
use sysinfo::{Pid, ProcessRefreshKind, ProcessStatus, ProcessesToUpdate, System, UpdateKind};

const PID_FILE: &str = "trainer.pid";

/// The program ends when this one ends, however it ends. True when tied:
/// always false off Windows.
#[cfg(windows)]
pub fn tie_to_app(child: &Child) -> bool {
    use std::os::windows::io::AsRawHandle;
    use std::sync::OnceLock;
    use windows_sys::Win32::System::JobObjects::*;
    // one job, open for the application's whole life: Windows ends what is in
    // it when its last handle closes
    static JOB: OnceLock<usize> = OnceLock::new();
    let job = *JOB.get_or_init(|| {
        // SAFETY: a plain system call; `info` is the structure class 9 asks for, all zeros but its limit
        unsafe {
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if job.is_null() {
                return 0;
            }
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let size = std::mem::size_of_val(&info) as u32;
            if SetInformationJobObject(job, JobObjectExtendedLimitInformation, (&raw const info).cast(), size) == 0 {
                windows_sys::Win32::Foundation::CloseHandle(job);
                return 0;
            }
            job as usize
        }
    });
    // SAFETY: both handles are open: the job's for good, the child's while `child` lives
    job != 0 && unsafe { AssignProcessToJobObject(job as _, child.as_raw_handle() as _) } != 0
}
#[cfg(not(windows))]
pub fn tie_to_app(_: &Child) -> bool {
    false
}

/// A program and what it started, ended.
pub fn kill_tree(pid: u32) {
    #[cfg(windows)]
    let _ = crate::quiet("taskkill").args(["/PID", &pid.to_string(), "/T", "/F"]).output();
    #[cfg(not(windows))]
    {
        let mut s = System::new();
        s.refresh_processes(ProcessesToUpdate::Some(&[Pid::from_u32(pid)]), true);
        if let Some(p) = s.process(Pid::from_u32(pid)) {
            p.kill();
        }
    }
}
fn looked(which: ProcessesToUpdate) -> System {
    let mut s = System::new();
    s.refresh_processes_specifics(which, true, ProcessRefreshKind::nothing().with_cmd(UpdateKind::Always).with_exe(UpdateKind::Always));
    s
}
/// The file name of a running program, in small letters.
fn name_of(p: &sysinfo::Process) -> Option<String> {
    if matches!(p.status(), ProcessStatus::Zombie | ProcessStatus::Dead) {
        return None;
    }
    // the system keeps only the start of a long name; the file's own is whole
    let n = p.exe().and_then(Path::file_name).unwrap_or(p.name());
    Some(n.to_string_lossy().to_lowercase())
}
fn runs_as(pid: u32, exe: &str) -> bool {
    let pid = Pid::from_u32(pid);
    looked(ProcessesToUpdate::Some(&[pid])).process(pid).and_then(name_of).is_some_and(|n| n == exe)
}
fn same_case(s: &str) -> String {
    if cfg!(windows) { s.replace('/', "\\").to_lowercase() } else { s.into() }
}

/// Ends every trainer still working in a job's folder and waits until they
/// are gone, so their files can be deleted. `exe` is the trainer's program: a
/// leftover has its file name. Returns the ones ended.
pub fn stop_stale(folder: &Path, exe: &Path, wait: Duration) -> Vec<u32> {
    let Some(exe) = exe.file_name().map(|n| n.to_string_lossy().to_lowercase()) else { return vec![] };
    let me = std::process::id();
    let want = same_case(&std::path::absolute(folder).unwrap_or_else(|_| folder.into()).to_string_lossy());
    let mut pids: Vec<u32> = looked(ProcessesToUpdate::All).processes().iter()
        .filter(|(_, p)| p.thread_kind().is_none() && name_of(p).is_some_and(|n| n == exe))
        .filter(|(_, p)| same_case(&p.cmd().iter().map(|a| a.to_string_lossy()).collect::<Vec<_>>().join(" ")).contains(&want))
        .map(|(pid, _)| pid.as_u32()).collect();
    let noted = std::fs::read_to_string(folder.join(PID_FILE)).ok()
        .and_then(|t| t.split_whitespace().next()?.parse().ok());
    pids.extend(noted.filter(|p| runs_as(*p, &exe)));
    pids.retain(|p| *p != me);
    pids.sort_unstable();
    pids.dedup();
    pids.iter().for_each(|p| kill_tree(*p));
    let end = Instant::now() + wait;
    while pids.iter().any(|p| runs_as(*p, &exe)) && Instant::now() < end {
        std::thread::sleep(Duration::from_millis(200));
    }
    clear_pid(folder);
    pids
}
pub fn write_pid(folder: &Path, pid: u32) {
    let _ = std::fs::write(folder.join(PID_FILE), format!("{pid}\n"));
}
pub fn clear_pid(folder: &Path) {
    let _ = std::fs::remove_file(folder.join(PID_FILE));
}
