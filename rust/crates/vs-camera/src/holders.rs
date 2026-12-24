//! Which programs may be holding a camera.
use sysinfo::{ProcessRefreshKind, ProcessesToUpdate, System, UpdateKind};

/// This application's own programs, which are not Python any more.
const OURS: [&str; 3] = ["vision-station", "visionstation", "vision-run"];

/// Programs on this PC that may hold a camera: Pylon Viewer, another copy of
/// Vision Station. Names only.
pub fn who_holds_camera() -> Vec<String> {
    let mut s = System::new();
    s.refresh_processes_specifics(ProcessesToUpdate::All, true, ProcessRefreshKind::nothing().with_cmd(UpdateKind::Always));
    let mut all: Vec<_> = s.processes().values().filter(|p| p.thread_kind().is_none()).map(|p| {
        let cmd: Vec<_> = p.cmd().iter().map(|a| a.to_string_lossy()).collect();
        (p.pid().as_u32(), p.name().to_string_lossy().into_owned(), cmd.join(" "))
    }).collect();
    all.sort();
    among(&all, std::process::id())
}
/// (process, name, command line)
pub(crate) fn among(all: &[(u32, String, String)], me: u32) -> Vec<String> {
    all.iter().filter(|p| p.0 != me).filter_map(|(pid, name, cmd)| {
        let (name, cmd) = (name.to_lowercase(), cmd.to_lowercase());
        let what = if name.contains("pylonviewer") || cmd.contains("pylon viewer") {
            "Pylon Viewer"
        } else if (name.contains("python") && ["vision_station", "vp_app.py", "run_job", ".vsp"].iter().any(|k| cmd.contains(k)))
            || OURS.iter().any(|k| name.starts_with(k)) {
            "another Vision Station"
        } else if name.contains("ipconfigurator") || name.contains("pylonipconfig") {
            "pylon IP Configurator"
        } else if name.starts_with("mvs") || cmd.contains("machine vision software") {
            "MVS"
        } else {
            return None;
        };
        Some(format!("{what} (process {pid})"))
    }).collect()
}
