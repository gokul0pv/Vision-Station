//! What the application asks the computer itself: what is in it, how full its
//! disk is, and which programs run on it. No pictures and no windows here, so
//! this is checked for Windows on any computer (`cargo check --target`).
pub mod profile;
pub mod trainer_guard;

use std::path::Path;
use std::process::Command;

/// A program started without a console window of its own.
pub fn quiet(program: impl AsRef<std::ffi::OsStr>) -> Command {
    #[allow(unused_mut)]
    let mut c = Command::new(program);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x0800_0000);
    }
    c
}

/// Room left on the disk a folder is on, in bytes.
pub fn free_space(folder: &Path) -> Option<u64> {
    let folder = std::fs::canonicalize(folder).ok()?;
    // Windows writes a whole path as \\?\C:\...
    let folder = folder.to_string_lossy().trim_start_matches(r"\\?\").to_string();
    let disks = sysinfo::Disks::new_with_refreshed_list();
    disks.iter().filter(|d| Path::new(&folder).starts_with(d.mount_point()))
        .max_by_key(|d| d.mount_point().as_os_str().len()).map(|d| d.available_space())
}

/// "Windows 11 Pro", "macOS 26.1 Tahoe".
pub fn system_name() -> String {
    sysinfo::System::long_os_version().unwrap_or_else(|| std::env::consts::OS.into())
}
