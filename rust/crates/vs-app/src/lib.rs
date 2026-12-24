//! Vision Station, the program: `vision-station [projects folder]`. The start
//! (folders, settings, crash note, the jobs opened behind a splash window),
//! the windows of the four crates joined, and an end that hands the light back.
pub mod check;
pub mod crash;
mod os;
mod start;
mod windows;

#[allow(clippy::all)]
pub mod ui {
    slint::include_modules!();
}
pub use os::leave;
pub use start::{first_run, session_ends, splash_at, Begun};
pub use windows::App;

use std::path::PathBuf;
use std::sync::Arc;
use vs_engine::paths;
use vs_station::{settings, Settings, Setup};

const USAGE: &str = "usage: vision-station [projects folder]     the application
       vision-station --check               what this PC has and what is missing, in logs/check.txt
       vision-station --help | --version

environment: VS_DEVICE=CPU|GPU   where the networks run (else chosen from this PC)
             VS_PROJECTS         the projects folder when none is given
             VS_HOME             the folder of models/, logs/ and projects/ (else the program's own)
             VS_SETTINGS         the settings file";

#[derive(Debug, PartialEq)]
pub enum Mode {
    Station,
    Check,
    Help,
    Version,
}
/// What to start, and the projects folder when one is named.
pub fn parse(args: &[String]) -> Result<(Mode, Option<PathBuf>), String> {
    let (mut mode, mut folder) = (Mode::Station, None);
    for a in args {
        match a.as_str() {
            "--check" => mode = Mode::Check,
            "-h" | "--help" => return Ok((Mode::Help, None)),
            "--version" => return Ok((Mode::Version, None)),
            "--classic" => return Err("the classic window is not part of this version".into()),
            o if o.starts_with("--") => return Err(format!("unknown option {o}")),
            _ if folder.is_some() => return Err(format!("one projects folder, not two: {a}")),
            _ => folder = Some(PathBuf::from(a)),
        }
    }
    Ok((mode, folder))
}

/// The whole program; what it ends with.
pub fn run(args: &[String]) -> i32 {
    os::console();
    let (mode, folder) = match parse(args) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("vision-station: {e}\n{USAGE}");
            return 2;
        }
    };
    match mode {
        Mode::Help => {
            println!("{USAGE}");
            return 0;
        }
        Mode::Version => {
            println!("Vision Station {}, build {}", env!("CARGO_PKG_VERSION"), vs_light::light::build_stamp());
            return 0;
        }
        Mode::Check => return check::run(),
        Mode::Station => {}
    }
    let named = std::env::var_os("VS_PROJECTS").filter(|v| !v.is_empty());
    let root = folder.or_else(|| named.map(PathBuf::from)).unwrap_or_else(|| paths::home().join("projects"));
    first_run(&paths::projects());          // as Python: never into a folder that was named
    crash::start();
    let settings = Arc::new(Settings::open(&settings::default_path()));
    os::taskbar_name("VisionStation.QuickBuild");
    start::station(&settings.clone(), move || {
        apply_device();
        Setup::new(&root, settings)
    })
}

fn by_hand() -> bool {
    std::env::var("VS_DEVICE").is_ok_and(|v| !v.trim().is_empty())
}
/// GPU or CPU from this PC (processor and graphics card), unless set by hand.
/// Before the first network is loaded.
pub fn apply_device() {
    if by_hand() {
        return;
    }
    let (_, plan) = vs_os::profile::current(|| vs_engine::infer::gpu_providers().into_iter().map(String::from).collect());
    std::env::set_var("VS_DEVICE", if plan.gpu { "GPU" } else { "CPU" });
    std::env::set_var("VS_DEVICE_AUTO", "1");
}
