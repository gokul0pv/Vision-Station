//! The program as it is started from a command prompt, without its windows:
//! answers and exit codes, the first start's demo, logs/crash.log, --check.
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

struct Home(PathBuf);
impl Home {
    fn new(name: &str) -> Home {
        let at = std::env::temp_dir().join(format!("vs-app-program-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&at);
        std::fs::create_dir_all(&at).unwrap();
        Home(at.canonicalize().unwrap())
    }
    fn command(&self, exe: &Path) -> Command {
        let mut c = Command::new(exe);
        c.env("VS_HOME", &self.0).env("VS_SETTINGS", self.0.join("settings.json"));
        for k in ["VS_DEVICE", "VS_DEVICE_AUTO", "VS_PROJECTS"] {
            c.env_remove(k);
        }
        c
    }
    fn program(&self, args: &[&str]) -> (i32, String, String) {
        told(self.command(Path::new(env!("CARGO_BIN_EXE_vision-station"))).args(args).output().unwrap())
    }
    /// This test program again, doing only `what`: for things that belong to
    /// a whole process.
    fn child(&self, what: &str, more: &[(&str, &str)]) -> Output {
        let mut c = self.command(&std::env::current_exe().unwrap());
        c.args(["--exact", "as_a_child", "--nocapture"]).env("VS_TEST_CHILD", what).envs(more.iter().copied());
        c.output().unwrap()
    }
    fn log(&self) -> String {
        std::fs::read_to_string(self.0.join("logs/crash.log")).unwrap_or_default()
    }
}
impl Drop for Home {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn told(o: Output) -> (i32, String, String) {
    (o.status.code().unwrap_or(-1), String::from_utf8_lossy(&o.stdout).into(), String::from_utf8_lossy(&o.stderr).into())
}

/// Not a test of its own: what `Home::child` asks for.
#[test]
fn as_a_child() {
    let Ok(what) = std::env::var("VS_TEST_CHILD") else { return };
    match what.as_str() {
        "panics" => {
            vs_app::crash::start();
            for _ in 0..7 {
                let _ = std::thread::Builder::new().name("worker".into()).spawn(|| panic!("the lamp fell over")).unwrap().join();
            }
            vs_app::crash::note("a line of its own\n\n");
        }
        "aborts" => {
            vs_app::crash::start();
            std::process::abort();
        }
        "device" => {
            vs_app::apply_device();
            let v = |k| std::env::var(k).unwrap_or_default();
            println!("device={} auto={}.", v("VS_DEVICE"), v("VS_DEVICE_AUTO"));
        }
        o => panic!("{o}?"),
    }
}

#[test]
fn answers_and_exit_codes() {
    let h = Home::new("answers");
    let (code, out, _) = h.program(&["--version"]);
    assert_eq!((code, out.trim()), (0, concat!("Vision Station ", env!("CARGO_PKG_VERSION"), ", build unknown")));
    let (code, out, err) = h.program(&["--help"]);
    assert_eq!((code, err.as_str()), (0, ""));
    for word in ["--check", "--version", "VS_DEVICE", "VS_PROJECTS", "VS_HOME", "VS_SETTINGS"] {
        assert!(out.contains(word), "--help names {word}");
    }
    for (args, why) in [(&["--what"][..], "unknown option --what"), (&["--classic"], "the classic window is not part of this version"),
                        (&["--glass"], "unknown option --glass"), (&["a", "b"], "one projects folder, not two: b")] {
        let (code, out, err) = h.program(args);
        assert_eq!((code, out.as_str()), (2, ""), "{args:?}");
        assert!(err.starts_with(&format!("vision-station: {why}\nusage:")), "{args:?}: {err}");
    }
    let left: Vec<_> = std::fs::read_dir(&h.0).unwrap().flatten().map(|e| e.file_name()).collect();
    assert!(left.is_empty(), "nothing is written by these: {left:?}");
}

#[test]
fn a_first_start_has_the_demo() {
    let h = Home::new("first");
    let demo = h.0.join("demo/demo_led_panel");
    std::fs::create_dir_all(demo.join("inner")).unwrap();
    std::fs::write(demo.join("project.json"), "{}").unwrap();
    std::fs::write(demo.join("inner/a.txt"), "deep").unwrap();
    std::env::set_var("VS_HOME", &h.0);         // nothing else here reads it: the others give it to a process
    let root = h.0.join("projects");
    vs_app::first_run(&root);
    assert_eq!(std::fs::read_to_string(root.join("demo_led_panel/inner/a.txt")).unwrap(), "deep");
    // changed by its owner: never written over
    std::fs::write(root.join("demo_led_panel/project.json"), "mine").unwrap();
    vs_app::first_run(&root);
    assert_eq!(std::fs::read_to_string(root.join("demo_led_panel/project.json")).unwrap(), "mine");
    // something else in it: no demo beside it
    let used = h.0.join("used");
    std::fs::create_dir_all(used.join("a job")).unwrap();
    vs_app::first_run(&used);
    assert_eq!(std::fs::read_dir(&used).unwrap().count(), 1);
    std::fs::remove_dir_all(h.0.join("demo")).unwrap();
    let bare = h.0.join("bare");
    vs_app::first_run(&bare);
    assert!(bare.is_dir() && std::fs::read_dir(&bare).unwrap().next().is_none(), "no demo shipped: an empty folder");
}

#[test]
fn what_went_wrong_is_in_the_crash_log() {
    let h = Home::new("crash");
    let o = h.child("panics", &[]);
    assert!(o.status.success(), "{:?}", told(o));
    let log = h.log();
    assert_eq!(log.matches("==== started ").count(), 1, "{log}");
    assert!(log.contains(&format!("(Vision Station {}, PID ", env!("CARGO_PKG_VERSION"))) && log.contains("build unknown)"), "{log}");
    assert_eq!(log.matches("thread worker, ").count(), 7, "every one");
    assert_eq!(log.matches("the lamp fell over").count(), 7);
    assert!(log.contains("program.rs:"), "where");
    assert_eq!(log.matches("[exception ").count(), 8);
    assert_eq!(log.split("[exception ").filter(|e| e.contains("as_a_child")).count(), 5, "the stack of the first five only");
    assert!(log.ends_with("]\na line of its own\n"), "{:?}", &log[log.len().saturating_sub(80)..]);
    // the next start adds to it
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        let o = h.child("aborts", &[]);
        assert_eq!(o.status.signal(), Some(6), "it still ends as it would have");
        let log = h.log();
        assert_eq!(log.matches("==== started ").count(), 2);
        assert_eq!(log.matches("[fatal] aborted\n").count(), 1);
    }
}

#[test]
fn the_device_is_chosen_unless_set_by_hand() {
    let h = Home::new("device");
    // its own line only: the test harness around it also says how long it took
    let said = |more: &[(&str, &str)]| told(h.child("device", more)).1.lines().find(|l| l.starts_with("device=")).unwrap_or_default().to_string();
    assert!(said(&[("VS_DEVICE", "GPU")]).contains("device=GPU auto=."), "by hand");
    let auto = said(&[]);
    assert!(auto.contains("device=CPU auto=1.") || auto.contains("device=GPU auto=1."), "{auto}");
    assert_eq!(said(&[("VS_DEVICE", " ")]), auto, "blank is not a choice");
}

#[test]
fn check_says_what_is_missing() {
    let h = Home::new("check");
    let (code, out, err) = h.program(&["--check"]);
    let kept = std::fs::read_to_string(h.0.join("logs/check.txt")).expect("logs/check.txt");
    assert_eq!(out.trim_end(), kept.trim_end(), "the same on the screen");
    for part in ["\nThis PC\n", "\nEngines\n", "  GPU providers: ", "  demo picture missing: ", "  camera driver (Basler pylon): "] {
        assert!(kept.contains(part), "{part:?} in\n{kept}");
    }
    assert_eq!(code, 0, "without its networks the program still runs, as Python's\n{kept}\n{err}");
    // no folder for the report: said, and not taken for a good end
    let h = Home::new("check-readonly");
    std::fs::write(h.0.join("logs"), "a file where the folder should be").unwrap();
    let (code, _, err) = h.program(&["--check"]);
    assert_eq!(code, 1);
    assert!(err.contains("check.txt: "), "{err}");
}
