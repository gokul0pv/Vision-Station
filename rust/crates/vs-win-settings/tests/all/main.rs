mod python;
mod windows;

use serde_json::json;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use vs_camera::fake::FakeBackend;
use vs_camera::CameraThread;
use vs_light::reader::Outside;
use vs_light::{Env, Light, RealClock};
use vs_station::source::StartCamera;
use vs_station::{Controller, Said, Settings, Setup};

/// A controller on made-up devices; `spec`: what the open application keeps
/// beside its one job, None without an application.
fn station(root: &Path, set: Settings, spec: Option<&serde_json::Value>, light: vs_light::port::Opener, camera: Option<StartCamera>) -> Controller {
    let _ = std::fs::remove_dir_all(root);
    std::fs::create_dir_all(root).unwrap();
    // the station opens the one it finds
    if let Some(spec) = spec {
        let f = root.join("app/sides/a");
        std::fs::create_dir_all(&f).unwrap();
        std::fs::write(f.join("project.json"), json!({"id": "a", "name": "a", "tools": []}).to_string()).unwrap();
        let mut job = spec.clone();
        job["name"] = json!("App");
        job["sides"] = json!([{"id": "a", "name": "A"}]);
        std::fs::write(root.join("app/job.json"), job.to_string()).unwrap();
    }
    let mut setup = Setup::new(root, Arc::new(set));
    // never this computer's own camera: nothing is plugged in unless the test says so
    setup.start_camera = camera.unwrap_or_else(|| {
        let none = FakeBackend::with(&[]);
        Arc::new(move |i, s| {
            let t = Arc::new(CameraThread::new(none.clone(), i as usize, s.cloned()));
            t.start();
            Arc::new(t)
        })
    });
    setup.light = Light::with(Env { opener: light, clock: Arc::new(RealClock), log: Arc::new(|_| {}) });
    setup.scanner = Outside { opener: Arc::new(|_| Err("no port".into())), ports: Arc::new(Vec::new), clock: Arc::new(RealClock) };
    let c = Controller::new(setup).unwrap();
    if spec.is_some() {
        assert!(c.open_application("app", &Said::nothing()).ok() == Some(true));
    }
    c
}
fn folder(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("vs-win-settings-{}-{name}", std::process::id()))
}
fn check(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../.check/win-settings").join(name)
}
