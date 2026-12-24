//! `--check`: a report on this installation in logs/check.txt: what is there,
//! whether the graphics card is used, and a real text read, part search and
//! camera opened. For the packaged program, which has no console.
use std::fmt::Write;
use std::time::Instant;
use vs_camera::PylonCamera;
use vs_cv::ops;
use vs_engine::{imio, infer, part_finder, paths, reader};
use vs_station::{settings, Settings};

pub fn run() -> i32 {
    crate::apply_device();
    let settings = Settings::open(&settings::default_path());
    let (text, runs) = report(&settings);
    println!("{text}");
    let file = paths::logs().join("check.txt");
    if let Err(e) = std::fs::create_dir_all(paths::logs()).and_then(|()| std::fs::write(&file, &text)) {
        eprintln!("{}: {e}", file.display());
        return 1;
    }
    i32::from(!runs)
}

/// The report, and whether the program can run at all.
pub fn report(kept: &Settings) -> (String, bool) {
    let (mut s, runs) = vs_package::preflight::look(vs_camera::system().unavailable()).report();
    let gpu = || infer::gpu_providers().into_iter().map(String::from).collect();
    let _ = writeln!(s, "\nThis PC\n  {}", vs_os::profile::current(gpu).0.describe().replace('\n', "\n  "));
    s += "\nEngines\n";
    engines(&mut s);
    camera(&mut s, kept);
    (s, runs)
}

fn engines(s: &mut String) {
    let gpu = infer::gpu_providers();
    let _ = writeln!(s, "  GPU providers: {}", if gpu.is_empty() { "none".into() } else { gpu.join(", ") });
    let demo = ["demo", "projects"].map(|d| paths::home().join(d).join("demo_led_panel/reference.png"));
    let Some((demo, img)) = demo.iter().find_map(|p| Some((p, imio::imread(p, ops::IMREAD_COLOR)?))) else {
        let _ = writeln!(s, "  demo picture missing: {}", demo[0].display());
        return;
    };
    let _ = match reader::read(&img, "auto", true) {
        Ok(l) => {
            let words: Vec<_> = l.iter().take(5).map(|l| l.text.as_str()).collect();
            writeln!(s, "  text read on the demo: {words:?}  ({})", reader::status().0.unwrap_or("not available"))
        }
        Err(e) => writeln!(s, "  text NOT read on {}: {e}", demo.display()),
    };
    let _ = match part_finder::find(&img, Default::default(), None) {
        Ok(f) => writeln!(s, "  part finder: {} parts in {:.0} ms on {}", f.parts.len(), f.ms, f.device),
        Err(e) => writeln!(s, "  part finder did NOT run: {e}"),
    };
}

/// The camera driver and, when an address is set under Settings > Camera or a
/// camera is found, a real open and one picture.
fn camera(s: &mut String, kept: &Settings) {
    let b = vs_camera::system();
    if let Some(why) = b.unavailable() {
        let _ = writeln!(s, "  camera driver (Basler pylon): NOT LOADED - {why}");
        return;
    }
    s.push_str("  camera driver (Basler pylon): loaded\n");
    let address = kept.camera(0).map(|c| c.address.trim().to_string()).unwrap_or_default();
    if cfg!(windows) {
        let _ = writeln!(s, "  firewall rule for {}: {}", vs_light::firewall::program().file_name().unwrap_or_default().to_string_lossy(), match vs_light::firewall::has_rule(None) {
            Some(true) => "yes",
            Some(false) => "NO - GigE pictures are blocked (Settings > Camera > Allow)",
            None => "unknown",
        });
    }
    let found = vs_camera::list_devices(&*b).unwrap_or_default();
    let names: Vec<_> = found.iter().map(|d| format!("{} {}", d["model"].as_str().unwrap_or(""), d["ip"].as_str().unwrap_or(""))).collect();
    let _ = writeln!(s, "  cameras discovery finds: {}", if names.is_empty() { "none".into() } else { names.join(", ") });
    if address.is_empty() && found.is_empty() {
        s.push_str("  no camera address set and none found: nothing opened\n");
        return;
    }
    let shown = if address.is_empty() { "0" } else { &address };
    let start = Instant::now();
    let mut cam = PylonCamera::new(b, 0, &address);
    let got = cam.open().and_then(|info| {
        cam.start()?;
        Ok((info, cam.grab(5000)?))
    });
    let _ = match got {
        Ok((info, frame)) => {
            let size = frame.as_ref().map_or("NOT grabbed".into(), |f| format!("{}x{}", f.cols(), f.rows()));
            let word = |k: &str| info.get(k).and_then(|v| v.as_str()).unwrap_or("").to_string();
            let _ = writeln!(s, "  camera {shown} opened: {} {}, frame {size} in {:.1} s", word("model"), word("serial"), start.elapsed().as_secs_f64());
            if frame.is_none() {
                let _ = writeln!(s, "    grab: {}", cam.last_grab_error().unwrap_or("no frame arrived"));
            }
            Ok(())
        }
        Err(e) => writeln!(s, "  camera {shown} did NOT open: {e}"),
    };
    cam.close();
}
