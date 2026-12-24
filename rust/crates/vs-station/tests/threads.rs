//! Many threads at once: nothing waits for ever, events come one at a time and
//! in order with no lock held, and the station ends cleanly.
use serde_json::json;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::channel;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use vs_cv::Mat;
use vs_engine::imio;
use vs_light::reader::Outside;
use vs_light::{Env, Light, RealClock};
use vs_station::{Controller, Event, FirstPicture, Said, Settings, Setup};

fn picture() -> Mat {
    let mut v = vec![200u8; 120 * 160 * 3];
    for y in 30..80 {
        for x in 40..100 {
            v[(y * 160 + x) * 3..][..3].fill(((x * 7 + y * 13) % 90) as u8);
        }
    }
    Mat::from_slice(120, 160, 3, &v)
}
fn station(name: &str) -> (Controller, PathBuf) {
    let root = std::env::temp_dir().join(format!("vs-threads-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    for s in ["a", "b"] {
        let f = root.join("app/sides").join(s);
        std::fs::create_dir_all(f.join("models")).unwrap();
        imio::imwrite(&f.join("reference.png"), &picture(), &[], None);
        let spec = json!({"id": s, "name": s, "tools": [{"id": "sharpness_1", "type": "sharpness", "params": {"roi": [30, 20, 80, 70]}}]});
        std::fs::write(f.join("project.json"), spec.to_string()).unwrap();
    }
    std::fs::write(root.join("app/job.json"), json!({"name": "App", "sides": [{"id": "a", "name": "A"}, {"id": "b", "name": "B"}]}).to_string()).unwrap();
    (start(&root), root)
}
fn start(root: &Path) -> Controller {
    let nothing: vs_light::port::Opener = Arc::new(|_| Err("no port".into()));
    let light = Light::with(Env { opener: nothing.clone(), clock: Arc::new(RealClock), log: Arc::new(|_| {}) });
    let mut setup = Setup::new(root, Arc::new(Settings::in_memory()));
    setup.start_camera = Arc::new(|i, _| panic!("a test asked for this computer's camera {i}"));
    setup.light = light;
    setup.scanner = Outside { opener: nothing, ports: Arc::new(Vec::new), clock: Arc::new(RealClock) };
    Controller::new(setup).unwrap()
}
/// Fails instead of hanging.
fn within(s: u64, what: &str, f: impl FnOnce() + Send + 'static) {
    let (tx, rx) = channel();
    let t = std::thread::spawn(move || {
        f();
        let _ = tx.send(());
    });
    match rx.recv_timeout(Duration::from_secs(s)) {
        Ok(()) => t.join().unwrap(),
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => std::panic::resume_unwind(t.join().unwrap_err()),
        Err(_) => panic!("{what}: still waiting after {s} s"),
    }
}
fn until(what: &str, f: impl Fn() -> bool) {
    let t0 = Instant::now();
    while !f() {
        assert!(t0.elapsed().as_secs() < 20, "{what}");
        std::thread::sleep(Duration::from_millis(2));
    }
}

#[test]
fn a_listener_may_ask_and_command_from_any_thread() {
    within(60, "a listener", || {
        let (c, root) = station("listener");
        let (inside, most, heard) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let (me, i, m, h) = (c.clone(), inside.clone(), most.clone(), heard.clone());
        c.listen(move |e| {
            m.fetch_max(i.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
            h.fetch_add(1, Ordering::SeqCst);
            // another thread gets everything while this one is being told
            let other = me.clone();
            let (tx, rx) = channel();
            std::thread::spawn(move || {
                let _ = tx.send((other.job("app/a").is_some(), other.view().jobs.len()));
            });
            assert!(rx.recv_timeout(Duration::from_secs(10)).is_ok(), "a lock is held while a window is told");
            if matches!(e, Event::Result { .. }) {
                me.reset_counts();
                me.job("app/b");
            }
            i.fetch_sub(1, Ordering::SeqCst);
        });
        for _ in 0..5 {
            c.run_once();
            assert!(c.wait(Duration::from_secs(20)));
        }
        until("told of the runs", || heard.load(Ordering::SeqCst) > 10 && inside.load(Ordering::SeqCst) == 0);
        assert_eq!(most.load(Ordering::SeqCst), 1, "told one at a time");
        let _ = std::fs::remove_dir_all(root);
    });
}

#[test]
fn many_threads_at_once_and_the_last_view_is_the_true_one() {
    within(90, "many threads", || {
        let (c, root) = station("many");
        let last = Arc::new(Mutex::new(None));
        let (l, me) = (last.clone(), c.clone());
        c.listen(move |e| {
            if let Event::Changed(v) = e {
                *l.lock().unwrap() = Some(v);
                me.view();
            }
        });
        std::thread::scope(|s| {
            for n in 0..8 {
                let c = c.clone();
                s.spawn(move || {
                    let pid = if n % 2 == 0 { "app/a" } else { "app/b" };
                    for k in 0..25 {
                        match (n + k) % 9 {
                            0 => c.run_once(),
                            1 => drop(c.add_tool(pid, "sharpness", None)),
                            2 => drop(c.undo(pid)),
                            3 => drop(c.redo(pid)),
                            4 => c.toggle_tool(pid, "sharpness_1"),
                            5 => drop(c.save_job(pid)),
                            6 => c.start_continuous(None),
                            7 => c.stop(),
                            _ => drop(c.preview(pid)),
                        }
                        assert_eq!(c.view().jobs.len(), 2);
                    }
                });
            }
        });
        c.stop();
        assert!(c.wait(Duration::from_secs(30)));
        until("the last view told is the one shown", || last.lock().unwrap().as_ref().is_some_and(|v| **v == *c.view()));
        // what is shown, kept and on disk are the same recipe
        assert!(c.save_all());
        for (pid, side) in [("app/a", "a"), ("app/b", "b")] {
            let disk: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(root.join("app/sides").join(side).join("project.json")).unwrap()).unwrap();
            assert_eq!(disk["tools"], c.job(pid).unwrap().spec["tools"]);
        }
        let _ = std::fs::remove_dir_all(root);
    });
}

#[test]
fn events_come_in_the_order_they_happened() {
    within(60, "order", || {
        let (c, root) = station("order");
        let said = Arc::new(Mutex::new(vec![]));
        let (s, me) = (said.clone(), c.clone());
        c.listen(move |e| match e {
            Event::Status { text, .. } if text.starts_with('n') => {
                // what a listener sets off comes after what it is told now
                if let Some(k) = text.strip_prefix("n ").and_then(|t| t.parse::<i32>().ok()).filter(|k| k % 10 == 0) {
                    me.status(&format!("nested {k}"), 0);
                }
                s.lock().unwrap().push(text);
            }
            Event::Result { pid, .. } => s.lock().unwrap().push(pid),
            Event::RunFinished => s.lock().unwrap().push("finished".into()),
            _ => {}
        });
        for k in 0..200 {
            c.status(&format!("n {k}"), 0);
        }
        let got = said.lock().unwrap().clone();
        let plain: Vec<_> = got.iter().filter(|t| !t.starts_with("nested")).cloned().collect();
        assert_eq!(plain, (0..200).map(|k| format!("n {k}")).collect::<Vec<_>>());
        for k in (0..200).step_by(10) {
            let at = |t: String| got.iter().position(|g| *g == t).unwrap();
            assert!(at(format!("nested {k}")) > at(format!("n {k}")));
        }
        said.lock().unwrap().clear();
        for _ in 0..10 {
            c.run_once();
            assert!(c.wait(Duration::from_secs(20)));
        }
        until("ten runs told", || said.lock().unwrap().iter().filter(|s| *s == "finished").count() == 10);
        for run in said.lock().unwrap().chunks(3) {
            assert_eq!(run, ["app/a", "app/b", "finished"]);
        }
        let _ = std::fs::remove_dir_all(root);
    });
}

#[test]
fn a_window_that_panics_stops_nothing() {
    within(30, "a panic", || {
        let (c, root) = station("panic");
        let n = Arc::new(AtomicUsize::new(0));
        let k = n.clone();
        c.listen(|e| assert!(!matches!(e, Event::Status { .. }), "on purpose"));
        c.listen(move |_| {
            k.fetch_add(1, Ordering::SeqCst);
        });
        c.status("one", 0);
        c.status("two", 0);
        // another thread may be the one that tells just now
        until("the second window hears both", || n.load(Ordering::SeqCst) >= 2);
        c.run_once();
        assert!(c.wait(Duration::from_secs(20)));
        let _ = std::fs::remove_dir_all(root);
    });
}

#[test]
fn it_ends_cleanly_in_the_middle_of_a_continuous_run() {
    within(60, "the end", || {
        for asked_from_a_window in [false, true] {
            let (c, root) = station(if asked_from_a_window { "end2" } else { "end1" });
            let alive = Arc::new(());
            let (closed, a, runs) = (Arc::new(AtomicBool::new(false)), alive.clone(), Arc::new(AtomicUsize::new(0)));
            let (done, n) = (closed.clone(), runs.clone());
            c.listen(move |e| {
                let _ = &a;
                if matches!(e, Event::Result { .. }) {
                    assert!(!done.load(Ordering::SeqCst), "a result after the end");
                    n.fetch_add(1, Ordering::SeqCst);
                }
            });
            c.start_continuous(None);
            until("runs", || runs.load(Ordering::SeqCst) >= 4);
            let t0 = Instant::now();
            if asked_from_a_window {
                let other = c.clone();
                std::thread::spawn(move || assert_eq!(other.close(&Said::nothing()), Ok(true))).join().unwrap();
            } else {
                assert_eq!(c.close(&Said::nothing()), Ok(true));
            }
            assert!(t0.elapsed().as_secs() < 10);
            closed.store(true, Ordering::SeqCst);
            assert!(!c.view().running && !c.view().continuous);
            std::thread::sleep(Duration::from_millis(500));
            // every run is in the results log
            drop(c);
            until("the station's threads are gone", || Arc::strong_count(&alive) == 1);
            // and the folder is free for another
            let again = start(&root);
            let logged: i64 = again.history(None).jobs.iter().map(|j| j.total).sum();
            assert_eq!(logged as usize, runs.load(Ordering::SeqCst));
            drop(again);
            let _ = std::fs::remove_dir_all(root);
        }
    });
}

/// Python counts a picture the disk refused as written and nobody is told
/// (repaired here, 24 December 2026).
#[test]
fn a_result_picture_not_saved_is_said() {
    within(60, "the word about a picture", || {
        let (c, root) = station("refused");
        let said = Arc::new(Mutex::new(vec![]));
        let s = said.clone();
        c.listen(move |e| {
            if let Event::Status { text, .. } = e {
                s.lock().unwrap().push(text);
            }
        });
        let to = root.join("pictures");
        let mut cfg = c.settings().results();
        cfg.insert("folder".into(), json!(to));
        c.apply_results(&cfg).unwrap();
        // the folder is gone when the first picture comes
        std::fs::remove_dir_all(&to).unwrap();
        std::fs::write(&to, "a file of that name").unwrap();
        c.run_once();
        assert!(c.wait(Duration::from_secs(20)));
        until("said", || said.lock().unwrap().iter().any(|t| t.starts_with("Result picture not saved: ")));
        let _ = std::fs::remove_dir_all(root);
    });
}
/// Python leaves the folder of a job it could not finish (repaired here,
/// 24 December 2026).
#[test]
fn a_new_job_that_cannot_be_written_leaves_nothing() {
    within(60, "a new job", || {
        let (c, root) = station("halfmade");
        // no picture file has two channels: refused like a full disk
        let first = FirstPicture { image: Mat::from_slice(4, 4, 2, &[0u8; 32]), extra: Default::default(), message: String::new() };
        assert!(matches!(c.add_job("New", &first, &Said::default()), Ok(None)));
        assert!(!root.join("app/sides/new").exists(), "the job's folder is left");
        assert!(matches!(c.new_application("Other", &first, &Said::default()), Ok(None)));
        assert!(!root.join("other").exists(), "the application's folder is left");
        let _ = std::fs::remove_dir_all(root);
    });
}
