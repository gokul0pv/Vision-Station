//! Pictures on disk where the port differs from Python on purpose (decided
//! 24 December 2026): Python writes into the file that is there and
//! counts a picture as written whatever became of it.
use serde_json::json;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};
use vs_cv::{ops, Mat};
use vs_engine::{imio, ResultImageWriter};
use vs_store::dedupe::link_duplicates;

fn folder(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("vs-files-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}
/// Too varied to be packed under the 4 KB that `link_duplicates` leaves alone.
fn picture(seed: u32) -> Mat {
    let mut n = seed;
    let v: Vec<u8> = (0..60 * 80 * 3).map(|_| { n = n.wrapping_mul(1_103_515_245).wrapping_add(12_345); (n >> 16) as u8 }).collect();
    Mat::from_slice(60, 80, 3, &v)
}
fn seen(p: &std::path::Path) -> Vec<u8> {
    imio::imread(p, ops::IMREAD_COLOR).unwrap().to_vec::<u8>()
}

#[test]
fn a_new_reference_leaves_the_copied_job_its_own() {
    for ext in ["png", "avif"] {
        let d = folder(&format!("linked-{ext}"));
        let [a, b] = ["a", "b"].map(|j| d.join(j).join(format!("reference.{ext}")));
        let old = SystemTime::now() - Duration::from_secs(60);
        for p in [&a, &b] {
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            assert!(imio::imwrite(p, &picture(1), &[imio::AVIF_QUALITY, 90], None));
            std::fs::File::options().write(true).open(p).unwrap().set_modified(old).unwrap();
        }
        assert_eq!(link_duplicates(&d, None).0, 1, "the copies are one file");
        let first = seen(&a);
        assert!(imio::imwrite(&b, &picture(2), &[imio::AVIF_QUALITY, 90], None));
        assert_eq!(seen(&a), first, "{ext}: the other job's reference changed too");
        assert_ne!(seen(&b), first);
        std::fs::remove_dir_all(d).unwrap();
    }
}
#[test]
fn a_picture_that_cannot_be_written_leaves_nothing_behind() {
    let d = folder("refused");
    std::fs::create_dir(d.join("reference.png")).unwrap();
    assert!(!imio::imwrite(&d.join("reference.png"), &picture(1), &[], None));
    assert_eq!(std::fs::read_dir(&d).unwrap().count(), 1);
    std::fs::remove_dir_all(d).unwrap();
}
/// The marked picture is written, the original not: the first is told as
/// written, the second as not, and the result does not count as kept.
#[test]
fn a_result_picture_that_was_not_written_is_said() {
    let d = folder("said");
    let w = Arc::new(ResultImageWriter::default());
    let (told, failed): (Arc<Mutex<Vec<PathBuf>>>, Arc<Mutex<Vec<String>>>) = Default::default();
    let (t, f) = (told.clone(), failed.clone());
    w.on_written(move |p| t.lock().unwrap().extend_from_slice(p));
    w.on_failed(move |why| f.lock().unwrap().push(why.into()));
    // a folder where the original should go, made just before it is written
    let me = Arc::downgrade(&w);
    w.set_info(Some(Arc::new(move || {
        std::fs::create_dir_all(&me.upgrade()?.last_submitted()[1]).unwrap();
        None
    })));
    let good = Arc::new(json!({"verdict": "PASS", "tools": []}));
    w.configure(json!({"folder": d, "format": "png", "clean_good": false, "annotated": true, "original": true}).as_object().unwrap());
    let marked = w.submit(Some(&picture(1)), good.clone(), "job", None).unwrap();
    assert!(w.flush(Duration::from_secs(20)));
    let clean = w.last_submitted()[1].clone();
    assert_eq!(*told.lock().unwrap(), [marked.clone()]);
    assert_eq!((w.written(), w.last_paths()), (0, vec![marked]));
    let why = w.last_error();
    assert!(why.contains(&*clean.to_string_lossy()), "{why:?}");
    assert_eq!(*failed.lock().unwrap(), [why]);
    // the next one is written: all is well again
    w.set_info(None);
    std::thread::sleep(Duration::from_millis(5));
    w.submit(Some(&picture(1)), good, "job", None).unwrap();
    assert!(w.flush(Duration::from_secs(20)));
    assert_eq!((w.written(), w.last_error()), (1, String::new()));
    std::fs::remove_dir_all(d).unwrap();
}
/// Python drops the oldest item waiting, whatever it is, and says nothing: a
/// picture taken back with Undo stays, and nobody hears of the missing ones.
#[test]
fn a_disk_too_slow_loses_pictures_only_and_says_so() {
    let d = folder("slow");
    let taken_back = d.join("taken-back.png");
    std::fs::write(&taken_back, b"x").unwrap();
    let w = ResultImageWriter::new(2);
    let failed: Arc<Mutex<Vec<String>>> = Default::default();
    let f = failed.clone();
    w.on_failed(move |why| f.lock().unwrap().push(why.into()));
    // the writer stands at the first picture until it is let go
    let (at_work, working) = std::sync::mpsc::channel();
    let (let_go, go) = std::sync::mpsc::channel::<()>();
    let (at_work, go) = (Mutex::new(at_work), Mutex::new(go));
    w.set_info(Some(Arc::new(move || {
        let _ = at_work.lock().unwrap().send(());
        let _ = go.lock().unwrap().recv_timeout(Duration::from_secs(20));
        None
    })));
    w.configure(json!({"folder": d, "format": "png", "clean_good": false, "annotated": false, "original": true}).as_object().unwrap());
    let part = || {
        std::thread::sleep(Duration::from_millis(5));
        w.submit(Some(&picture(1)), json!({"verdict": "PASS", "tools": []}), "job", None).unwrap()
    };
    let first = part();
    working.recv_timeout(Duration::from_secs(20)).unwrap();
    w.discard(std::slice::from_ref(&taken_back));
    let parts = [part(), part(), part()];
    drop(let_go);
    assert!(w.flush(Duration::from_secs(20)));
    assert!(!taken_back.exists(), "the picture taken back is still there");
    assert_eq!((w.dropped(), w.written()), (2, 2));
    assert_eq!([&first, &parts[0], &parts[1], &parts[2]].map(|p| p.exists()), [true, false, false, true]);
    assert_eq!(*failed.lock().unwrap(), ["the disk is too slow: 2 pictures were not saved"]);
    std::fs::remove_dir_all(d).unwrap();
}
