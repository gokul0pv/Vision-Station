//! Identical pictures in the projects folder kept once on disk (hard links).
//! Port of `core/dedupe.py`.
use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::UNIX_EPOCH;

const EXT: [&str; 7] = [".png", ".jpg", ".jpeg", ".avif", ".bmp", ".tif", ".tiff"];
const ASIDE: &str = ".dedupe-old";

fn same_bytes(a: &Path, b: &Path) -> bool {
    #[cfg(test)]
    tests::DONE.with_borrow_mut(|d| d.0 += 1);
    let (Ok(fa), Ok(fb)) = (fs::File::open(a), fs::File::open(b)) else { return false };
    let (mut fa, mut fb) = (fa.take(u64::MAX), fb.take(u64::MAX));
    let (mut x, mut y) = (Vec::new(), Vec::new());
    loop {
        x.clear();
        y.clear();
        let nx = fa.by_ref().take(1 << 20).read_to_end(&mut x);
        let ny = fb.by_ref().take(1 << 20).read_to_end(&mut y);
        if nx.is_err() || ny.is_err() || x != y {
            return false;
        }
        if x.is_empty() {
            return true;
        }
    }
}

/// `dup` replaced by a hard link to `keep`; the old file is set aside until the
/// link is in place, so a failure loses nothing.
fn link_over(keep: &Path, dup: &Path) -> bool {
    #[cfg(test)]
    tests::DONE.with_borrow_mut(|d| d.1 += 1);
    let mut aside = dup.as_os_str().to_owned();
    aside.push(ASIDE);
    if fs::rename(dup, &aside).is_err() {
        return false;
    }
    if fs::hard_link(keep, dup).is_err() {
        let _ = fs::rename(&aside, dup);
        return false;
    }
    let _ = fs::remove_file(&aside);
    true
}

/// Which file on disk a name stands for: names with the same answer are linked
/// already.
#[cfg(unix)]
fn file_id(p: &Path) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    let m = fs::metadata(p).ok()?;
    Some((m.dev(), m.ino()))
}
/// The volume's serial number and the file's index on it, as Python's os.stat
/// has them; the content is not opened.
#[cfg(windows)]
fn file_id(p: &Path) -> Option<(u64, u64)> {
    use std::os::windows::{fs::OpenOptionsExt, io::AsRawHandle};
    use windows_sys::Win32::Storage::FileSystem::{GetFileInformationByHandle, BY_HANDLE_FILE_INFORMATION};
    let f = fs::File::options().access_mode(0).open(p).ok()?;
    let mut i = BY_HANDLE_FILE_INFORMATION::default();
    // SAFETY: the handle is open as long as `f`, and `i` is the structure asked for
    let ok = unsafe { GetFileInformationByHandle(f.as_raw_handle(), &mut i) } != 0;
    ok.then_some((i.dwVolumeSerialNumber as u64, (i.nFileIndexHigh as u64) << 32 | i.nFileIndexLow as u64))
}

type Key = (u64, u128, String);

fn walk(dir: &Path, order: &mut Vec<Key>, groups: &mut HashMap<Key, Vec<PathBuf>>) {
    let Ok(entries) = fs::read_dir(dir) else { return };
    let mut below = vec![];
    for e in entries.flatten() {
        let p = e.path();
        let Ok(t) = e.file_type() else { continue };
        if t.is_dir() {
            below.push(p);
            continue;
        }
        let name = e.file_name().to_string_lossy().into_owned();
        if name.ends_with(ASIDE) {
            // left by a pass that was stopped between rename and link
            let text = p.to_string_lossy();
            let orig = PathBuf::from(&text[..text.len() - ASIDE.len()]);
            let _ = if orig.exists() { fs::remove_file(&p) } else { fs::rename(&p, &orig) };
            continue;
        }
        let in_advanced = dir.file_name().is_some_and(|d| d == "advanced");
        if name == "model.pt" && in_advanced && dir.join("model.onnx").is_file() {
            let _ = fs::remove_file(&p);
            continue;
        }
        let low = name.to_lowercase();
        if !EXT.iter().any(|x| low.ends_with(x)) {
            continue;
        }
        let Ok(m) = fs::metadata(&p) else { continue };
        if m.len() < 4096 {
            continue;
        }
        let ns = m.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok());
        let base = low.strip_prefix("advanced_").unwrap_or(&low).to_string();
        let key = (m.len(), ns.map_or(0, |d| d.as_nanos()), base);
        let g = groups.entry(key.clone()).or_default();
        if g.is_empty() {
            order.push(key);
        }
        g.push(p);
    }
    for d in below {
        walk(&d, order, groups);
    }
}

/// (files linked, bytes freed) under root.
pub fn link_duplicates(root: &Path, stop: Option<&AtomicBool>) -> (usize, u64) {
    let stopped = || stop.is_some_and(|s| s.load(Ordering::Relaxed));
    let (mut order, mut groups) = (vec![], HashMap::new());
    walk(root, &mut order, &mut groups);
    let (mut linked, mut freed) = (0, 0);
    for key in order {
        if stopped() {
            break;
        }
        let mut files: Vec<((u64, u64), Vec<PathBuf>)> = vec![];
        let names = groups.remove(&key).unwrap_or_default();
        if names.len() < 2 {
            continue;
        }
        for p in names {
            let Some(id) = file_id(&p) else { continue };
            match files.iter_mut().find(|f| f.0 == id) {
                Some(f) => f.1.push(p),
                None => files.push((id, vec![p])),
            }
        }
        files.sort_by_key(|f| std::cmp::Reverse(f.1.len()));
        let Some((first, rest)) = files.split_first() else { continue };
        for (_, names) in rest {
            if stopped() {
                break;
            }
            if !same_bytes(&first.1[0], &names[0]) {
                continue;
            }
            linked += names.iter().filter(|d| link_over(&first.1[0], d)).count();
            freed += key.0;
        }
    }
    (linked, freed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::time::Duration;
    thread_local! {
        /// pairs of files read, files linked
        pub static DONE: RefCell<(usize, usize)> = const { RefCell::new((0, 0)) };
    }

    #[test]
    fn linked_files_are_neither_read_nor_linked_again() {
        let root = std::env::temp_dir().join(format!("vs-dedupe-{}", std::process::id()));
        let names = ["a/ok/p.png", "b/ok/p.png", "c/ok/advanced_P.png"].map(|n| root.join(n));
        let put = |p: &Path, byte: u8| {
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, vec![byte; 5000]).unwrap();
            fs::File::options().write(true).open(p).unwrap().set_modified(UNIX_EPOCH + Duration::from_secs(1_700_000_000)).unwrap();
        };
        names.iter().for_each(|p| put(p, 7));
        let pass = || (link_duplicates(&root, None), DONE.take());
        assert_eq!(pass(), ((2, 10_000), (2, 2)));
        assert_eq!(file_id(&names[0]), file_id(&names[2]));
        assert_eq!(pass(), ((0, 0), (0, 0)), "the second pass");
        // a new copy: it alone is read; another picture of that size and time stays
        put(&root.join("d/ok/p.png"), 7);
        put(&root.join("e/ok/p.png"), 8);
        assert_eq!(pass(), ((1, 5_000), (2, 1)));
        assert_ne!(file_id(&names[0]), file_id(&root.join("e/ok/p.png")));
        assert_eq!(pass().1, (1, 0), "the other picture is read, nothing linked");
        fs::remove_dir_all(&root).unwrap();
    }
}
