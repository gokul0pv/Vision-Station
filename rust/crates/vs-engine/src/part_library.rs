//! Kinds of part the user has kept once, found again by their look.
//!
//! The network proposes only kinds it was taught. So after it, each kind it
//! found is looked for again by the picture of its best example, and every
//! kind kept in Find parts is remembered as a picture and looked for in every
//! later area. Both are proposals, as the network's own are.
use crate::imio;
use crate::part_finder::clean::Board;
use crate::part_finder::turned::{corners, find_similar, full_turn, part_patch, Look};
use crate::part_finder::{colour, overlaps, type_name, Part, Stop};
use crate::py::Dict;
use crate::{PyErr, PyResult};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};
use vs_cv::ops::{self, AREA};
use vs_cv::{np, Mat};

const MOST: usize = 200;
/// How alike a place must be, 0 to 1. A row of five black parts scored 0.87
/// to 0.97 against one of them.
const LEAST: f64 = 0.85;
/// Smaller pictures match noise; those looked for again must be larger still.
const LEAST_SIDE: i64 = 12;
const COPY_SIDE: i64 = 20;
/// Below this a stricter mark.
const SMALL_SIDE: usize = 40;
const SMALL_LEAST: f64 = 0.88;
/// A picture this big and detailed is a sure match a little lower.
const BIG_SIDE: usize = 60;
const BIG_LEAST: f64 = 0.80;
/// Contrast: a plain patch of board has about 3.
const TEXTURE: f64 = 10.0;
/// A kind the network saw once may be its mistake, unless it is this big and
/// this detailed.
const ONCE_SIDE: i64 = 40;
const ONCE_TEXTURE: f64 = 12.0;
/// Kinds looked for again, and pictures tried for each.
const KINDS: usize = 16;
const LOOKS: usize = 4;

/// The pictures kept, in one folder beside the program.
pub struct Library {
    folder: PathBuf,
    seen: Mutex<HashMap<String, Option<Mat>>>,
}

fn texture(m: &Mat) -> PyResult<f64> {
    Ok(np::std_u8(&ops::gray(m)?))
}
/// How alike two parts' pictures are, any way round.
fn alike(a: &Mat, b: &Mat) -> PyResult<f64> {
    let (a, b) = (ops::gray(a)?, ops::gray(b)?);
    let mut best = 0f64;
    for k in 0..4 {
        let r = ops::rot90(&b, k)?;
        let far = |x: usize, y: usize| (x.max(1) as f64 / y.max(1) as f64).ln().abs() > 0.25;
        if far(r.rows(), a.rows()) || far(r.cols(), a.cols()) {
            continue;
        }
        let r = ops::resize(&r, a.cols() as i32, a.rows() as i32, AREA)?;
        if np::std_u8(&r) < 1.0 || np::std_u8(&a) < 1.0 {
            continue;
        }
        best = best.max(ops::match_template(&a.to_f32(), &r.to_f32(), ops::TM_CCOEFF_NORMED)?.at::<f32>(0, 0) as f64);
    }
    Ok(best)
}
/// Near the four quarter turns: parts lie square to a board, itself placed a
/// little off. All 120 turns took minutes and boxed pads.
fn near_square() -> Vec<i64> {
    let mut v: Vec<i64> = (0..4).flat_map(|q| [-6, -3, 0, 3, 6].map(|d| (q * 90 + d + 360) % 360)).collect();
    v.sort_unstable();
    v
}
fn mark(look: &Mat, least: f64) -> PyResult<f64> {
    let side = look.rows().min(look.cols());
    Ok(if side < SMALL_SIDE { least.max(SMALL_LEAST) } else if side >= BIG_SIDE && texture(look)? >= ONCE_TEXTURE { least.min(BIG_LEAST) } else { least })
}
/// The finds that are not bare board, as the network's are judged.
fn on_board(img: &Mat, area: [f64; 4], found: Vec<Part>) -> PyResult<Vec<Part>> {
    if found.is_empty() {
        return Ok(found);
    }
    let [x, y, w, h] = area.map(crate::py::ri);
    let (x, y) = (x.max(0), y.max(0));
    let (w, h) = (w.min(img.cols() as i64 - x), h.min(img.rows() as i64 - y));
    let seen = img.slice(y, y + h, x, x + w);
    if seen.is_empty() {
        return Ok(vec![]);
    }
    let round = found.iter().map(|f| {
        let c = corners(f.rect.map(|v| v as f64), f.angle)?;
        let side = |k: usize, f: fn(f32, f32) -> f32| c.iter().map(|p| p[k]).reduce(f).unwrap_or(0.0) - [x, y][k] as f32;
        Ok([side(0, f32::min).clamp(0.0, w as f32), side(1, f32::min).clamp(0.0, h as f32),
            side(0, f32::max).clamp(0.0, w as f32), side(1, f32::max).clamp(0.0, h as f32)])
    }).collect::<PyResult<Vec<_>>>()?;
    let board = Board::of(&seen, &round)?;
    Ok(found.into_iter().zip(round).filter(|(_, b)| board.is_part(b)).map(|f| f.0).collect())
}
/// The surest of each type, in the order the types first come.
fn surest(parts: &[Part]) -> Vec<(usize, &Part, usize)> {
    let mut by: Vec<(usize, &Part, usize)> = vec![];
    for p in parts {
        let t = p.kind.unwrap_or(0);
        match by.iter_mut().find(|b| b.0 == t) {
            Some(b) => {
                b.2 += 1;
                if p.score > b.1.score {
                    b.1 = p;
                }
            }
            None => by.push((t, p, 1)),
        }
    }
    by
}

impl Library {
    pub fn at(folder: &Path) -> Library {
        Library { folder: folder.into(), seen: Mutex::default() }
    }
    /// What is kept: id, name, file, w, h, added. Newest last.
    pub fn entries(&self) -> Vec<Dict> {
        let v: Value = std::fs::read(self.folder.join("index.json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
        v["parts"].as_array().into_iter().flatten().filter_map(|e| e.as_object().cloned()).collect()
    }
    fn save(&self, entries: &[Dict]) -> PyResult<()> {
        let failed = |e: std::io::Error| PyErr::new("OSError", format!("{}: {e}", self.folder.display()));
        std::fs::create_dir_all(&self.folder).map_err(failed)?;
        vs_store::atomic::write_json(&self.folder.join("index.json"), &json!({"parts": entries}), Some(2)).map_err(failed)
    }
    pub fn picture(&self, entry: &Dict) -> Option<Mat> {
        let word = |k: &str| entry.get(k).and_then(Value::as_str).unwrap_or("");
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        seen.entry(word("id").into()).or_insert_with(|| imio::imread(&self.folder.join(word("file")), ops::IMREAD_COLOR)).clone()
    }
    /// Remembers the kinds among kept parts, one picture each, unless that
    /// look is there already. How many were added.
    pub fn learn(&self, img: &Mat, parts: &[Part], names: &BTreeMap<usize, String>) -> PyResult<usize> {
        let img = &colour(img)?;
        let kept: Vec<Part> = parts.iter().filter(|p| p.text.is_none()).cloned().collect();
        let mut entries = self.entries();
        let mut added = 0;
        for (t, p, _) in surest(&kept) {
            if p.rect[2].min(p.rect[3]) < LEAST_SIDE {
                continue;
            }
            let pic = part_patch(img, p)?;
            if pic.is_empty() || texture(&pic)? < TEXTURE {
                continue;
            }
            let name = crate::py::strip(names.get(&t).map_or("", String::as_str));
            let mut same = None;
            for (i, e) in entries.iter().enumerate() {
                if let Some(old) = self.picture(e) {
                    if alike(&pic, &old)? >= LEAST {
                        same = Some(i);
                        break;
                    }
                }
            }
            if let Some(i) = same {
                let unnamed = entries[i].get("name").and_then(Value::as_str).is_none_or(str::is_empty);
                if unnamed && !name.is_empty() {
                    entries[i].insert("name".into(), json!(name));
                }
                continue;
            }
            let ms = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |t| t.as_millis());
            let id = format!("p{ms}_{}", entries.len());
            let file = format!("{id}.png");
            let _ = std::fs::create_dir_all(&self.folder);
            if !imio::imwrite(&self.folder.join(&file), &pic, &[], None) {
                continue;
            }
            let when = chrono::Local::now().format("%Y-%m-%d %H:%M:%S").to_string();
            let e = json!({"id": id, "name": name, "file": file, "w": pic.cols(), "h": pic.rows(), "added": when});
            entries.extend(e.as_object().cloned());
            added += 1;
        }
        self.save(&entries[entries.len().saturating_sub(MOST)..])?;
        Ok(added)
    }
    pub fn forget(&self, id: &str) -> PyResult<()> {
        let mut e = self.entries();
        e.retain(|e| e.get("id").and_then(Value::as_str) != Some(id));
        self.save(&e)
    }

    /// Parts the network did not box: copies of each kind it found, and with
    /// `kept` the library's kinds (whose type is None).
    #[allow(clippy::too_many_arguments)]
    pub fn more(&self, img: &Mat, parts: &[Part], area: Option<[f64; 4]>, angle: f64, stop: Stop, kept: bool, any_angle: bool) -> PyResult<Vec<Part>> {
        let img = &colour(img)?;
        let gray = ops::gray(img)?;
        let area = area.unwrap_or([0.0, 0.0, img.cols() as f64, img.rows() as f64]);
        let angles = if any_angle { full_turn() } else { near_square() };
        let search = |picture: &Mat, least: f64| find_similar(&gray, &Look { picture, least: mark(picture, least)?, angles: &angles, stop }, Some(area), angle, 500);
        let free = |found: Vec<Part>, taken: &[Part]| -> PyResult<Vec<Part>> {
            let mut v = vec![];
            for f in found {
                if !overlaps(&f, taken, |v| v > 0.3)? {
                    v.push(f);
                }
            }
            Ok(v)
        };
        let mut out: Vec<Part> = vec![];
        let mut taken = parts.to_vec();
        let mut kinds = surest(parts);
        kinds.sort_by_key(|k| std::cmp::Reverse(k.2));
        for (t, best, count) in kinds.into_iter().take(KINDS) {
            if stop() {
                return Ok(out);
            }
            let once = || -> PyResult<bool> {
                let p = part_patch(img, best)?;
                Ok(best.rect[2].min(best.rect[3]) >= ONCE_SIDE && !p.is_empty() && texture(&p)? >= ONCE_TEXTURE)
            };
            if count < 2 && !once()? {
                continue;
            }
            // each look among the kind's parts: one that no earlier picture
            // of the kind matched is searched for too
            let mut members: Vec<&Part> = parts.iter().filter(|p| p.kind.unwrap_or(0) == t).collect();
            members.sort_by(|a, b| b.score.total_cmp(&a.score));
            let (mut matched, mut added) = (vec![], 0);
            for m in members.into_iter().take(LOOKS) {
                if m.rect[2].min(m.rect[3]) < COPY_SIDE || overlaps(m, &matched, |v| v > 0.3)? {
                    continue;
                }
                let p = part_patch(img, m)?;
                if p.is_empty() || texture(&p)? < TEXTURE {
                    continue;
                }
                let got = search(&p, LEAST)?;
                matched.extend(got.iter().cloned());
                let mut got = on_board(img, area, free(got, &taken)?)?;
                got.sort_by(|a, b| b.score.total_cmp(&a.score));
                // never more than twice the kind's own count: a flood is a
                // picture that matches the board
                got.truncate((2 * count).max(4) - added);
                added += got.len();
                for f in &mut got {
                    f.kind = Some(t);
                    f.how = Some(format!("like {}", type_name(t)));
                }
                out.extend(got.iter().cloned());
                taken.extend(got);
            }
        }
        for e in if kept { self.entries() } else { vec![] } {
            if stop() {
                return Ok(out);
            }
            let Some(p) = self.picture(&e) else { continue };
            let side = p.rows().min(p.cols());
            if (side as i64) < LEAST_SIDE || side as f64 > area[2].min(area[3]) * 1.5 {
                continue;
            }
            let mut got = on_board(img, area, free(search(&p, LEAST)?, &taken)?)?;
            let word = |k: &str| e.get(k).and_then(Value::as_str).unwrap_or("").to_string();
            for f in &mut got {
                (f.kind, f.library, f.name, f.how) = (None, Some(word("id")), word("name"), Some("library".into()));
            }
            out.extend(got.iter().cloned());
            taken.extend(got);
        }
        Ok(out)
    }
}
