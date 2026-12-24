//! Picture files, on any path, and the small note kept inside them (the light
//! a camera picture was taken at).
use crate::avif;
use crate::py::Dict;
use serde_json::Value;
use std::path::Path;
use vs_cv::{ops, Mat};

/// `imwrite` parameter: AVIF quality, 0 to 100.
pub const AVIF_QUALITY: i32 = 0x7A51;
const KEY: &[u8] = b"VisionStation";
const NOTE: &str = "VisionStation:";
const PNG: &[u8] = &[0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];

/// The picture, or None when it cannot be read.
pub fn imread(path: &Path, flags: i32) -> Option<Mat> {
    let data = std::fs::read(path).ok()?;
    if is_avif(&data) {
        let m = avif::decode(&data)?;
        return if flags == ops::IMREAD_GRAY { ops::gray(&m).ok() } else { Some(m) };
    }
    if data.is_empty() { None } else { ops::imdecode(&data, flags) }
}
pub fn is_avif(head: &[u8]) -> bool {
    head.len() >= 12 && &head[4..8] == b"ftyp" && matches!(&head[8..12], b"avif" | b"avis")
}

/// True when the file was written.
pub fn imwrite(path: &Path, img: &Mat, params: &[i32], info: Option<&Dict>) -> bool {
    save(path, img, params, info).is_ok()
}
/// `imwrite` that says why not.
pub fn save(path: &Path, img: &Mat, params: &[i32], info: Option<&Dict>) -> Result<(), String> {
    let ext = path.extension().map_or("png".into(), |e| e.to_string_lossy().into_owned());
    let info = info.filter(|i| !i.is_empty());
    if ext.eq_ignore_ascii_case("avif") {
        const OPENCV_KEY: i32 = 512;
        let set = params.chunks_exact(2).rev().find(|p| [AVIF_QUALITY, OPENCV_KEY].contains(&p[0]));
        let exif = info.map(|i| avif::exif_with(&format!("{NOTE}{}", text_of(i))));
        let colour = if img.is_colour() { Ok(img.clone()) } else { ops::cvt(img, ops::GRAY2BGR) };
        let data = colour.ok().and_then(|m| avif::encode(&m, set.map_or(55, |p| p[1]), exif));
        return put(path, &data.ok_or("the picture could not be packed as AVIF")?);
    }
    let mut data = ops::imencode(&format!(".{ext}"), img, params).map_err(|e| e.to_string())?;
    if let Some(i) = info {
        data = with_info(data, i);
    }
    put(path, &data)
}
/// Never into a file that is there, as Python does: `vs_store::dedupe` makes
/// equal pictures of several jobs one file, and all of them would change.
fn put(path: &Path, data: &[u8]) -> Result<(), String> {
    let done = if path.exists() {
        vs_store::atomic::write_bytes(path, data)
    } else {
        std::fs::write(path, data).inspect_err(|_| _ = std::fs::remove_file(path)) // no cut-off picture on a full disk
    };
    done.map_err(|e| e.to_string())
}

/// `json.dumps(info, separators=(",", ":"))`: plain text, no spaces.
fn text_of(info: &Dict) -> String {
    ascii(&Value::Object(info.clone()).to_string())
}
fn with_info(d: Vec<u8>, info: &Dict) -> Vec<u8> {
    let text = text_of(info);
    if d.starts_with(PNG) && d.len() > 33 {
        let mut body = b"tEXt".to_vec();
        body.extend(KEY);
        body.push(0);
        body.extend(text.as_bytes());
        let mut out = d[..33].to_vec();
        out.extend((body.len() as u32 - 4).to_be_bytes());
        out.extend(&body);
        out.extend(crc32fast::hash(&body).to_be_bytes());
        out.extend(&d[33..]);
        return out;
    }
    let com = [KEY, b":", text.as_bytes()].concat();
    if d.starts_with(&[0xFF, 0xD8]) && com.len() + 2 < 65536 {
        let mut out = vec![0xFF, 0xD8, 0xFF, 0xFE];
        out.extend((com.len() as u16 + 2).to_be_bytes());
        out.extend(&com);
        out.extend(&d[2..]);
        return out;
    }
    d
}
fn ascii(s: &str) -> String {
    let mut o = String::new();
    for c in s.chars() {
        if c.is_ascii() {
            o.push(c);
        } else {
            for u in c.encode_utf16(&mut [0; 2]) {
                o += &format!("\\u{u:04x}");
            }
        }
    }
    o
}

/// The note `imwrite` kept, empty when there is none.
pub fn read_info(path: &Path) -> Dict {
    use std::io::Read;
    let mut head = vec![];
    let read = std::fs::File::open(path).and_then(|f| f.take(65536).read_to_end(&mut head));
    if read.is_err() {
        return Dict::new();
    }
    if is_avif(&head) {
        let text = std::fs::read(path).ok().and_then(|d| avif::description(&d)).unwrap_or_default();
        return text.strip_prefix(NOTE).and_then(|t| serde_json::from_str(t).ok()).unwrap_or_default();
    }
    find_info(&head).and_then(|t| serde_json::from_slice(t).ok()).unwrap_or_default()
}
fn find_info(h: &[u8]) -> Option<&[u8]> {
    let be = |b: &[u8]| b.iter().fold(0usize, |n, v| n << 8 | *v as usize);
    if h.starts_with(PNG) {
        let mut i = 8;
        while i + 8 <= h.len() {
            let n = be(&h[i..i + 4]);
            match &h[i + 4..i + 8] {
                b"tEXt" => {
                    let b = h.get(i + 8..(i + 8 + n).min(h.len()))?;
                    let cut = b.iter().position(|v| *v == 0)?;
                    if &b[..cut] == KEY {
                        return Some(&b[cut + 1..]);
                    }
                }
                b"IDAT" => return None,
                _ => {}
            }
            i += 12 + n;
        }
    } else if h.starts_with(&[0xFF, 0xD8]) {
        let tag = [KEY, b":"].concat();
        let mut i = 2;
        while i + 4 <= h.len() && h[i] == 0xFF {
            let (kind, n) = (h[i + 1], be(&h[i + 2..i + 4]));
            let b = h.get(i + 4..(i + 2 + n).min(h.len())).unwrap_or(&[]);
            if kind == 0xFE && b.starts_with(&tag) {
                return Some(&b[tag.len()..]);
            }
            if kind == 0xDA {
                return None;
            }
            i += 2 + n;
        }
    }
    None
}
