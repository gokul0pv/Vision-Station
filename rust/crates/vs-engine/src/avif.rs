//! AVIF pictures: OpenCV is built without them. Written by `rav1e` as
//! Python's Pillow writes them (4:2:0, full range, BT.601, the same base
//! quantiser for a quality), read by `rav1d`. Both are Rust and need no
//! assembler to build.
use rav1d::include::dav1d::{data::Dav1dData, dav1d::{Dav1dContext, Dav1dSettings}, headers as h, picture::Dav1dPicture};
use rav1d::src::lib as av1;
use rav1e::prelude as enc;
use std::mem::MaybeUninit;
use std::ptr::NonNull;
use vs_cv::Mat;

/// rav1e's fastest for camera pictures: with 20 megapixels each step down takes
/// twice as long. Small ones can afford files as small as Python's.
const SPEED: u8 = 10;
const SPEED_SMALL: u8 = 8;
const SMALL: usize = 3_000_000;

// ---------------------------------------------------------------- writing
/// The base quantiser libavif and aom take for a quality of 0 to 100.
fn quantiser(quality: i32) -> usize {
    let q = ((100 - quality.clamp(0, 100)) * 63 + 50) / 100;
    match q {
        62 => 249,
        63 => 255,
        q => q as usize * 4,
    }
}
/// A BGR picture's planes: Y for each pixel, Cb and Cr for each two by two.
fn to_yuv(m: &Mat) -> [Vec<u8>; 3] {
    let (w, h) = (m.cols(), m.rows());
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    let (mut y, mut u, mut v) = (vec![0u8; w * h], vec![0u8; cw * ch], vec![0u8; cw * ch]);
    let mut sums = vec![[0u32; 4]; cw];
    for r in 0..h {
        for (x, (p, o)) in m.row::<u8>(r).chunks_exact(3).zip(&mut y[r * w..]).enumerate() {
            let q = [p[0] as u32, p[1] as u32, p[2] as u32];
            *o = ((7471 * q[0] + 38470 * q[1] + 19595 * q[2] + 32768) >> 16) as u8;
            let s = &mut sums[x / 2];
            (0..3).for_each(|k| s[k] += q[k]);
            s[3] += 1;
        }
        if r % 2 == 1 || r + 1 == h {
            for (x, s) in sums.iter_mut().enumerate() {
                let [b, g, r2] = [s[0], s[1], s[2]].map(|t| t as f32 / s[3] as f32);
                let put = |t: f32| (t + 128.5).clamp(0.0, 255.0) as u8;
                u[r / 2 * cw + x] = put(-0.168_736 * r2 - 0.331_264 * g + 0.5 * b);
                v[r / 2 * cw + x] = put(0.5 * r2 - 0.418_688 * g - 0.081_312 * b);
                *s = [0; 4];
            }
        }
    }
    [y, u, v]
}
/// `exif`: a whole TIFF block to keep inside.
pub fn encode(bgr: &Mat, quality: i32, exif: Option<Vec<u8>>) -> Option<Vec<u8>> {
    let (w, h) = (bgr.cols(), bgr.rows());
    if bgr.channels() != 3 || w == 0 || h == 0 || w > 65535 || h > 65535 {
        return None;
    }
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let q = quantiser(quality);
    let mut c = enc::EncoderConfig::with_speed_preset(if w * h > SMALL { SPEED } else { SPEED_SMALL });
    c.tune = enc::Tune::Psnr;
    // for films, and a filter that changes a camera picture by 0.04 dB
    c.speed_settings.scene_detection_mode = enc::SceneDetectionSpeed::None;
    c.speed_settings.rdo_lookahead_frames = 1;
    c.speed_settings.cdef = w * h <= SMALL;
    (c.width, c.height, c.quantizer, c.min_quantizer) = (w, h, q, q as u8);
    c.time_base = enc::Rational::new(1, 1);
    c.chroma_sampling = enc::ChromaSampling::Cs420;
    c.pixel_range = enc::PixelRange::Full;
    c.color_description = Some(enc::ColorDescription {
        color_primaries: enc::ColorPrimaries::BT709, transfer_characteristics: enc::TransferCharacteristics::SRGB,
        matrix_coefficients: enc::MatrixCoefficients::BT601,
    });
    c.still_picture = true;
    (c.min_key_frame_interval, c.max_key_frame_interval) = (0, 0);
    c.tiles = cores.min(w * h / (256 * 256)).max(1);
    let mut x: enc::Context<u8> = enc::Config::new().with_encoder_config(c).with_threads(cores).new_context().ok()?;
    let mut f = x.new_frame();
    for (p, (data, wide)) in f.planes.iter_mut().zip(to_yuv(bgr).iter().zip([w, w.div_ceil(2), w.div_ceil(2)])) {
        p.copy_from_raw_u8(data, wide, 1);
    }
    x.send_frame(f).ok()?;
    x.flush();
    let mut av1 = vec![];
    loop {
        match x.receive_packet() {
            Ok(p) => av1.extend(p.data),
            Err(enc::EncoderStatus::Encoded) => {}
            Err(enc::EncoderStatus::LimitReached) => break,
            Err(_) => return None,
        }
    }
    let mut file = avif_serialize::Aviffy::new();
    file.set_width(w as u32).set_height(h as u32).set_bit_depth(8).set_seq_profile(0).set_chroma_subsampling((true, true))
        .set_matrix_coefficients(avif_serialize::constants::MatrixCoefficients::Bt601);
    if let Some(e) = exif {
        file.set_exif(e);
    }
    let mut out = vec![];
    file.write_slice(&mut out, &av1, None).ok()?;
    Some(out)
}

// ---------------------------------------------------------------- the file's boxes
fn num(b: &[u8]) -> usize {
    b.iter().fold(0, |n, v| n << 8 | *v as usize)
}
struct Bytes<'a>(&'a [u8]);
impl<'a> Bytes<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (a, b) = self.0.split_at_checked(n)?;
        self.0 = b;
        Some(a)
    }
    fn int(&mut self, n: usize) -> Option<usize> {
        self.take(n).map(num)
    }
    /// The next box: its kind and what is in it.
    fn next(&mut self) -> Option<(&'a [u8], &'a [u8])> {
        let (n, kind) = (self.int(4)?, self.take(4)?);
        let body = match n {
            0 => self.0.len(),
            1 => self.int(8)?.checked_sub(16)?,
            n => n.checked_sub(8)?,
        };
        Some((kind, self.take(body)?))
    }
    fn find(mut self, kind: &[u8; 4]) -> Option<&'a [u8]> {
        loop {
            let (k, b) = self.next()?;
            if k == kind {
                return Some(b);
            }
        }
    }
}
struct Item<'a> {
    kind: &'a [u8],
    data: Vec<u8>,
}
/// What an AVIF file holds of use here: the picture, its colour rule
/// (matrix, full range) and its Exif block.
struct File<'a> {
    main: Item<'a>,
    colour: Option<(usize, bool)>,
    exif: Option<Vec<u8>>,
}
fn open(file: &[u8]) -> Option<File<'_>> {
    let meta = Bytes(Bytes(file).find(b"meta")?.get(4..)?).0;
    let sub = |k: &[u8; 4]| Bytes(meta).find(k);
    let pitm = sub(b"pitm")?;
    let main = num(pitm.get(4..)?);
    // kinds of the items
    let mut b = Bytes(sub(b"iinf")?);
    let v = b.int(4)? >> 24;
    b.int(if v == 0 { 2 } else { 4 })?;
    let mut kinds = vec![];
    while let Some((k, mut e)) = b.next().map(|(k, e)| (k, Bytes(e))) {
        let v = e.int(4)? >> 24;
        if k == b"infe" && v >= 2 {
            let id = e.int(if v == 2 { 2 } else { 4 })?;
            e.int(2)?;
            kinds.push((id, e.take(4)?));
        }
    }
    // where each lies
    let mut b = Bytes(sub(b"iloc")?);
    let v = b.int(4)? >> 24;
    let sizes = b.int(2)?;
    let (off, len, base, idx) = (sizes >> 12, sizes >> 8 & 15, sizes >> 4 & 15, if v > 0 { sizes & 15 } else { 0 });
    let count = b.int(if v < 2 { 2 } else { 4 })?;
    let mut data = vec![];
    for _ in 0..count {
        let id = b.int(if v < 2 { 2 } else { 4 })?;
        let from = if v > 0 { b.int(2)? & 15 } else { 0 };
        b.int(2)?;
        let start = b.int(base)?;
        let mut out = vec![];
        for _ in 0..b.int(2)? {
            b.int(idx)?;
            let at = start.checked_add(b.int(off)?)?;
            let n = b.int(len)?;
            let src = match from {
                0 => file,
                1 => sub(b"idat")?,
                _ => return None,
            };
            let part = src.get(at..)?;
            out.extend_from_slice(if n == 0 { part } else { part.get(..n)? });
        }
        data.push((id, out));
    }
    let mut item = |id: usize| {
        let kind = kinds.iter().find(|k| k.0 == id)?.1;
        let k = data.iter().position(|d| d.0 == id)?;
        Some(Item { kind, data: data.swap_remove(k).1 })
    };
    let exif = kinds.iter().find(|k| k.1 == b"Exif").and_then(|k| item(k.0)).and_then(|e| {
        let skip = num(e.data.get(..4)?).checked_add(4)?;
        Some(e.data.get(skip..)?.to_vec())
    });
    Some(File { main: item(main)?, colour: colour(sub(b"iprp"), main), exif })
}
/// The picture's own colour rule among the file's properties.
fn colour(iprp: Option<&[u8]>, main: usize) -> Option<(usize, bool)> {
    let iprp = iprp?;
    let mut all = Bytes(Bytes(iprp).find(b"ipco")?);
    let props: Vec<_> = std::iter::from_fn(|| all.next()).collect();
    let mut b = Bytes(Bytes(iprp).find(b"ipma")?);
    let flags = b.int(4)?;
    for _ in 0..b.int(4)? {
        let id = b.int(if flags >> 24 == 0 { 2 } else { 4 })?;
        for _ in 0..b.int(1)? {
            let k = if flags & 1 == 1 { b.int(2)? & 0x7fff } else { b.int(1)? & 0x7f };
            let p = k.checked_sub(1).and_then(|k| props.get(k));
            if let Some((_, c)) = p.filter(|p| id == main && p.0 == b"colr" && p.1.starts_with(b"nclx")) {
                return Some((num(c.get(8..10)?), c.get(10)? >> 7 == 1));
            }
        }
    }
    None
}

// ---------------------------------------------------------------- the picture
/// One decoded plane, 8 bits, its rows one after another.
struct Plane {
    w: usize,
    h: usize,
    px: Vec<u8>,
}
struct Yuv {
    y: Plane,
    uv: Option<[Plane; 2]>,
    matrix: usize,
    full: bool,
}

struct Decoder(Option<Dav1dContext>);
impl Drop for Decoder {
    fn drop(&mut self) {
        // SAFETY: the context came from dav1d_open and is closed once.
        unsafe { av1::dav1d_close(Some(NonNull::from(&mut self.0))) }
    }
}
struct Picture(Dav1dPicture);
impl Drop for Picture {
    fn drop(&mut self) {
        // SAFETY: a picture filled by dav1d_get_picture, or an empty one.
        unsafe { av1::dav1d_picture_unref(Some(NonNull::from(&mut self.0))) }
    }
}
fn decoded(data: &[u8]) -> Option<Yuv> {
    if data.is_empty() {
        return None;
    }
    let mut s = MaybeUninit::<Dav1dSettings>::uninit();
    // SAFETY: dav1d_default_settings writes the whole structure.
    let mut s = unsafe {
        av1::dav1d_default_settings(NonNull::from(&mut s).cast());
        s.assume_init()
    };
    (s.max_frame_delay, s.all_layers, s.apply_grain) = (1, 0, 1);
    let mut d = Decoder(None);
    // SAFETY: both pointers are ours and live through the call.
    if unsafe { av1::dav1d_open(Some(NonNull::from(&mut d.0)), Some(NonNull::from(&mut s))) }.0 != 0 {
        return None;
    }
    let mut input = Dav1dData::default();
    // SAFETY: dav1d_data_create gives room for exactly this many bytes.
    unsafe {
        let to = av1::dav1d_data_create(Some(NonNull::from(&mut input)), data.len());
        if to.is_null() {
            return None;
        }
        std::ptr::copy_nonoverlapping(data.as_ptr(), to, data.len());
    }
    let again = -(rav1d_again());
    let mut out = None;
    for _ in 0..1000 {
        if input.sz > 0 {
            // SAFETY: an open context and data it takes over part by part.
            let r = unsafe { av1::dav1d_send_data(d.0, Some(NonNull::from(&mut input))) }.0;
            if r != 0 && r != again {
                break;
            }
        }
        let mut p = Picture(Dav1dPicture::default());
        // SAFETY: an open context and an empty picture of ours.
        let r = unsafe { av1::dav1d_get_picture(d.0, Some(NonNull::from(&mut p.0))) }.0;
        if r == 0 {
            out = copied(&p.0);
            break;
        }
        if r != again || input.sz == 0 {
            break;
        }
    }
    // SAFETY: gives back what was not taken over; nothing when all was.
    unsafe { av1::dav1d_data_unref(Some(NonNull::from(&mut input))) };
    out
}
/// "Try again" as this system numbers it.
fn rav1d_again() -> i32 {
    if cfg!(any(target_os = "macos", target_os = "ios")) { 35 } else { 11 }
}
fn copied(p: &Dav1dPicture) -> Option<Yuv> {
    // SAFETY: a decoded picture carries its sequence header.
    let seq = unsafe { p.seq_hdr?.as_ref() };
    let (w, h) = (usize::try_from(p.p.w).ok()?, usize::try_from(p.p.h).ok()?);
    let bits = p.p.bpc as u32;
    let plane = |k: usize, w: usize, h: usize| -> Option<Plane> {
        let (from, step) = (p.data[k]?.as_ptr().cast::<u8>(), p.stride[(k > 0) as usize]);
        let mut px = Vec::with_capacity(w * h);
        for y in 0..h {
            // SAFETY: the decoder's plane has `h` rows, `step` bytes apart, of
            // at least `w` samples of one byte, or two when over 8 bits.
            unsafe {
                let row = from.offset(y as isize * step);
                if bits == 8 {
                    px.extend_from_slice(std::slice::from_raw_parts(row, w));
                } else {
                    px.extend(std::slice::from_raw_parts(row.cast::<u16>(), w).iter().map(|v| (v >> (bits - 8)) as u8));
                }
            }
        }
        Some(Plane { w, h, px })
    };
    let uv = match p.p.layout {
        h::DAV1D_PIXEL_LAYOUT_I400 => None,
        l => {
            let cw = if l == h::DAV1D_PIXEL_LAYOUT_I444 { w } else { w.div_ceil(2) };
            let ch = if l == h::DAV1D_PIXEL_LAYOUT_I420 { h.div_ceil(2) } else { h };
            Some([plane(1, cw, ch)?, plane(2, cw, ch)?])
        }
    };
    Some(Yuv { y: plane(0, w, h)?, uv, matrix: seq.mtrx as usize, full: seq.color_range != 0 })
}

/// Row `y` of a picture `w` by `h` from a plane that may be half as large:
/// each value three parts of the nearest sample and one of the next.
fn spread(p: &Plane, y: usize, w: usize, h: usize, out: &mut [u16]) {
    let row = |r: usize| &p.px[r * p.w..][..p.w];
    let (near, far) = if p.h == h { (y, y) } else {
        let near = y / 2;
        let far = if y % 2 == 1 { near + 1 } else { near.saturating_sub(1) };
        (near, far.min(p.h - 1))
    };
    let (a, b) = (row(near), row(far));
    let (ka, kb) = if near == far { (4, 0) } else { (3, 1) };
    let at = |x: usize| ka * a[x] as u16 + kb * b[x] as u16; // of 4
    if p.w == w {
        out.iter_mut().enumerate().for_each(|(x, o)| *o = (at(x) + 2) >> 2);
        return;
    }
    for (x, o) in out.iter_mut().enumerate() {
        let near = x / 2;
        // the last column of an odd width is its sample alone, as in Pillow
        let far = if x % 2 == 1 { near + 1 } else if x + 1 == w { near } else { near.saturating_sub(1) }.min(p.w - 1);
        *o = (3 * at(near) + at(far) + 8) >> 4;
    }
}
impl Yuv {
    fn bgr(&self) -> Option<Mat> {
        let (w, h) = (self.y.w, self.y.h);
        let (kr, kb) = match self.matrix {
            1 => (0.2126, 0.0722),
            9 => (0.2627, 0.0593),
            4 => (0.30, 0.11),
            7 => (0.212, 0.087),
            2 | 5 | 6 => (0.299, 0.114),
            0 => (0.0, 0.0),
            _ => return None,
        };
        let kg: f32 = 1.0 - kr - kb;
        let (y0, ky, kc) = if self.full { (0.0, 1.0, 1.0) } else { (16.0, 255.0 / 219.0, 255.0 / 224.0) };
        let mut out = Mat::zeros::<u8>(h, w, 3);
        let (mut u, mut v) = (vec![128u16; w], vec![128u16; w]);
        let whole = |t: f32| (t + 0.5).clamp(0.0, 255.0) as u8;
        for y in 0..h {
            if let Some([cb, cr]) = &self.uv {
                spread(cb, y, w, h, &mut u);
                spread(cr, y, w, h, &mut v);
            }
            let line = &self.y.px[y * w..][..w];
            for (x, o) in out.row_mut::<u8>(y).chunks_exact_mut(3).enumerate() {
                let l = (line[x] as f32 - y0) * ky;
                if self.matrix == 0 {
                    // the planes are G, B, R themselves
                    o.copy_from_slice(&[whole((u[x] as f32 - y0) * ky), whole(l), whole((v[x] as f32 - y0) * ky)]);
                    continue;
                }
                let (cb, cr) = ((u[x] as f32 - 128.0) * kc, (v[x] as f32 - 128.0) * kc);
                let b = l + 2.0 * (1.0 - kb) * cb;
                let r = l + 2.0 * (1.0 - kr) * cr;
                let g = l - (2.0 * (1.0 - kr) * kr * cr + 2.0 * (1.0 - kb) * kb * cb) / kg;
                o.copy_from_slice(&[whole(b), whole(g), whole(r)]);
            }
        }
        Some(out)
    }
}
/// The picture in BGR; None when it is not one this reads (one put together
/// from several, as phones make them, is not).
pub fn decode(file: &[u8]) -> Option<Mat> {
    let f = open(file).filter(|f| f.main.kind == b"av01")?;
    let mut p = decoded(&f.main.data)?;
    if let Some((matrix, full)) = f.colour.filter(|c| c.0 != 2) {
        (p.matrix, p.full) = (matrix, full);
    }
    p.bgr()
}

// ---------------------------------------------------------------- the note inside
/// The Exif text "ImageDescription", as Pillow's Exif block holds it.
pub fn description(file: &[u8]) -> Option<String> {
    let e = open(file)?.exif?;
    let t = e.strip_prefix(b"Exif\0\0").unwrap_or(&e);
    let small = t.starts_with(b"II");
    let int = |at: usize, n: usize| -> Option<usize> {
        let b = t.get(at..at.checked_add(n)?)?;
        Some(if small { b.iter().rev().fold(0, |n, v| n << 8 | *v as usize) } else { num(b) })
    };
    let ifd = int(4, 4)?;
    (0..int(ifd, 2)?).map(|k| ifd + 2 + 12 * k).find(|at| int(*at, 2) == Some(0x010E)).and_then(|at| {
        let n = int(at + 4, 4)?;
        let from = if n <= 4 { at + 8 } else { int(at + 8, 4)? };
        let text = t.get(from..from.checked_add(n)?)?;
        Some(String::from_utf8_lossy(text.split(|b| *b == 0).next()?).into_owned())
    })
}
/// An Exif block with only that text.
pub fn exif_with(text: &str) -> Vec<u8> {
    let mut e = b"II*\0\x08\0\0\0\x01\0\x0E\x01\x02\0".to_vec();
    e.extend((text.len() as u32 + 1).to_le_bytes());
    e.extend(26u32.to_le_bytes()); // after the one entry and "no next block"
    e.extend([0; 4]);
    e.extend(text.as_bytes());
    e.push(0);
    e
}
