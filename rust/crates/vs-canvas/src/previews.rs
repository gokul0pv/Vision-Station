//! Pictures reduced for the screen off the window's thread (previews.py): a
//! few threads, a small cache, and the finished picture handed back to the
//! window's thread.
//!
//! ```ignore
//! let c = previews::cache();                         // the window thread's own
//! c.on_ready(|key, picture| ...);                    // when it was made
//! if let Some(p) = c.request("row/7", &mat, (120.0, 90.0), dpr) { ui.set_thumb(p.image()) }
//! ```
use std::cell::RefCell;
use std::collections::{HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::{mpsc, Arc, Mutex};
use vs_cv::{ops, Mat};

pub const CACHE_SIZE: usize = 64;

/// A finished picture: its pixels, and device pixels per window pixel.
#[derive(Debug, Clone)]
pub struct Preview {
    /// None: it could not be made
    pub pixels: Option<Mat>,
    pub dpr: f64,
}
impl Preview {
    /// Width and height in window pixels.
    pub fn size(&self) -> (f64, f64) {
        self.pixels.as_ref().map_or((0.0, 0.0), |m| (m.cols() as f64 / self.dpr, m.rows() as f64 / self.dpr))
    }
    pub fn image(&self) -> slint::Image {
        self.pixels.as_ref().map(to_image).unwrap_or_default()
    }
}

/// A picture for Slint: grey, BGR or BGRA.
pub fn to_image(m: &Mat) -> slint::Image {
    use slint::{Rgba8Pixel, Rgb8Pixel, SharedPixelBuffer};
    let (w, h, n) = (m.cols(), m.rows(), m.channels());
    if m.is_empty() || !m.depth_is(vs_cv::Depth::U8) {
        return slint::Image::default();
    }
    if n == 4 {
        let mut b = SharedPixelBuffer::<Rgba8Pixel>::new(w as u32, h as u32);
        for (y, row) in b.make_mut_slice().chunks_exact_mut(w).enumerate() {
            row.iter_mut().zip(m.row::<u8>(y).chunks_exact(4)).for_each(|(o, p)| *o = Rgba8Pixel::new(p[2], p[1], p[0], p[3]));
        }
        return slint::Image::from_rgba8(b);
    }
    let mut b = SharedPixelBuffer::<Rgb8Pixel>::new(w as u32, h as u32);
    for (y, row) in b.make_mut_slice().chunks_exact_mut(w).enumerate() {
        let src = m.row::<u8>(y);
        if n >= 3 {
            row.iter_mut().zip(src.chunks_exact(n)).for_each(|(o, p)| *o = Rgb8Pixel::new(p[2], p[1], p[0]));
        } else {
            row.iter_mut().zip(src.chunks_exact(n)).for_each(|(o, p)| *o = Rgb8Pixel::new(p[0], p[0], p[0]));
        }
    }
    slint::Image::from_rgb8(b)
}

/// Width and height of a picture fitted inside a box, never enlarged.
pub fn fit_size(w: usize, h: usize, box_w: f64, box_h: f64) -> (usize, usize) {
    let s = (box_w / w as f64).min(box_h / h as f64).min(1.0);
    let part = |v: usize| (v as f64 * s).round_ties_even().max(1.0) as usize;
    (part(w), part(h))
}
pub fn reduce(m: &Mat, w: usize, h: usize) -> Option<Mat> {
    if (m.cols(), m.rows()) == (w, h) {
        return Some(m.clone());
    }
    ops::resize(m, w as i32, h as i32, ops::AREA).ok()
}

/// What a request asked for; two that ask for the same share the picture.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum What {
    Whole(usize, usize),
    File(u64, u64),
    Crop([i64; 4], u64, u64),
}
type Key = (String, What, u64);
enum Done {
    Picture(Key, Preview),
    Decoded(String, Option<Mat>),
}
type Job = Box<dyn FnOnce() -> Done + Send>;
type OnReady = Rc<dyn Fn(&str, &Preview)>;
type OnDecoded = Rc<dyn Fn(&str, Option<&Mat>)>;

/// Lives on the window's thread; its workers do not.
pub struct PreviewCache {
    jobs: mpsc::Sender<Job>,
    done: mpsc::Receiver<Done>,
    /// the oldest first
    kept: RefCell<VecDeque<(Key, Preview)>>,
    busy: RefCell<HashSet<Key>>,
    ready: RefCell<Vec<OnReady>>,
    decoded: RefCell<Vec<OnDecoded>>,
}

impl PreviewCache {
    /// `wake` is called on a worker's thread when something is finished: it
    /// has to get `deliver` called on this one. 0 workers: one for every four
    /// cores.
    pub fn new(workers: usize, wake: impl Fn() + Send + Sync + 'static) -> PreviewCache {
        let n = if workers > 0 { workers } else { (std::thread::available_parallelism().map_or(4, |n| n.get()) / 4).max(1) };
        let (jobs, take) = mpsc::channel::<Job>();
        let (give, done) = mpsc::channel();
        let (take, wake) = (Arc::new(Mutex::new(take)), Arc::new(wake));
        for i in 0..n {
            let (take, give, wake) = (take.clone(), give.clone(), wake.clone());
            let run = move || loop {
                let job = take.lock().unwrap_or_else(|e| e.into_inner()).recv();
                // no more requests, or nobody left to take the answer
                let Ok(job) = job else { return };
                if give.send(job()).is_err() {
                    return;
                }
                wake();
            };
            std::thread::Builder::new().name(format!("preview_{i}")).spawn(run).expect("a thread for previews");
        }
        PreviewCache { jobs, done, kept: Default::default(), busy: Default::default(), ready: Default::default(), decoded: Default::default() }
    }
    /// A picture was made. Called for as long as the cache lives: hold only a
    /// weak handle of your window.
    pub fn on_ready(&self, f: impl Fn(&str, &Preview) + 'static) {
        self.ready.borrow_mut().push(Rc::new(f));
    }
    pub fn on_decoded(&self, f: impl Fn(&str, Option<&Mat>) + 'static) {
        self.decoded.borrow_mut().push(Rc::new(f));
    }

    // -- asking ----------------------------------------------------------
    /// The picture reduced to fit `size` (window pixels) x dpr. None: it is
    /// being made, `on_ready` follows.
    pub fn request(&self, key: &str, img: &Mat, size: (f64, f64), dpr: f64) -> Option<Preview> {
        let (w, h) = fit_size(img.cols(), img.rows(), size.0 * dpr, size.1 * dpr);
        let img = img.clone();
        self.ask(key, What::Whole(w, h), dpr, move || reduce(&img, w, h))
    }
    /// A picture file, read and reduced off the window's thread.
    pub fn request_file(&self, key: &str, path: &Path, size: (f64, f64), dpr: f64) -> Option<Preview> {
        let path: PathBuf = path.into();
        self.ask(key, What::File(size.0.to_bits(), size.1.to_bits()), dpr, move || {
            let m = vs_engine::imio::imread(&path, ops::IMREAD_COLOR)?;
            let (w, h) = fit_size(m.cols(), m.rows(), size.0 * dpr, size.1 * dpr);
            reduce(&m, w, h)
        })
    }
    /// A box of the picture with `pad` x its longer side round it, fitted
    /// inside `size` x dpr; a small one is enlarged, with sharp edges.
    pub fn crop(&self, key: &str, img: &Mat, bx: [f64; 4], size: (f64, f64), pad: f64, dpr: f64) -> Option<Preview> {
        let r = |v: f64| v.round_ties_even() as i64;
        let [x, y, w, h] = bx.map(r);
        let m = r(pad * w.max(h) as f64);
        let (cols, rows) = (img.cols() as i64, img.rows() as i64);
        let (x0, y0) = ((x - m).max(0), (y - m).max(0));
        let (x1, y1) = ((x + w + m).min(cols), (y + h + m).min(rows));
        let img = img.clone();
        let what = What::Crop([x0, y0, x1, y1], size.0.to_bits(), size.1.to_bits());
        // a box that ends before the picture counts from its other end, as a slice does in Python
        let end = |v: i64, n: i64| if v < 0 { v + n } else { v };
        let (x1, y1) = (end(x1, cols), end(y1, rows));
        self.ask(key, what, dpr, move || {
            if x1 <= x0 || y1 <= y0 {
                return None;
            }
            let part = img.roi(x0 as usize, y0 as usize, (x1 - x0) as usize, (y1 - y0) as usize);
            let (pw, ph) = (part.cols(), part.rows());
            let (bw, bh) = (size.0 * dpr, size.1 * dpr);
            let fit = fit_size(pw, ph, bw, bh);
            if fit != (pw, ph) {
                return reduce(&part, fit.0, fit.1);
            }
            let s = (bw / pw as f64).min(bh / ph as f64);
            let to = |v: usize| (v as f64 * s).round_ties_even().max(1.0) as i32;
            ops::resize(&part, to(pw), to(ph), ops::CUBIC).ok()
        })
    }
    /// Encoded picture bytes decoded off the window's thread and, given a
    /// size (width, height), brought back to it by the nearest pixel, so that
    /// places on the full picture fit; `on_decoded` follows.
    pub fn decode(&self, key: &str, data: Vec<u8>, size: Option<(usize, usize)>) {
        let key = key.to_string();
        self.send(Box::new(move || {
            let m = ops::imdecode(&data, ops::IMREAD_COLOR).and_then(|m| match size {
                Some((w, h)) if w * h > 0 && (m.cols(), m.rows()) != (w, h) => ops::resize(&m, w as i32, h as i32, ops::NEAREST).ok(),
                _ => Some(m),
            });
            Done::Decoded(key, m)
        }));
    }
    /// Drop every kept picture whose key starts with this.
    pub fn forget(&self, prefix: &str) {
        self.kept.borrow_mut().retain(|(k, _)| !k.0.starts_with(prefix));
    }

    /// How many pictures are kept.
    pub fn kept(&self) -> usize {
        self.kept.borrow().len()
    }

    // -- inside ----------------------------------------------------------
    fn send(&self, job: Job) {
        // it fails only when every worker is gone: nothing to be made then
        let _ = self.jobs.send(job);
    }
    fn ask(&self, key: &str, what: What, dpr: f64, work: impl FnOnce() -> Option<Mat> + Send + 'static) -> Option<Preview> {
        let ck: Key = (key.into(), what, dpr.to_bits());
        {
            let mut kept = self.kept.borrow_mut();
            if let Some(i) = kept.iter().position(|(k, _)| *k == ck) {
                let hit = kept.remove(i).expect("just found");
                kept.push_back(hit.clone());
                return Some(hit.1);
            }
        }
        if self.busy.borrow_mut().insert(ck.clone()) {
            self.send(Box::new(move || {
                let pixels = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).unwrap_or_else(|_| {
                    eprintln!("[previews] {}: the picture could not be made", ck.0);
                    None
                });
                Done::Picture(ck, Preview { pixels, dpr })
            }));
        }
        None
    }
    /// Hands out what is finished. On the window's thread.
    pub fn deliver(&self) {
        while let Ok(d) = self.done.try_recv() {
            match d {
                Done::Picture(ck, p) => {
                    self.busy.borrow_mut().remove(&ck);
                    let key = ck.0.clone();
                    if p.pixels.is_some() {
                        let mut kept = self.kept.borrow_mut();
                        kept.retain(|(k, _)| *k != ck);
                        kept.push_back((ck, p.clone()));
                        while kept.len() > CACHE_SIZE {
                            kept.pop_front();
                        }
                    }
                    let all = self.ready.borrow().clone();
                    all.iter().for_each(|f| f(&key, &p));
                }
                Done::Decoded(key, m) => {
                    let all = self.decoded.borrow().clone();
                    all.iter().for_each(|f| f(&key, m.as_ref()));
                }
            }
        }
    }
}

/// The one PreviewCache of the program, made on first use on the window's
/// thread.
pub fn cache() -> Rc<PreviewCache> {
    thread_local! {
        static CACHE: Rc<PreviewCache> = Rc::new(PreviewCache::new(0, || {
            // after the event loop has ended nobody waits for pictures
            let _ = slint::invoke_from_event_loop(|| cache().deliver());
        }));
    }
    CACHE.with(Rc::clone)
}
