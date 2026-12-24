//! From raw boxes to parts: duplicates, groups and bare board dropped, and
//! what looks alike given one type.
use crate::reader::{planes, MEAN, STD};
use crate::tools::learned;
use crate::PyResult;
use vs_cv::ops::{self, AREA, BGR2LAB, BGR2RGB, GRAY2BGR};
use vs_cv::{np, Mat};

pub type Box4 = [f32; 4];

pub(super) fn area(b: &Box4) -> f32 {
    (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0)
}
fn shared(a: &Box4, b: &Box4) -> f32 {
    (a[2].min(b[2]) - a[0].max(b[0])).max(0.0) * (a[3].min(b[3]) - a[1].max(b[1])).max(0.0)
}
/// Of overlapping upright boxes, the best.
pub(super) fn nms(b: &[Box4], s: &[f32], limit: f32) -> PyResult<Vec<usize>> {
    let v: Vec<[f64; 4]> = b.iter().map(|b| [b[0], b[1], b[2] - b[0], b[3] - b[1]].map(f64::from)).collect();
    Ok(ops::nms_boxes(&v, s, limit)?)
}

/// The boxes to keep, by index.
///
/// Biggest first, a box with two or more smaller ones inside is either one
/// part with details (a cage, a socket) or a group drawn round several parts.
/// The network is surer of a real part than of a detail on it, and surer of a
/// group's members than of the group: the surer side stays. Then a box mostly
/// inside another of about its size is a duplicate. `others` are weaker boxes
/// that count as a group's members but are never kept.
pub fn keep_parts(b: &[Box4], s: &[f32], others: &[Box4], os: &[f32]) -> Vec<usize> {
    let n = b.len();
    let size: Vec<f32> = b.iter().map(area).collect();
    let osize: Vec<f32> = others.iter().map(area).collect();
    // the share of i inside j
    let inside = |i: usize, j: usize| if i == j { 0.0 } else { shared(&b[i], &b[j]) / size[i].max(1e-6) };
    let mut keep = vec![true; n];
    for i in np::argsort(&size.iter().map(|v| -v).collect::<Vec<_>>()) {
        if !keep[i] {
            continue;
        }
        let small = size[i] * 0.5;
        let inner: Vec<usize> = (0..n).filter(|j| keep[*j] && size[*j] < small && inside(*j, i) > 0.85).collect();
        let mut cover = np::sum(&inner.iter().map(|j| size[*j]).collect::<Vec<_>>());
        let mut count = inner.len();
        let mut best = inner.iter().map(|j| s[*j]).fold(if inner.is_empty() { 0.0 } else { f32::MIN }, f32::max);
        let weak: Vec<usize> = (0..others.len()).filter(|k| osize[*k] < small && shared(&others[*k], &b[i]) / osize[*k].max(1e-6) > 0.85).collect();
        if !weak.is_empty() {
            count = count.max(weak.len());
            cover = cover.max(covered(&b[i], weak.iter().map(|k| &others[*k])) as f32);
            best = weak.iter().map(|k| os[*k]).fold(best, f32::max);
        }
        if count < 2 || cover <= 0.3f64 as f32 * size[i] {
            continue;
        }
        if s[i] > best {
            inner.iter().for_each(|j| keep[*j] = false); // details of one part
        } else {
            keep[i] = false; // a group: its parts stay
        }
    }
    for i in np::argsort(s) {
        if !keep[i] {
            continue;
        }
        let (lo, hi) = (size[i] * 0.6, size[i] / 0.6);
        let twin = (0..n).filter(|j| *j != i && keep[*j] && size[*j] >= lo && size[*j] <= hi && inside(i, *j) > 0.75);
        if twin.map(|j| s[j]).fold(f32::NEG_INFINITY, f32::max) >= s[i] {
            keep[i] = false;
        }
    }
    (0..n).filter(|i| keep[*i]).collect()
}
/// About how much of a box its members cover together.
fn covered<'a>(b: &Box4, members: impl Iterator<Item = &'a Box4>) -> f64 {
    const GRID: usize = 64;
    let [x1, y1, x2, y2] = b.map(f64::from);
    let (w, h) = ((x2 - x1).max(1e-6), (y2 - y1).max(1e-6));
    let at = |v: f32, o: f64, side: f64, up: bool| {
        let g = (v - o as f32) / side as f32 * GRID as f32;
        (if up { g.ceil() } else { g }).clamp(0.0, GRID as f32) as usize
    };
    let mut on = [[false; GRID]; GRID];
    for m in members {
        let (a, c) = (at(m[0], x1, w, false), at(m[2], x1, w, true));
        let (d, e) = (at(m[1], y1, h, false), at(m[3], y1, h, true));
        on[d.min(e)..e].iter_mut().for_each(|r| r[a.min(c)..c].iter_mut().for_each(|v| *v = true));
    }
    on.as_flattened().iter().filter(|v| **v).count() as f64 / (GRID * GRID) as f64 * w * h
}

/// A picture in Lab, and the board's colour in it.
pub struct Board {
    lab: Mat,
    colour: [f32; 3],
}
fn middle(p: &[[u8; 3]]) -> [f32; 3] {
    std::array::from_fn(|c| np::median_u8(&p.iter().map(|q| q[c]).collect::<Vec<_>>()) as f32)
}
impl Board {
    /// The most common colour no box covers: not the median, which black
    /// fixture round the board would drag towards black. With eight boxes or
    /// more it is taken from a thin ring round each, hue first: parts sit on
    /// the board, so the board is what is round them.
    pub fn of(img: &Mat, boxes: &[Box4]) -> PyResult<Board> {
        let lab = ops::cvt(img, BGR2LAB)?;
        let (h, w) = (lab.rows(), lab.cols());
        let whole: Vec<[i64; 4]> = boxes.iter().map(|b| b.map(|v| v as i64)).collect();
        let px = |y: usize, x: usize| -> [u8; 3] { std::array::from_fn(|c| lab.row::<u8>(y)[x * 3 + c]) };
        if boxes.len() >= 8 {
            if let Some(colour) = by_rings(&lab, &whole) {
                return Ok(Board { lab, colour });
            }
        }
        let step = (((h * w) as f64 / 250000.0).sqrt() as usize).max(1);
        // a slice's end below nothing counts from the far side, as in numpy
        let end = |v: i64, n: usize| if v < 0 { (v + n as i64).max(0) } else { v.min(n as i64) } as usize;
        let mut free = vec![true; h * w];
        for b in &whole {
            let (x0, x1) = (end(b[0], w), end(b[2], w));
            for y in end(b[1], h)..end(b[3], h) {
                free[y * w + x0.min(x1)..y * w + x1].fill(false);
            }
        }
        let grid = |all: bool| -> Vec<[u8; 3]> {
            (0..h).step_by(step).flat_map(|y| (0..w).step_by(step).map(move |x| (y, x))).filter(|(y, x)| all || free[y * w + x]).map(|(y, x)| px(y, x)).collect()
        };
        let mut p = grid(false);
        if p.len() < 100 {
            p = grid(true);
        }
        let key = |q: &[u8; 3]| q.map(|v| (v / 12) as usize).iter().fold(0, |k, v| k * 22 + v);
        let mut n = vec![0u32; 22 * 22 * 22];
        p.iter().for_each(|q| n[key(q)] += 1);
        let top = np::argmax(&n);
        p.retain(|q| key(q) == top);
        Ok(Board { lab, colour: middle(&p) })
    }
    /// The share of a patch further than `far` from the board's colour, and
    /// how many places were looked at.
    fn off(&self, [x1, y1, x2, y2]: [i64; 4], far: f32, budget: f64) -> Option<(usize, usize)> {
        let p = self.lab.slice(y1.max(0), y2.max(0), x1.max(0), x2.max(0));
        if p.is_empty() {
            return None;
        }
        let step = (((p.rows() * p.cols()) as f64 / budget).sqrt() as usize).max(1);
        let (mut off, mut n) = (0, 0);
        for y in (0..p.rows()).step_by(step) {
            for q in p.row::<u8>(y).chunks_exact(3).step_by(step) {
                let d: [f32; 3] = std::array::from_fn(|c| q[c] as f32 - self.colour[c]);
                off += usize::from((d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() > far);
                n += 1;
            }
        }
        Some((off, n))
    }
    /// The share of a box that is not board.
    pub fn part_share(&self, b: &Box4) -> f64 {
        self.off(b.map(|v| v as i64), 22.0, 4000.0).map_or(0.0, |(k, n)| k as f64 / n as f64)
    }
    /// The share of a ring round the box that is board: about none for a hole
    /// in the fixture, plenty for anything mounted on the board.
    pub fn board_share(&self, b: &Box4) -> f64 {
        let [x1, y1, x2, y2] = b.map(|v| v as i64);
        let m = ((0.25 * (x2 - x1).min(y2 - y1) as f64) as i64).max(4);
        let (w, h) = (self.lab.cols() as i64, self.lab.rows() as i64);
        let sides = [[x1 - m, y1 - m, x2 + m, y1], [x1 - m, y2, x2 + m, y2 + m], [x1 - m, y1, x1, y2], [x2, y1, x2 + m, y2]];
        let (off, n) = sides.iter().filter_map(|q| self.off([q[0].max(0), q[1].max(0), q[2].min(w), q[3].min(h)], 40.0, 1000.0))
            .fold((0, 0), |t, k| (t.0 + k.0, t.1 + k.1));
        if n == 0 { 1.0 } else { 1.0 - off as f64 / n as f64 }
    }
    /// Not silkscreen or an empty pad, and not off the board.
    pub fn is_part(&self, b: &Box4) -> bool {
        self.part_share(b) >= 0.18 && self.board_share(b) >= 0.08
    }
}
fn by_rings(lab: &Mat, boxes: &[[i64; 4]]) -> Option<[f32; 3]> {
    let (h, w) = (lab.rows() as i64, lab.cols() as i64);
    let mut under = vec![false; (h * w) as usize];
    for b in boxes {
        let (x0, x1) = (b[0].clamp(0, w), b[2].clamp(0, w));
        for y in b[1].clamp(0, h)..b[3].clamp(0, h) {
            under[(y * w + x0.min(x1)) as usize..(y * w + x1) as usize].fill(true);
        }
    }
    let mut rng = np::Rng::seed0();
    let mut p: Vec<[u8; 3]> = vec![];
    for &[x1, y1, x2, y2] in boxes {
        let m = ((0.25 * (x2 - x1).min(y2 - y1) as f64) as i64).max(4);
        let (l, t, r, b) = ((x1 - m).max(0), (y1 - m).max(0), w.min(x2 + m), h.min(y2 + m));
        if r <= l || b <= t {
            continue;
        }
        let mut ring: Vec<[u8; 3]> = vec![];
        for y in t..b {
            let row = lab.row::<u8>(y as usize);
            ring.extend((l..r).filter(|x| !under[(y * w + x) as usize]).map(|x| std::array::from_fn(|c| row[x as usize * 3 + c])));
        }
        if ring.len() > 64 {
            ring = rng.choose(ring.len(), 64).into_iter().map(|i| ring[i]).collect();
        }
        p.extend(ring);
    }
    // burnt-out places carry no colour
    p.retain(|q| q[0] < 250);
    if p.len() < 100 {
        return None;
    }
    // each hue counted with its neighbours: a board's green spreads over
    // several bins, while white or grey sits in one
    const N: usize = 44;
    let bin = |q: &[u8; 3]| ((q[1] / 6) as usize, (q[2] / 6) as usize);
    let mut n = [[0u32; N]; N];
    p.iter().for_each(|q| n[bin(q).0][bin(q).1] += 1);
    let near = |k: usize| k.saturating_sub(1)..(k + 2).min(N);
    let sums: Vec<u32> = (0..N * N).map(|k| near(k / N).map(|a| n[a][near(k % N)].iter().sum::<u32>()).sum()).collect();
    let top = np::argmax(&sums);
    p.retain(|q| bin(q).0.abs_diff(top / N) <= 1 && bin(q).1.abs_diff(top % N) <= 1);
    Some(middle(&p))
}

/// What each part looks like, as one vector of length 1. None without the
/// backbone network.
fn looks(patches: &[Mat]) -> PyResult<Option<(Vec<f32>, usize)>> {
    const BATCH: usize = 32;
    let Some(net) = learned::deep_available().then(learned::network).and_then(Result::ok) else { return Ok(None) };
    let (mut out, mut wide) = (vec![], 0);
    for some in patches.chunks(BATCH) {
        let mut x = Vec::with_capacity(some.len() * 3 * 64 * 96);
        for p in some {
            let mut p = if p.is_empty() { Mat::zeros::<u8>(8, 8, 3) } else { p.clone() };
            // a part turned a quarter is the same part
            if p.rows() as f64 > p.cols() as f64 * 1.15 {
                p = ops::rot90(&p, 3)?;
            }
            let p = ops::cvt(&ops::resize(&p, 96, 64, AREA)?, BGR2RGB)?;
            x.extend(planes(&p, 96, |v, c| (v - MEAN[c]) / STD[c]));
        }
        let f = net.run([some.len(), 3, 64, 96], &x)?;
        let means: Vec<(usize, Vec<f32>)> = f.iter().take(2).map(|t| {
            let per = t.shape[2] * t.shape[3];
            (t.shape[1], t.data.chunks_exact(per).map(np::mean).collect())
        }).collect();
        wide = means.iter().map(|m| m.0).sum();
        for k in 0..some.len() {
            let mut v: Vec<f32> = means.iter().flat_map(|(c, m)| m[k * c..(k + 1) * c].iter().copied()).collect();
            unit(&mut v);
            out.extend(v);
        }
    }
    Ok(Some((out, wide)))
}
fn unit(v: &mut [f32]) {
    let n = np::sum(&v.iter().map(|x| x * x).collect::<Vec<_>>()).sqrt() + 1e-6;
    v.iter_mut().for_each(|x| *x /= n);
}
/// A type for each part, 0 the most common: alike to look at and about the
/// same size, either way round. `patches` are upright to each part.
pub fn group(patches: &[Mat], sizes: &[(f32, f32)]) -> PyResult<Vec<usize>> {
    let n = sizes.len();
    if n == 0 {
        return Ok(vec![]);
    }
    let (v, wide, alike) = match looks(patches)? {
        Some((v, wide)) => (v, wide, 0.86f64),
        None => {
            // by the mean colour alone, and then only if it is all but equal
            let mut v = vec![];
            for p in patches {
                let m = if p.is_empty() || p.is_colour() { p.clone() } else { ops::cvt(p, GRAY2BGR)? };
                let mut sum = [0u64; 3];
                (0..m.rows()).for_each(|y| m.row::<u8>(y).chunks_exact(3).for_each(|q| (0..3).for_each(|c| sum[c] += q[c] as u64)));
                let mut one = sum.map(|s| (s as f64 * (1.0 / (m.rows() * m.cols()).max(1) as f64)) as f32);
                unit(&mut one);
                v.extend(one);
            }
            (v, 3, 0.995)
        }
    };
    let sim = np::products(&v, &v, wide);
    let near = |a: f32, b: f32| (a / b).ln().abs() < 0.30;
    let link: Vec<Vec<bool>> = (0..n).map(|i| (0..n).map(|j| {
        let ((aw, ah), (bw, bh)) = (sizes[i], sizes[j]);
        sim[i * n + j] >= alike as f32 && near(aw.max(ah), bw.max(bh)) && near(aw.min(ah), bw.min(bh))
    }).collect()).collect();
    // joined through the most typical member: a chain of slightly different
    // parts must not end up as one type
    let mut of: Vec<Option<usize>> = vec![None; n];
    let mut types = 0;
    let typical: Vec<i64> = link.iter().map(|l| -(l.iter().filter(|x| **x).count() as i64)).collect();
    for i in np::argsort(&typical) {
        if of[i].is_none() {
            (0..n).filter(|j| *j == i || link[i][*j]).for_each(|j| { of[j].get_or_insert(types); });
            types += 1;
        }
    }
    let count = |t: usize| of.iter().filter(|o| **o == Some(t)).count();
    let mut rank: Vec<usize> = (0..types).collect();
    rank.sort_by_key(|t| std::cmp::Reverse(count(*t)));
    Ok(of.iter().map(|o| rank.iter().position(|t| Some(*t) == *o).unwrap_or(0)).collect())
}
/// 0 is A, 25 is Z, 26 is AA.
pub fn type_name(k: usize) -> String {
    let (mut k, mut s) = (k + 1, String::new());
    while k > 0 {
        s.insert(0, (b'A' + ((k - 1) % 26) as u8) as char);
        k = (k - 1) / 26;
    }
    s
}
