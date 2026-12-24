//! The picture itself on the screen: the visible part, reduced by averaging
//! or enlarged smoothly, straight from the camera's pixels.
use vs_cv::Mat;

/// Where the picture lies: `k` physical pixels per picture pixel, its top left
/// corner at (ox, oy).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Place {
    pub k: f64,
    pub ox: i64,
    pub oy: i64,
}
/// A part of the output: x0, y0, x1, y1.
type Area = (usize, usize, usize, usize);

/// What one output pixel takes from a row (or column) of the picture.
struct Span {
    from: usize,
    n: usize,
    first: f32,
    last: f32,
    sum: f32,
}
fn spans(a: usize, b: usize, o: i64, k: f64, len: usize) -> Vec<Span> {
    (a..b).map(|x| {
        let (lo, hi) = (((x as i64 - o) as f64 / k).max(0.0), ((x as i64 - o + 1) as f64 / k).min(len as f64));
        let from = (lo as usize).min(len - 1);
        let to = (hi.ceil() as usize).clamp(from + 1, len);
        let first = if to - from == 1 { (hi - lo) as f32 } else { (from as f64 + 1.0 - lo) as f32 };
        let last = if to - from == 1 { 0.0 } else { (hi - (to - 1) as f64) as f32 };
        Span { from, n: to - from, first, last, sum: 1.0 / (hi - lo).max(1e-9) as f32 }
    }).collect()
}
/// The output pixels whose middle lies on the picture.
fn covered(a: usize, b: usize, o: i64, k: f64, len: usize) -> (usize, usize) {
    let lo = (o as f64 - 0.5).ceil().max(a as f64);
    let hi = (o as f64 + len as f64 * k - 0.5).ceil().min(b as f64);
    (lo as usize, (hi.max(lo)) as usize)
}

/// Draw the picture into `area` of an RGBA buffer `w` pixels wide.
pub fn draw(out: &mut [u8], w: usize, area: Area, m: Option<&Mat>, at: Place, behind: [u8; 3]) {
    let (x0, y0, x1, y1) = area;
    if x1 <= x0 || y1 <= y0 {
        return;
    }
    let back = [behind[0], behind[1], behind[2], 255];
    let rows: Vec<(usize, &mut [u8])> = out.chunks_exact_mut(w * 4).enumerate().skip(y0).take(y1 - y0).collect();
    let size = m.map_or((0, 0), |m| (m.cols(), m.rows()));
    let cx = if m.is_some() { covered(x0, x1, at.ox, at.k, size.0) } else { (x0, x0) };
    let cy = if m.is_some() { covered(y0, y1, at.oy, at.k, size.1) } else { (y0, y0) };
    let cols = if cx.1 > cx.0 { spans(cx.0, cx.1, at.ox, at.k, size.0) } else { vec![] };
    let lines = if cy.1 > cy.0 { spans(cy.0, cy.1, at.oy, at.k, size.1) } else { vec![] };
    let one = |rows: Vec<(usize, &mut [u8])>| {
        let mut acc: Vec<f32> = vec![];
        for (y, row) in rows {
            let row = &mut row[x0 * 4..x1 * 4];
            let m = m.filter(|_| y >= cy.0 && y < cy.1 && cx.1 > cx.0);
            let Some(m) = m else {
                row.chunks_exact_mut(4).for_each(|p| p.copy_from_slice(&back));
                continue;
            };
            let (a, b) = ((cx.0 - x0) * 4, (cx.1 - x0) * 4);
            row[..a].chunks_exact_mut(4).for_each(|p| p.copy_from_slice(&back));
            row[b..].chunks_exact_mut(4).for_each(|p| p.copy_from_slice(&back));
            let mid = &mut row[a..b];
            if at.k < 1.0 {
                reduced(m, &lines[y - cy.0], &cols, &mut acc, mid);
            } else {
                enlarged(m, y, cx.0, at, mid);
            }
        }
    };
    // a small part is quicker on one thread
    let work = if at.k < 1.0 { cols.len() * lines.len() * (1.0 / (at.k * at.k)) as usize } else { cols.len() * lines.len() * 4 };
    let n = std::thread::available_parallelism().map_or(1, |n| n.get()).min(8).min(1 + work / 400_000);
    if n == 1 {
        return one(rows);
    }
    let each = rows.len().div_ceil(n);
    std::thread::scope(|s| {
        let mut rows = rows;
        while !rows.is_empty() {
            let rest = rows.split_off(each.min(rows.len()));
            let part = std::mem::replace(&mut rows, rest);
            s.spawn(|| one(part));
        }
    });
}

fn reduced(m: &Mat, line: &Span, cols: &[Span], acc: &mut Vec<f32>, out: &mut [u8]) {
    let ch = m.channels();
    let (l, r) = (cols[0].from, cols.last().map_or(0, |c| c.from + c.n));
    acc.clear();
    acc.resize((r - l) * ch, 0.0);
    for i in 0..line.n {
        let src = &m.row::<u8>(line.from + i)[l * ch..r * ch];
        let w = if i == 0 { line.first } else if i + 1 == line.n { line.last } else { 1.0 };
        for (a, s) in acc.iter_mut().zip(src) {
            *a += *s as f32 * w;
        }
    }
    for (c, o) in cols.iter().zip(out.chunks_exact_mut(4)) {
        let px = &acc[(c.from - l) * ch..(c.from - l + c.n) * ch];
        let mut sum = [0f32; 3];
        for (i, p) in px.chunks_exact(ch).enumerate() {
            let w = if i == 0 { c.first } else if i + 1 == c.n { c.last } else { 1.0 };
            if ch >= 3 {
                sum[0] += p[2] * w;
                sum[1] += p[1] * w;
                sum[2] += p[0] * w;
            } else {
                sum[0] += p[0] * w;
            }
        }
        let f = c.sum * line.sum;
        let v = |s: f32| (s * f + 0.5) as u8;
        *<&mut [u8; 4]>::try_from(o).expect("four") =
            if ch >= 3 { [v(sum[0]), v(sum[1]), v(sum[2]), 255] } else { [v(sum[0]), v(sum[0]), v(sum[0]), 255] };
    }
}

fn enlarged(m: &Mat, y: usize, x0: usize, at: Place, out: &mut [u8]) {
    let ch = m.channels();
    let pos = |v: usize, o: i64, len: usize| {
        let c = ((v as i64 - o) as f64 + 0.5) / at.k - 0.5;
        let f = c.clamp(0.0, (len - 1) as f64);
        let i = f as usize;
        (i, (i + 1).min(len - 1), ((f - i as f64) * 256.0) as i32)
    };
    let (a, b, fy) = pos(y, at.oy, m.rows());
    let (ra, rb) = (m.row::<u8>(a), m.row::<u8>(b));
    for (i, o) in out.chunks_exact_mut(4).enumerate() {
        let (l, r, fx) = pos(x0 + i, at.ox, m.cols());
        let v = |c: usize| {
            let row = |s: &[u8]| s[l * ch + c] as i32 * (256 - fx) + s[r * ch + c] as i32 * fx;
            ((row(ra) * (256 - fy) + row(rb) * fy + 32768) >> 16) as u8
        };
        *<&mut [u8; 4]>::try_from(o).expect("four") = if ch >= 3 { [v(2), v(1), v(0), 255] } else { let g = v(0); [g, g, g, 255] };
    }
}
