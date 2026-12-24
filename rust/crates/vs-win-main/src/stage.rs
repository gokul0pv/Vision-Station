//! Where things go in the Inspect view (the functions of ui/inspect/qml):
//! the grid of pictures, the sides kept in view, the checks' boxes, their
//! tags kept off each other, and the zoom on a fault.
pub type Rect = [f64; 4];

/// The columns that give each job's picture the most room in this shape.
pub fn best_columns(n: usize, w: f64, h: f64, aspect: f64) -> usize {
    const GAP: f64 = 3.0;
    if n <= 1 || w <= 0.0 || h <= 0.0 {
        return 1;
    }
    let (mut best, mut most) = (1, -1.0);
    for c in 1..=n {
        let r = n.div_ceil(c);
        if c > 1 && n.div_ceil(c - 1) == r {
            continue; // the same rows with fewer columns
        }
        let cw = (w - GAP * (c - 1) as f64) / c as f64;
        let ch = (h - GAP * (r - 1) as f64) / r as f64;
        let s = (cw / aspect).min(ch);
        if s > most * 1.001 {
            (most, best) = (s, c);
        }
    }
    best
}
/// The board's sides across the top: how wide each is, and how far the row is
/// scrolled so that the current one is in view when more than 12 share it.
pub fn track(count: usize, width: f64, active: usize, shift: f64) -> (f64, f64) {
    const GAP: f64 = 8.0;
    let shown = count.clamp(1, 12) as f64;
    let one = ((width - (shown - 1.0) * GAP) / shown).floor().max(64.0);
    if count <= 12 || width <= 0.0 {
        return (one, 0.0);
    }
    let x0 = active.min(count - 1) as f64 * (one + GAP);
    let x1 = x0 + one;
    let most = (count as f64 * (one + GAP) - GAP - width).max(0.0);
    let shift = if x0 < shift {
        x0.max(0.0)
    } else if x1 > shift + width {
        most.min(x1 - width)
    } else {
        shift
    };
    (one, shift)
}
/// The height of a stage's header.
pub fn head(w: f64, h: f64) -> f64 {
    (h / 4.0).min(if w < 450.0 { 32.0 } else { 42.0 })
}
/// A picture of this size drawn whole in the middle of the view.
pub fn whole(pic: (f64, f64), view: (f64, f64)) -> Rect {
    if pic.0 <= 0.0 || pic.1 <= 0.0 {
        return [0.0; 4];
    }
    let k = (view.0 / pic.0).min(view.1 / pic.1).max(0.0);
    let (w, h) = (pic.0 * k, pic.1 * k);
    [(view.0 - w) / 2.0, (view.1 - h) / 2.0, w, h]
}
/// A check's box on the view, at least 10 pixels each way.
pub fn on_view(at: Rect, k: f64, drawn: Rect) -> Rect {
    [drawn[0] + at[0] * k, drawn[1] + at[1] * k, (at[2] * k).max(10.0), (at[3] * k).max(10.0)]
}
/// Scale and shift that bring this box into the middle.
pub fn zoom_to(b: Rect, view: (f64, f64)) -> [f64; 3] {
    let s = (0.45 * (view.0 / b[2]).min(view.1 / b[3])).clamp(1.5, 4.0);
    [s, view.0 / 2.0 - (b[0] + b[2] / 2.0) * s, view.1 / 2.0 - (b[1] + b[3] / 2.0) * s]
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Tag {
    #[default]
    Above,
    Inside,
    None,
}
/// The order Array.sort of Qt's JavaScript leaves (its quick sort, which does
/// not keep equals in place): of two checks at one corner the same gets the tag.
fn qt_sort<T>(mut v: &mut [T], less: &impl Fn(&T, &T) -> bool) {
    loop {
        let n = v.len();
        if n < 2 {
            return;
        }
        let (last, mid) = (n - 1, n / 2);
        if less(&v[last], &v[0]) {
            v.swap(last, 0);
        }
        if n == 2 {
            return;
        }
        if less(&v[mid], &v[0]) {
            v.swap(mid, 0);
        }
        if less(&v[last], &v[mid]) {
            v.swap(last, mid);
        }
        if n == 3 {
            return;
        }
        v.swap(mid, last);
        let (mut low, mut high) = (0, last - 1);
        while low < high {
            while low < high && less(&v[low], &v[last]) {
                low += 1;
            }
            while high > low && less(&v[last], &v[high]) {
                high -= 1;
            }
            if low >= high {
                break;
            }
            v.swap(low, high);
            low += 1;
            high -= 1;
        }
        if less(&v[low], &v[last]) {
            low += 1;
        }
        v.swap(last, low);
        let (left, right) = v.split_at_mut(low);
        qt_sort(left, less);
        v = &mut right[1..];
    }
}
/// Each good check's tag goes above its box, else inside its top edge, else
/// is left out: nested and neighbouring checks' tags covered each other.
/// `tags`: how wide and high each is.
pub fn arrange(boxes: &[Rect], tags: &[(f64, f64)]) -> Vec<Tag> {
    let mut order: Vec<usize> = (0..boxes.len()).collect();
    qt_sort(&mut order, &|&a, &b| boxes[a][1].total_cmp(&boxes[b][1]).then(boxes[a][0].total_cmp(&boxes[b][0])).is_lt());
    let mut placed: Vec<Rect> = vec![];
    let mut out = vec![Tag::None; boxes.len()];
    for i in order {
        let ([x, y, ..], (w, h)) = (boxes[i], tags[i]);
        for (tag, r) in [(Tag::Above, [x - 2.0, y - h - 2.0, w, h]), (Tag::Inside, [x - 2.0, y + 2.0, w, h])] {
            // not under the header, not over another
            if r[1] >= 0.0 && placed.iter().all(|p| r[0] >= p[0] + p[2] || p[0] >= r[0] + r[2] || r[1] >= p[1] + p[3] || p[1] >= r[1] + r[3]) {
                placed.push(r);
                out[i] = tag;
                break;
            }
        }
    }
    out
}
