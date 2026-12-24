//! Points, boxes and turned outlines, with Qt's rules for what touches what.

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct P {
    pub x: f64,
    pub y: f64,
}
pub const fn p(x: f64, y: f64) -> P {
    P { x, y }
}
impl std::ops::Add for P {
    type Output = P;
    fn add(self, o: P) -> P {
        p(self.x + o.x, self.y + o.y)
    }
}
impl std::ops::Sub for P {
    type Output = P;
    fn sub(self, o: P) -> P {
        p(self.x - o.x, self.y - o.y)
    }
}

/// QRectF
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}
impl Rect {
    pub const fn new(x: f64, y: f64, w: f64, h: f64) -> Rect {
        Rect { x, y, w, h }
    }
    /// From one corner to the other, whichever way round.
    pub fn between(a: P, b: P) -> Rect {
        Rect::new(a.x.min(b.x), a.y.min(b.y), (a.x - b.x).abs(), (a.y - b.y).abs())
    }
    pub fn around(pts: &[P]) -> Rect {
        let Some(f) = pts.first() else { return Rect::default() };
        let (mut a, mut b) = (*f, *f);
        for q in pts {
            a = p(a.x.min(q.x), a.y.min(q.y));
            b = p(b.x.max(q.x), b.y.max(q.y));
        }
        Rect::new(a.x, a.y, b.x - a.x, b.y - a.y)
    }
    pub fn left(&self) -> f64 {
        self.x
    }
    pub fn top(&self) -> f64 {
        self.y
    }
    pub fn right(&self) -> f64 {
        self.x + self.w
    }
    pub fn bottom(&self) -> f64 {
        self.y + self.h
    }
    pub fn center(&self) -> P {
        p(self.x + self.w / 2.0, self.y + self.h / 2.0)
    }
    /// top left, top right, bottom right, bottom left
    pub fn corners(&self) -> [P; 4] {
        [p(self.x, self.y), p(self.right(), self.y), p(self.right(), self.bottom()), p(self.x, self.bottom())]
    }
    pub fn grown(&self, l: f64, t: f64, r: f64, b: f64) -> Rect {
        Rect::new(self.x - l, self.y - t, self.w + l + r, self.h + t + b)
    }
    pub fn moved(&self, dx: f64, dy: f64) -> Rect {
        Rect::new(self.x + dx, self.y + dy, self.w, self.h)
    }
    /// QRectF::contains: the edges belong to it, an empty one holds nothing.
    pub fn contains(&self, q: P) -> bool {
        self.w > 0.0 && self.h > 0.0 && q.x >= self.x && q.x <= self.right() && q.y >= self.y && q.y <= self.bottom()
    }
    pub fn united(&self, o: &Rect) -> Rect {
        let (l, t) = (self.x.min(o.x), self.y.min(o.y));
        Rect::new(l, t, self.right().max(o.right()) - l, self.bottom().max(o.bottom()) - t)
    }
}

/// sin and cos of a turn in degrees, exact at the quarter turns as in Qt.
fn sin_cos(deg: f64) -> (f64, f64) {
    match deg.rem_euclid(360.0) {
        0.0 => (0.0, 1.0),
        90.0 => (1.0, 0.0),
        180.0 => (0.0, -1.0),
        270.0 => (-1.0, 0.0),
        _ => deg.to_radians().sin_cos(),
    }
}
/// Where an area's own coordinates lie on the picture: turned about `c`, then
/// moved. Reckoned in Qt's order, so that a place on an edge falls the same way.
#[derive(Debug, Clone, Copy)]
pub struct Placed {
    s: f64,
    c: f64,
    dx: f64,
    dy: f64,
}
impl Placed {
    pub fn new(pos: P, c: P, deg: f64) -> Placed {
        let (s, k) = sin_cos(deg);
        Placed { s, c: k, dx: c.x + (-c.x * k + -c.y * -s) + pos.x, dy: c.y + (-c.y * k + -c.x * s) + pos.y }
    }
    pub fn out(&self, q: P) -> P {
        p(self.c * q.x + -self.s * q.y + self.dx, self.s * q.x + self.c * q.y + self.dy)
    }
    pub fn back(&self, q: P) -> P {
        let (s, c) = (self.s, self.c);
        let det = c * c + s * s;
        let (dx, dy) = ((-s * self.dy - c * self.dx) / det, (s * self.dx - c * self.dy) / det);
        p(c / det * q.x + s / det * q.y + dx, -s / det * q.x + c / det * q.y + dy)
    }
}
/// `_rot` of canvas.py: a vector turned.
pub fn rot(v: P, deg: f64) -> P {
    let (s, c) = deg.to_radians().sin_cos();
    p(v.x * c - v.y * s, v.x * s + v.y * c)
}

/// The points of an ellipse in a box, close enough to stand for the curve.
pub fn ellipse(r: &Rect) -> Vec<P> {
    let c = r.center();
    (0..180).map(|i| (i as f64 * 2.0).to_radians().sin_cos())
        .map(|(s, k)| p(c.x + r.w / 2.0 * k, c.y + r.h / 2.0 * s)).collect()
}

pub fn inside(poly: &[P], q: P) -> bool {
    let mut odd = false;
    for (i, a) in poly.iter().enumerate() {
        let b = poly[(i + 1) % poly.len()];
        if (a.y > q.y) != (b.y > q.y) && q.x < (b.x - a.x) * (q.y - a.y) / (b.y - a.y) + a.x {
            odd = !odd;
        }
    }
    odd
}
/// Two lines that cross or touch.
fn meet(a: P, b: P, c: P, d: P) -> bool {
    let side = |a: P, b: P, q: P| (b.x - a.x) * (q.y - a.y) - (b.y - a.y) * (q.x - a.x);
    let on = |a: P, b: P, q: P| q.x >= a.x.min(b.x) && q.x <= a.x.max(b.x) && q.y >= a.y.min(b.y) && q.y <= a.y.max(b.y);
    let (d1, d2, d3, d4) = (side(c, d, a), side(c, d, b), side(a, b, c), side(a, b, d));
    ((d1 > 0.0 && d2 < 0.0 || d1 < 0.0 && d2 > 0.0) && (d3 > 0.0 && d4 < 0.0 || d3 < 0.0 && d4 > 0.0))
        || d1 == 0.0 && on(c, d, a) || d2 == 0.0 && on(c, d, b) || d3 == 0.0 && on(a, b, c) || d4 == 0.0 && on(a, b, d)
}
/// Two closed outlines that overlap or touch.
pub fn overlap(a: &[P], b: &[P]) -> bool {
    if a.is_empty() || b.is_empty() {
        return false;
    }
    let (ra, rb) = (Rect::around(a), Rect::around(b));
    if ra.x > rb.right() || rb.x > ra.right() || ra.y > rb.bottom() || rb.y > ra.bottom() {
        return false;
    }
    let edge = |q: &[P], i: usize| (q[i], q[(i + 1) % q.len()]);
    (0..a.len()).any(|i| {
        let (p1, p2) = edge(a, i);
        (0..b.len()).any(|j| {
            let (q1, q2) = edge(b, j);
            meet(p1, p2, q1, q2)
        })
    }) || inside(a, b[0]) || inside(b, a[0])
}

/// Python's round(): to the even one when exactly between.
pub fn round(v: f64) -> f64 {
    v.round_ties_even()
}
/// qRound
pub fn q_round(v: f64) -> i64 {
    if v >= 0.0 { (v + 0.5) as i64 } else { (v - 0.5) as i64 }
}
