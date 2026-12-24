//! Draws a canvas into one pixel buffer: the picture, then everything on it.
use crate::canvas::{Canvas, Draft, Graphic};
use crate::geom::{ellipse, p, Rect, P};
use crate::picture::{self, Place};
use crate::region::*;
use crate::text::{self, Weight};
use crate::types::*;
use tiny_skia::{Color, FillRule, LineCap, LineJoin, Paint, PathBuilder, Pixmap, Stroke, Transform};
use vs_engine::annotate;

/// Selection: violet, a colour no result uses.
pub const SEL: Rgb = [0x7C, 0x5C, 0xFF];
pub const IDLE: Rgb = [0x9A, 0xA7, 0xB4];
pub const GUIDE: Rgb = [0xFF, 0x3B, 0x9A];
const WHITE: Rgb = [255; 3];

pub fn status_colour(status: &str) -> Rgb {
    match status {
        "pass" | "fail" | "warn" | "error" | "search" => rgb(&annotate::colour_hex(status)),
        _ => IDLE,
    }
}
fn result_width() -> f64 {
    annotate::DEFAULT_LINE_SCREEN_PX * annotate::look().scale
}

/// Keeps the drawn picture between frames: panning draws only the new edge,
/// and a change of an area draws no picture at all.
#[derive(Default)]
pub struct Painter {
    base: Vec<u8>,
    key: Option<(u64, Place, usize, usize, Rgb)>,
    out: Option<Pixmap>,
    seen: Option<Seen>,
    image: slint::Image,
}
/// Everything a drawing depends on, to know whether another one is needed.
#[derive(PartialEq)]
struct Seen {
    picture: (u64, Rgb, bool, String),
    view: (f64, (i64, i64), i64, i64, f64, (f64, f64)),
    areas: Vec<Region>,
    results: Vec<Graphic>,
    tags: Vec<crate::canvas::ResultTag>,
    shapes: Vec<crate::canvas::ExtraShape>,
    guides: (Vec<f64>, Vec<f64>),
    drawn: (Option<Draft>, Vec<P>, f64, (String, P)),
    over: (Option<(String, P)>, Option<(i64, i64, i64, i64)>, LabelPolicy, usize),
    look: (f64, [Rgb; 5]),
}
impl Seen {
    fn of(c: &Canvas) -> Seen {
        let areas = c.regions.iter().chain(&c.labels).chain(&c.extras).map(|r| Region { drag: Drag::default(), cursor: None, ..r.clone() }).collect();
        Seen {
            picture: (c.picture_no, c.behind, c.show_grid, if c.img.is_none() { c.placeholder.clone() } else { String::new() }),
            view: (c.qt.k, c.qt.scroll(), c.qt.vw, c.qt.vh, c.dpr, (c.qt.scene.w, c.qt.scene.h)), areas,
            results: c.graphics.clone(), tags: c.tags.clone(), shapes: c.shapes.clone(), guides: c.guides.clone(),
            drawn: (c.draft.clone(), c.pending.clone(), if c.drawing() { c.ants } else { 0.0 }, c.line_label.clone()),
            over: (c.hud.clone(), c.qt.band, c.label_policy, c.n_selected),
            look: (result_width(), ["pass", "fail", "warn", "error", "search"].map(status_colour)),
        }
    }
}

impl Painter {
    /// Whether the canvas looks different from what `image` last gave.
    pub fn changed(&self, c: &Canvas) -> bool {
        self.seen.as_ref() != Some(&Seen::of(c))
    }
    /// The viewport for a window; the same picture again while nothing changed.
    pub fn image(&mut self, c: &Canvas) -> slint::Image {
        let now = Seen::of(c);
        if self.seen.as_ref() != Some(&now) {
            self.paint(c);
            let out = self.out.as_ref().expect("just drawn");
            // opaque: three bytes a pixel are quicker to show than four
            let mut b = slint::SharedPixelBuffer::<slint::Rgb8Pixel>::new(out.width(), out.height());
            for (o, q) in b.make_mut_slice().iter_mut().zip(out.data().chunks_exact(4)) {
                *o = slint::Rgb8Pixel::new(q[0], q[1], q[2]);
            }
            self.image = slint::Image::from_rgb8(b);
            self.seen = Some(now);
        }
        self.image.clone()
    }
    pub fn new() -> Painter {
        Painter::default()
    }
    /// The viewport (`Canvas::viewport`) in physical pixels, RGBA, opaque.
    pub fn paint(&mut self, c: &Canvas) -> &Pixmap {
        let dpr = c.dpr.max(0.1);
        let w = ((c.qt.vw as f64 * dpr).round() as usize).max(1);
        let h = ((c.qt.vh as f64 * dpr).round() as usize).max(1);
        let (sx, sy) = c.qt.scroll();
        let at = Place { k: c.qt.k * dpr, ox: (-sx as f64 * dpr).round() as i64, oy: (-sy as f64 * dpr).round() as i64 };
        self.picture(c, at, w, h);
        if self.out.as_ref().is_none_or(|o| (o.width() as usize, o.height() as usize) != (w, h)) {
            self.out = Pixmap::new(w as u32, h as u32);
        }
        let out = self.out.as_mut().expect("a view of some size");
        out.data_mut().copy_from_slice(&self.base);
        Pen2 { px: out, k: at.k, o: p(at.ox as f64, at.oy as f64), s: dpr * (c.qt.k / c.qt.k.max(0.02)), dpr, t: Transform::identity(), alpha: 1.0 }.all(c);
        self.out.as_ref().expect("just drawn")
    }
    fn picture(&mut self, c: &Canvas, at: Place, w: usize, h: usize) {
        let key = (c.picture_no, at, w, h, c.behind);
        if self.key == Some(key) {
            return;
        }
        let m = c.img.as_ref();
        let old = self.key.replace(key).filter(|o| (o.0, o.1.k, o.2, o.3, o.4) == (key.0, at.k, w, h, c.behind));
        let (dx, dy) = old.map_or((i64::MAX, 0), |o| (at.ox - o.1.ox, at.oy - o.1.oy));
        if dx.unsigned_abs() as usize >= w || dy.unsigned_abs() as usize >= h {
            self.base.resize(w * h * 4, 0);
            return picture::draw(&mut self.base, w, (0, 0, w, h), m, at, c.behind);
        }
        // moved: keep what is still there
        let (ax, ay) = (dx.unsigned_abs() as usize, dy.unsigned_abs() as usize);
        let line = |y: usize| y * w * 4;
        for i in 0..h - ay {
            let (from, to) = if dy > 0 { (h - ay - 1 - i, h - 1 - i) } else { (i + ay, i) };
            let (a, b) = if dx > 0 { (0, ax) } else { (ax, 0) };
            let n = (w - ax) * 4;
            self.base.copy_within(line(from) + a * 4..line(from) + a * 4 + n, line(to) + b * 4);
        }
        let (ya, yb) = if dy > 0 { (0, ay) } else { (h - ay, h) };
        picture::draw(&mut self.base, w, (0, ya, w, yb), m, at, c.behind);
        let (xa, xb) = if dx > 0 { (0, ax) } else { (w - ax, w) };
        let (yc, yd) = if dy > 0 { (ay, h) } else { (0, h - ay) };
        picture::draw(&mut self.base, w, (xa, yc, xb, yd), m, at, c.behind);
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Line {
    Solid,
    /// Qt's dash and dot lines, and how far along the pattern starts
    Dash(f64),
    Dot,
}
/// Draws in the turned coordinates of one area, in physical pixels.
struct Pen2<'a> {
    px: &'a mut Pixmap,
    k: f64,
    o: P,
    /// physical pixels for one of canvas.py's screen pixels
    s: f64,
    dpr: f64,
    t: Transform,
    alpha: f64,
}

fn path(pts: &[P], closed: bool) -> Option<tiny_skia::Path> {
    let mut b = PathBuilder::new();
    for (i, q) in pts.iter().enumerate() {
        if i == 0 { b.move_to(q.x as f32, q.y as f32) } else { b.line_to(q.x as f32, q.y as f32) }
    }
    if closed {
        b.close();
    }
    b.finish()
}
fn oval(r: &Rect) -> Option<tiny_skia::Path> {
    tiny_skia::Rect::from_xywh(r.x as f32, r.y as f32, r.w as f32, r.h as f32).and_then(PathBuilder::from_oval)
}
fn rounded(r: &Rect, rad: f64) -> Option<tiny_skia::Path> {
    let rad = rad.min(r.w / 2.0).min(r.h / 2.0).max(0.0) as f32;
    let (l, t, rt, b) = (r.x as f32, r.y as f32, r.right() as f32, r.bottom() as f32);
    let c = rad * 0.447_715;
    let mut q = PathBuilder::new();
    q.move_to(l + rad, t);
    q.line_to(rt - rad, t);
    q.cubic_to(rt - c, t, rt, t + c, rt, t + rad);
    q.line_to(rt, b - rad);
    q.cubic_to(rt, b - c, rt - c, b, rt - rad, b);
    q.line_to(l + rad, b);
    q.cubic_to(l + c, b, l, b - c, l, b - rad);
    q.line_to(l, t + rad);
    q.cubic_to(l, t + c, l + c, t, l + rad, t);
    q.close();
    q.finish()
}

impl Pen2<'_> {
    fn paint(&self, c: Rgb, a: u8) -> Paint<'static> {
        let mut q = Paint { anti_alias: true, ..Paint::default() };
        q.set_color(Color::from_rgba8(c[0], c[1], c[2], (a as f64 * self.alpha).round() as u8));
        q
    }
    fn fill(&mut self, q: Option<tiny_skia::Path>, c: Rgb, a: u8) {
        if let Some(q) = q {
            self.px.fill_path(&q, &self.paint(c, a), FillRule::Winding, self.t, None);
        }
    }
    fn stroke(&mut self, q: Option<tiny_skia::Path>, c: Rgb, a: u8, w: f64) {
        if let Some(q) = q {
            let st = Stroke { width: w as f32, line_cap: LineCap::Square, line_join: LineJoin::Bevel, ..Stroke::default() };
            self.px.stroke_path(&q, &self.paint(c, a), &st, self.t, None);
        }
    }
    /// An outline through points, whole or in dashes.
    fn outline(&mut self, pts: &[P], closed: bool, c: Rgb, a: u8, w: f64, l: Line) {
        let (on, off, start) = match l {
            Line::Solid => return self.stroke(path(pts, closed), c, a, w),
            Line::Dash(o) => (4.0 * w, 2.0 * w, o * w),
            Line::Dot => (w, 2.0 * w, 0.0),
        };
        // only the dashes that can be seen: zoomed in, an outline is miles long
        let view = Rect::new(0.0, 0.0, self.px.width() as f64, self.px.height() as f64);
        let Some(inv) = self.t.invert() else { return };
        let seen = Rect::around(&view.corners().map(|q| {
            let mut v = tiny_skia::Point::from_xy(q.x as f32, q.y as f32);
            inv.map_point(&mut v);
            p(v.x as f64, v.y as f64)
        })).grown(w, w, w, w);
        let mut b = PathBuilder::new();
        let mut along = start.rem_euclid(on + off);
        let n = if closed { pts.len() } else { pts.len().saturating_sub(1) };
        for i in 0..n {
            let (q, r) = (pts[i], pts[(i + 1) % pts.len()]);
            let d = r - q;
            let len = d.x.hypot(d.y);
            if let Some((t0, t1)) = clip(q, d, &seen).filter(|_| len > 0.0) {
                let mut at = ((along + t0 * len) / (on + off)).floor() * (on + off) - along;
                while at < t1 * len {
                    let (f, g) = ((at.max(0.0)) / len, ((at + on).min(len)) / len);
                    if g > f {
                        b.move_to((q.x + d.x * f) as f32, (q.y + d.y * f) as f32);
                        b.line_to((q.x + d.x * g) as f32, (q.y + d.y * g) as f32);
                    }
                    at += on + off;
                }
            }
            along = (along + len).rem_euclid(on + off);
        }
        self.stroke(b.finish(), c, a, w);
    }
    fn words(&mut self, t: &str, wt: Weight, px: f64, x: f64, base: f64, c: Rgb) {
        self.fill(text::outline(t, wt, px as f32, x as f32, base as f32), c, 255);
    }
    /// The baseline that puts letters in the middle of a line of this height.
    fn base(top: f64, h: f64, px: f64) -> f64 {
        let (a, d) = text::ascent_descent(px);
        top + (h - a - d) / 2.0 + a
    }
    /// From the picture to physical pixels, without an area's turn.
    fn at(&self, q: P) -> P {
        p(q.x * self.k + self.o.x, q.y * self.k + self.o.y)
    }
    fn rect_at(&self, r: &Rect) -> Rect {
        let a = self.at(p(r.x, r.y));
        Rect::new(a.x, a.y, r.w * self.k, r.h * self.k)
    }

    fn all(&mut self, c: &Canvas) {
        enum It<'a> {
            Region(&'a Region),
            Graphic(&'a Graphic),
            Tag(&'a crate::canvas::ResultTag),
            Shape(&'a crate::canvas::ExtraShape),
            Guides,
            Draft,
        }
        let free = |t: &str| c.region(t).is_none_or(|r| !r.visible);
        let mut v: Vec<(f64, u64, It)> = c.regions.iter().chain(&c.labels).chain(&c.extras).filter(|r| r.visible)
            .map(|r| (r.z, r.uid, It::Region(r))).collect();
        v.extend(c.graphics.iter().filter(|g| !g.region || free(&g.tool)).map(|g| (20.0, 0, It::Graphic(g))));
        v.extend(c.tags.iter().filter(|t| free(&t.tool)).map(|t| (29.0, 0, It::Tag(t))));
        v.extend(c.shapes.iter().map(|s| (s.z, s.id, It::Shape(s))));
        v.push((50.0, u64::MAX, It::Guides));
        v.push((70.0, u64::MAX, It::Draft));
        v.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for (_, _, it) in v {
            match it {
                It::Region(r) => self.region(c, r),
                It::Graphic(g) => self.graphic(g),
                It::Tag(t) => {
                    let r = self.rect_at(&t.rect);
                    self.tag(&r, &t.lines, status_colour(&t.status), c.picture_long(), t.lift, t.floor);
                }
                It::Shape(s) => self.shape(&s.shape, &s.pen),
                It::Guides => {
                    let (h, w) = (c.qt.scene.h, c.qt.scene.w);
                    for x in &c.guides.0 {
                        self.shape(&Shape::Line(p(*x, 0.0), p(*x, h)), &Pen::dashed(GUIDE, 1.0));
                    }
                    for y in &c.guides.1 {
                        self.shape(&Shape::Line(p(0.0, *y), p(w, *y)), &Pen::dashed(GUIDE, 1.0));
                    }
                }
                It::Draft => self.draft(c),
            }
        }
        if let Some((t, at)) = &c.hud {
            let (d, px) = (self.dpr, 8.5 * 96.0 / 72.0 * self.dpr);
            let a = self.at(*at);
            let (up, down) = text::ascent_descent(px);
            let w = text::width(t, Weight::Bold, px);
            self.fill(rounded(&Rect::new(a.x + 15.0 * d, a.y + 19.0 * d, w + 14.0 * d, up + down + 6.0 * d), 6.0 * d), [20, 22, 26], 225);
            self.words(t, Weight::Bold, px, a.x + 22.0 * d, a.y + 22.0 * d + up, WHITE);
        }
        self.grid(c);
        if let Some((x, y, w, h)) = c.qt.band {
            let r = [x, y, w - 1, h - 1].map(|v| v as f64 * self.dpr);
            let r = Rect::new(r[0] + 0.5, r[1] + 0.5, r[2], r[3]);
            self.fill(path(&r.corners(), true), SEL, 36);
            self.outline(&r.corners(), true, SEL, 220, self.dpr, Line::Solid);
        }
        if c.img.is_none() && !c.placeholder.is_empty() {
            self.placeholder(&c.placeholder);
        }
    }
    fn placeholder(&mut self, t: &str) {
        let px = 13.0 * self.dpr;
        let (w, h) = (self.px.width() as f64, self.px.height() as f64);
        let most = w - 32.0 * self.dpr;
        let mut lines: Vec<String> = vec![];
        for par in t.split('\n') {
            let mut l = String::new();
            for word in par.split(' ') {
                let longer = if l.is_empty() { word.to_string() } else { format!("{l} {word}") };
                if !l.is_empty() && text::width(&longer, Weight::Regular, px) > most {
                    lines.push(std::mem::replace(&mut l, word.into()));
                } else {
                    l = longer;
                }
            }
            lines.push(l);
        }
        let (a, d) = text::ascent_descent(px);
        let top = (h - (a + d) * lines.len() as f64) / 2.0;
        for (i, l) in lines.iter().enumerate() {
            let x = (w - text::width(l, Weight::Regular, px)) / 2.0;
            self.words(l, Weight::Regular, px, x, top + (a + d) * i as f64 + a, [0x9A; 3]);
        }
    }
    /// Lines between the picture's pixels at 8x and above.
    fn grid(&mut self, c: &Canvas) {
        let Some(m) = c.img.as_ref().filter(|_| c.show_grid && c.qt.k >= 8.0) else { return };
        let (w, h) = (self.px.width() as f64, self.px.height() as f64);
        let cut = |v: f64, o: f64, n: usize| ((v - o) / self.k).clamp(0.0, n as f64);
        let (x0, x1) = (cut(0.0, self.o.x, m.cols()).floor(), cut(w, self.o.x, m.cols()).ceil());
        let (y0, y1) = (cut(0.0, self.o.y, m.rows()).floor(), cut(h, self.o.y, m.rows()).ceil());
        let mut b = PathBuilder::new();
        let mid = |v: f64| (v.floor() + 0.5) as f32;
        for x in x0 as i64..=x1 as i64 {
            let (a, z) = (self.at(p(x as f64, y0)), self.at(p(x as f64, y1)));
            b.move_to(mid(a.x), a.y as f32);
            b.line_to(mid(a.x), z.y as f32);
        }
        for y in y0 as i64..=y1 as i64 {
            let (a, z) = (self.at(p(x0, y as f64)), self.at(p(x1, y as f64)));
            b.move_to(a.x as f32, mid(a.y));
            b.line_to(z.x as f32, mid(a.y));
        }
        self.stroke(b.finish(), WHITE, 60, 1.0);
    }
    fn shape(&mut self, s: &Shape, pen: &Pen) {
        let w = pen.width.max(1.0) * self.dpr;
        let l = if pen.dashed { Line::Dash(0.0) } else { Line::Solid };
        let (pts, closed) = match s {
            Shape::Line(a, b) => (vec![self.at(*a), self.at(*b)], false),
            Shape::Rect(r) => (self.rect_at(r).corners().to_vec(), true),
            Shape::Ellipse(r) if !pen.dashed => return self.stroke(oval(&self.rect_at(r)), pen.colour, pen.alpha, w),
            Shape::Ellipse(r) => (ellipse(&self.rect_at(r)), true),
            Shape::Polygon(v) => (v.iter().map(|q| self.at(*q)).collect(), true),
        };
        self.outline(&pts, closed, pen.colour, pen.alpha, w, l);
    }
    fn graphic(&mut self, g: &Graphic) {
        let (s, pen) = g.look();
        self.shape(&s, &pen);
    }
    fn draft(&mut self, c: &Canvas) {
        let (l, w) = (Line::Dash(c.ants), 1.6 * self.dpr);
        if c.pending.len() > 1 {
            let v: Vec<P> = c.pending.iter().map(|q| self.at(*q)).collect();
            self.outline(&v, true, SEL, 255, self.dpr, l);
        }
        match &c.draft {
            Some(Draft::Rect(r)) => {
                let v = self.rect_at(r).corners();
                self.fill(path(&v, true), SEL, 30);
                self.outline(&v, true, SEL, 255, w, l);
            }
            Some(Draft::Ellipse(r)) => {
                let v = ellipse(&self.rect_at(r));
                self.fill(path(&v, true), SEL, 30);
                self.outline(&v, true, SEL, 255, w, l);
            }
            Some(Draft::Label(r)) => {
                let v = self.rect_at(r).corners();
                self.outline(&v, true, (c.class_look)(c.new_class).0, 255, self.dpr, l);
            }
            Some(Draft::Line(a, b)) => {
                let (a, b) = (self.at(*a), self.at(*b));
                self.outline(&[a, b], false, SEL, 255, w, l);
                let px = 14.0 * self.dpr;
                let q = self.at(c.line_label.1);
                self.words(&c.line_label.0, Weight::Bold, px, q.x, q.y + text::ascent_descent(px).0, SEL);
            }
            None => {}
        }
    }
    /// A check's result in words on its box `r` (physical pixels); the top of it.
    fn tag(&mut self, r: &Rect, lines: &[String], col: Rgb, long: f64, lift: f64, floor: (f64, f64)) -> f64 {
        let k = self.k;
        let on_picture = Rect::new(r.x / k, r.y / k, r.w / k, r.h / k);
        let t = result_tag(&on_picture, lines, long, floor);
        let b = Rect::new(t.rect.x * k, (t.rect.y - lift) * k, t.rect.w * k, t.rect.h * k);
        let (th, px, pad) = (t.line * k, t.px * k, t.pad * k);
        self.fill(rounded(&b, th * 0.18), col, 240);
        for (i, l) in lines.iter().enumerate() {
            self.words(l, Weight::SemiBold, px, b.x + pad, Self::base(b.y + i as f64 * th, th, px), ink_on(col));
        }
        b.y
    }

    fn region(&mut self, c: &Canvas, r: &Region) {
        let (k, s) = (self.k, self.s);
        let l = r.local_rect();
        let bx = Rect::new(l.x * k, l.y * k, l.w * k, l.h * k);
        let m = bx.center();
        let angle = if let Body::Extra(b) = &r.body { b.angle } else { r.angle };
        self.t = Transform::from_rotate_at(angle as f32, m.x as f32, m.y as f32)
            .post_translate((r.pos.x * k + self.o.x) as f32, (r.pos.y * k + self.o.y) as f32);
        self.alpha = r.opacity;
        match &r.body {
            Body::Extra(b) => self.extra(b, &bx),
            _ => self.area(c, r, &bx, s),
        }
        (self.t, self.alpha) = (Transform::identity(), 1.0);
    }
    fn extra(&mut self, b: &ExtraBox, bx: &Rect) {
        let d = self.dpr;
        let pts = if b.ellipse { ellipse(bx) } else { bx.corners().to_vec() };
        if let Some((c, a)) = b.fill {
            self.fill(path(&pts, true), c, a);
        }
        self.outline(&pts, true, b.pen.colour, b.pen.alpha, b.pen.width.max(1.0) * d, if b.pen.dashed { Line::Dash(0.0) } else { Line::Solid });
        if b.handles {
            for g in [Grip::TL, Grip::TR, Grip::BR, Grip::BL, Grip::TM, Grip::BM, Grip::ML, Grip::MR] {
                self.dot(g.at(bx), 4.5 * d, b.pen.colour, 1.6 * d);
            }
        }
        if let Some((t, c)) = &b.label {
            let px = 8.5 * 96.0 / 72.0 * d;
            // the words stay level when the box is turned
            let mut at = tiny_skia::Point::from_xy(bx.x as f32, (bx.y - 18.0 * d) as f32);
            self.t.map_point(&mut at);
            let was = std::mem::replace(&mut self.t, Transform::identity());
            self.words(t, Weight::SemiBold, px, at.x as f64, at.y as f64 + text::ascent_descent(px).0, *c);
            self.t = was;
        }
    }
    /// A round white handle.
    fn dot(&mut self, q: P, rad: f64, c: Rgb, w: f64) {
        let o = || oval(&Rect::new(q.x - rad, q.y - rad, 2.0 * rad, 2.0 * rad));
        self.fill(o(), WHITE, 255);
        self.stroke(o(), c, 255, w);
    }
    fn area(&mut self, c: &Canvas, r: &Region, bx: &Rect, s: f64) {
        let sel = r.selected;
        let base = r.colour.unwrap_or_else(|| r.status.as_deref().map_or(IDLE, status_colour));
        let col = if sel { SEL } else { base };
        let hover = r.hover && !sel && r.is_box();
        let strong = r.status.is_some() || sel || hover;
        let w = if strong { result_width() } else { 1.25 } * s;
        let line = if strong { Line::Solid } else { Line::Dash(0.0) };
        let round = r.is_ellipse();
        let k = self.k;
        let pts = match &r.body {
            Body::Poly(v) => v.iter().map(|q| p(q.x * k, q.y * k)).collect(),
            _ if round => ellipse(bx),
            _ => bx.corners().to_vec(),
        };
        if sel && r.is_box() {
            self.stroke(path(&pts, true), col, 60, w + 5.0 * s);
        }
        self.fill(path(&pts, true), col, match (r.is_polygon(), sel, hover) {
            (true, true, _) => 26,
            (true, ..) => 12,
            (_, true, _) => 30,
            (.., true) => 22,
            _ => 10,
        });
        self.outline(&pts, true, col, 255, w, line);
        let hs = HANDLE * s;
        if sel && r.is_polygon() {
            self.outline(&bx.corners(), true, SEL, 90, self.dpr, Line::Dot);
            for g in r.handles() {
                let q = g.at(bx);
                let v = Rect::new(q.x - hs, q.y - hs, 2.0 * hs, 2.0 * hs).corners();
                self.fill(path(&v, true), WHITE, 255);
                self.outline(&v, true, SEL, 255, self.dpr, Line::Solid);
            }
            for q in &pts {
                self.dot(*q, hs, SEL, self.dpr);
            }
        } else if sel {
            if round {
                let m = bx.center();
                self.outline(&[p(bx.x, m.y), p(bx.right(), m.y)], false, col, 110, s, Line::Dot);
                self.outline(&[p(m.x, bx.y), p(m.x, bx.bottom())], false, col, 110, s, Line::Dot);
            }
            if r.locked { self.lock(bx, s) } else { self.handles(r, bx, s) }
        }
        let mut top = bx.y;
        if let Some(cap) = &r.caption {
            top = self.tag(bx, &cap.lines, base, cap.long, r.lift, r.floor);
        }
        if !c.show_label(r) || r.caption.is_some() && !sel {
            return;
        }
        let px = 8.0 * 96.0 / 72.0 * s;
        let (a, d) = text::ascent_descent(px);
        let th = a + d + 3.0 * s;
        let name = r.text.as_deref().filter(|t| !t.is_empty()).unwrap_or(&r.tool_id);
        let tw = text::width(name, Weight::SemiBold, px);
        let b = Rect::new(bx.x, top - th - 4.0 * s, tw + 12.0 * s, th);
        self.fill(rounded(&b, th / 2.0), col, 235);
        self.words(name, Weight::SemiBold, px, b.x + 6.0 * s, Self::base(b.y, th, px), ink_on(col));
        if !sel || r.is_polygon() || c.n_selected > MANY_SELECTED {
            return;
        }
        let v = r.local_rect();
        let int = |v: f64| crate::geom::round(v) as i64;
        let mut dims = if !round {
            format!("{} × {}", int(v.w), int(v.h))
        } else if (v.w - v.h).abs() < 1.0 {
            format!("r {}", int(v.w / 2.0))
        } else {
            format!("rx {} · ry {}", int(v.w / 2.0), int(v.h / 2.0))
        };
        if r.angle.abs() > 1e-6 {
            dims += &format!("  ∠ {:.1}°", r.signed_angle());
        }
        let dw = text::width(&dims, Weight::SemiBold, px);
        let b = Rect::new(bx.center().x - dw / 2.0 - 8.0 * s, bx.bottom() + 8.0 * s, dw + 16.0 * s, th);
        self.fill(rounded(&b, th / 2.0), SEL, 255);
        self.words(&dims, Weight::SemiBold, px, b.x + 8.0 * s, Self::base(b.y, th, px), ink_on(SEL));
    }
    fn handles(&mut self, r: &Region, bx: &Rect, s: f64) {
        let hs = HANDLE * s;
        let m = bx.center();
        for g in r.handles() {
            let q = g.at(bx);
            if r.is_ellipse() {
                self.dot(q, hs * 1.15, SEL, 1.5 * s);
                continue;
            }
            let (w, h) = match (g.horizontal(), g.vertical()) {
                (false, _) => (hs * 2.9, hs * 1.45),
                (_, false) => (hs * 1.45, hs * 2.9),
                _ => (hs * 2.5, hs * 2.5),
            };
            let (b, rad, e) = (Rect::new(q.x - w / 2.0, q.y - h / 2.0, w, h), w.min(h) / 2.0, 0.6 * s);
            self.fill(rounded(&b.moved(0.0, 0.9 * s).grown(e, e, e, e), rad + e), [0; 3], 55);
            self.fill(rounded(&b, rad), WHITE, 255);
            self.stroke(rounded(&b, rad), SEL, 255, 1.6 * s);
        }
        if r.is_ellipse() {
            let a = hs * 1.6;
            self.outline(&[p(m.x - a, m.y), p(m.x + a, m.y)], false, SEL, 255, 1.5 * s, Line::Solid);
            self.outline(&[p(m.x, m.y - a), p(m.x, m.y + a)], false, SEL, 255, 1.5 * s, Line::Solid);
        }
        if r.layer == Layer::Tools {
            let g = p(m.x, bx.y - 24.0 * s);
            self.outline(&[p(m.x, bx.y), g], false, SEL, 255, 1.5 * s, Line::Solid);
            self.dot(g, hs * 1.3, SEL, 1.5 * s);
        }
    }
    /// A locked area shows a padlock instead of handles.
    fn lock(&mut self, bx: &Rect, s: f64) {
        let c = p(bx.right() - 9.0 * s, bx.y + 9.0 * s);
        self.fill(rounded(&Rect::new(c.x - 8.0 * s, c.y - 8.0 * s, 16.0 * s, 16.0 * s), 4.0 * s), [12, 14, 17], 200);
        let arc: Vec<P> = (0..=16).map(|i| (i as f64 * 180.0 / 16.0).to_radians())
            .map(|a| p(c.x + 3.0 * s * a.cos(), c.y - 3.0 * s - 3.0 * s * a.sin())).collect();
        self.outline(&arc, false, WHITE, 255, 1.3 * s, Line::Solid);
        self.fill(rounded(&Rect::new(c.x - 4.5 * s, c.y - 2.0 * s, 9.0 * s, 7.0 * s), 1.5 * s), WHITE, 255);
    }
}

/// The part (0 to 1) of a line from `q` along `d` inside a box.
fn clip(q: P, d: P, r: &Rect) -> Option<(f64, f64)> {
    let (mut a, mut b) = (0f64, 1f64);
    for (o, v, lo, hi) in [(q.x, d.x, r.left(), r.right()), (q.y, d.y, r.top(), r.bottom())] {
        if v.abs() < 1e-12 {
            if o < lo || o > hi {
                return None;
            }
            continue;
        }
        let (t, u) = ((lo - o) / v, (hi - o) / v);
        a = a.max(t.min(u));
        b = b.min(t.max(u));
    }
    (a < b).then_some((a, b))
}

impl Graphic {
    fn look(&self) -> (Shape, Pen) {
        let search = self.status == "search";
        let w = if search { 1.0 } else if self.region { result_width() } else { (result_width() - 1.0).max(1.5) };
        let pts = &self.points;
        let round = |c: P, r: f64| Shape::Ellipse(Rect::new(c.x - r, c.y - r, 2.0 * r, 2.0 * r));
        let s = match self.kind.as_str() {
            "rect" if pts.len() >= 2 => Shape::Rect(Rect::between(pts[0], pts[1])),
            "line" if pts.len() >= 2 => Shape::Line(pts[0], pts[pts.len() - 1]),
            "poly" => Shape::Polygon(pts.clone()),
            "circle" if pts.len() >= 2 => round(pts[0], (pts[1].x - pts[0].x).hypot(pts[1].y - pts[0].y)),
            _ => round(pts[0], 3.0),
        };
        (s, Pen { dashed: search, ..Pen::solid(status_colour(&self.status), w) })
    }
    /// Qt's bounding box: the outline with half its pen round it, the ends of
    /// a line (a polygon's too) square.
    pub(crate) fn extent(&self) -> Rect {
        let (s, pen) = self.look();
        let h = pen.width / 2.0;
        let pts = match s {
            Shape::Rect(r) | Shape::Ellipse(r) => return r.grown(h, h, h, h),
            Shape::Line(a, b) => vec![a, b],
            Shape::Polygon(v) => v,
        };
        let mut out = pts.clone();
        for (i, q) in pts.windows(2).enumerate() {
            let (dx, dy) = (q[1].x - q[0].x, q[1].y - q[0].y);
            let n = dx.hypot(dy);
            if n == 0.0 {
                continue;
            }
            let (u, side) = (p(dx / n * h, dy / n * h), p(-dy / n * h, dx / n * h));
            let a = if i == 0 { q[0] - u } else { q[0] };
            let b = if i + 2 == pts.len() { q[1] + u } else { q[1] };
            out.extend([a + side, a - side, b + side, b - side]);
        }
        Rect::around(&out)
    }
}
