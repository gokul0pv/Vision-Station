//! One area on the picture: a box, an ellipse or a polygon, and the boxes and
//! lines a window adds for itself.
use crate::geom::{ellipse, p, rot, round, Placed, Rect, P};
use crate::text;
use crate::types::{Cursor, Layer, Mods, Roi};

pub const SNAP: f64 = 7.0; // screen pixels
pub const HANDLE: f64 = 4.5; // half a resize handle, screen pixels
pub const ROT_ZONE: f64 = 18.0; // how far outside a corner the pointer turns the area
pub const MANY_SELECTED: usize = 3; // more than this: no name and size on each

/// A solid colour, red green blue.
pub type Rgb = [u8; 3];

pub fn rgb(hex: &str) -> Rgb {
    let v = u32::from_str_radix(hex.trim_start_matches('#'), 16).unwrap_or(0);
    [(v >> 16) as u8, (v >> 8) as u8, v as u8]
}

/// How a window's own graphic is drawn. Widths are screen pixels at any zoom.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pen {
    pub colour: Rgb,
    pub alpha: u8,
    pub width: f64,
    pub dashed: bool,
}
impl Pen {
    pub fn solid(colour: Rgb, width: f64) -> Pen {
        Pen { colour, alpha: 255, width, dashed: false }
    }
    pub fn dashed(colour: Rgb, width: f64) -> Pen {
        Pen { dashed: true, ..Pen::solid(colour, width) }
    }
}

/// A window's own lines and outlines (centre cross, grid, an area waiting for
/// its check). They take no clicks.
#[derive(Debug, Clone, PartialEq)]
pub enum Shape {
    Line(P, P),
    Rect(Rect),
    Ellipse(Rect),
    Polygon(Vec<P>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Grip {
    TL,
    TM,
    TR,
    ML,
    MR,
    BL,
    BM,
    BR,
    Rot,
}
impl Grip {
    pub fn opposite(self) -> Grip {
        use Grip::*;
        match self {
            TL => BR,
            TR => BL,
            BL => TR,
            BR => TL,
            TM => BM,
            BM => TM,
            ML => MR,
            MR => ML,
            Rot => Rot,
        }
    }
    fn direction(self) -> f64 {
        use Grip::*;
        match self {
            MR | Rot => 0.0,
            BR => 45.0,
            BM => 90.0,
            BL => 135.0,
            ML => 180.0,
            TL => 225.0,
            TM => 270.0,
            TR => 315.0,
        }
    }
    pub fn horizontal(self) -> bool {
        !matches!(self, Grip::TM | Grip::BM | Grip::Rot)
    }
    pub fn vertical(self) -> bool {
        !matches!(self, Grip::ML | Grip::MR | Grip::Rot)
    }
    /// The double arrow of this grip on an area turned by `angle`.
    pub fn cursor(self, angle: f64) -> Cursor {
        if self == Grip::Rot {
            return Cursor::Rotate;
        }
        let d = round((self.direction() + angle).rem_euclid(180.0) / 45.0) as usize % 4;
        [Cursor::SizeHor, Cursor::SizeFDiag, Cursor::SizeVer, Cursor::SizeBDiag][d]
    }
    pub fn at(self, r: &Rect) -> P {
        use Grip::*;
        let c = r.center();
        match self {
            TL => p(r.x, r.y),
            TM => p(c.x, r.y),
            TR => p(r.right(), r.y),
            ML => p(r.x, c.y),
            MR => p(r.right(), c.y),
            BL => p(r.x, r.bottom()),
            BM => p(c.x, r.bottom()),
            BR => p(r.right(), r.bottom()),
            Rot => c,
        }
    }
}

/// What a drag remembers from its start.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Drag {
    pub grab: Option<Grip>,
    pub origin: Rect,
    pub origin_angle: f64,
    pub mods: Mods,
    pub dup_armed: bool,
    pub shift_select: bool,
    pub shift_toggle: bool,
    pub shift_moved: bool,
    pub rotating: bool,
    pub rot_centre: P,
    pub rot_start: f64,
    pub anchor: P,
    pub centre0: P,
    pub vertex: Option<usize>,
    pub scale: Option<Grip>,
    pub start_pts: Vec<P>,
    // an extra box
    pub zone: Option<Zone>,
    pub start: P,
    pub moved: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Zone {
    Move,
    Rot,
    /// top, bottom, left, right
    Side(bool, bool, bool, bool),
}

/// The result's words on an area's corner.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Caption {
    pub lines: Vec<String>,
    /// the picture's long side
    pub long: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Body {
    /// width and height; the place is `pos`, the turn is about the centre
    Box { w: f64, h: f64, ellipse: bool },
    /// points as on the picture, moved by `pos`
    Poly(Vec<P>),
    /// a window's own box (EditableBox): fixed place, own handles
    Extra(ExtraBox),
}

/// A box a window lays over the picture: moved, resized, turned and clicked,
/// but no check's area (the search area and the found parts, an area drawn
/// before its check is chosen).
#[derive(Debug, Clone, PartialEq)]
pub struct ExtraBox {
    /// before its turn
    pub rect: Rect,
    /// degrees about its centre
    pub angle: f64,
    pub ellipse: bool,
    /// round grips at corners and sides
    pub handles: bool,
    pub pen: Pen,
    /// fill and its strength
    pub fill: Option<(Rgb, u8)>,
    /// a small caption above it, the same size at any zoom
    pub label: Option<(String, Rgb)>,
    pub tooltip: String,
    pub z: f64,
}
impl ExtraBox {
    pub fn new(roi: Roi, pen: Pen) -> ExtraBox {
        let [x, y, w, h] = roi.map(|v| v as f64);
        ExtraBox { rect: Rect::new(x, y, w, h), angle: 0.0, ellipse: false, handles: false, pen, fill: None, label: None, tooltip: String::new(), z: 45.0 }
    }
    /// The box as whole pixels, and its turn from -180 to 180.
    pub fn geometry(&self) -> (Roi, f64) {
        let r = &self.rect;
        ([round(r.x) as i64, round(r.y) as i64, (round(r.w) as i64).max(1), (round(r.h) as i64).max(1)],
         round(signed(self.angle) * 100.0) / 100.0)
    }
    pub(crate) const EDGE: f64 = 7.0;
    pub(crate) const ROT: f64 = 16.0;
    pub(crate) fn zone(&self, q: P, k: f64) -> Option<Zone> {
        let (r, e, rz) = (&self.rect, Self::EDGE / k, Self::ROT / k);
        if !r.grown(e, e, e, e).contains(q) {
            return r.corners().iter().any(|c| (q.x - c.x).abs() <= rz && (q.y - c.y).abs() <= rz).then_some(Zone::Rot);
        }
        let top = (q.y - r.top()).abs() <= e;
        let bottom = !top && (q.y - r.bottom()).abs() <= e;
        let left = (q.x - r.left()).abs() <= e;
        let right = !left && (q.x - r.right()).abs() <= e;
        Some(if top || bottom || left || right { Zone::Side(top, bottom, left, right) } else { Zone::Move })
    }
}

/// The angle as people read it, -180 to 180.
pub fn signed(a: f64) -> f64 {
    let a = a.rem_euclid(360.0);
    if a > 180.0 { a - 360.0 } else { a }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Region {
    pub(crate) uid: u64,
    pub tool_id: String,
    pub body: Body,
    pub pos: P,
    pub angle: f64,
    /// "pass", "fail", "warn", "error"
    pub status: Option<String>,
    pub colour: Option<Rgb>,
    pub text: Option<String>,
    pub layer: Layer,
    pub locked: bool,
    pub visible: bool,
    pub opacity: f64,
    pub tooltip: String,
    /// a training label's class
    pub cls: i64,
    pub caption: Option<Caption>,
    pub(crate) selected: bool,
    pub(crate) hover: bool,
    pub(crate) selectable: bool,
    pub(crate) movable: bool,
    pub(crate) cursor: Option<Cursor>,
    pub(crate) z: f64,
    pub(crate) drag: Drag,
    // kept when the words go, as Python's attributes are
    pub(crate) lift: f64,
    pub(crate) floor: (f64, f64),
}

impl Region {
    pub(crate) fn new(uid: u64, tool_id: &str, body: Body, pos: P, angle: f64) -> Region {
        let z = if let Body::Extra(b) = &body { b.z } else { 0.0 };
        let mut r = Region {
            uid, tool_id: tool_id.into(), body, pos, angle, status: None, colour: None, text: None, layer: Layer::Tools,
            locked: false, visible: true, opacity: 1.0, tooltip: String::new(), cls: 0, caption: None, selected: false,
            hover: false, selectable: true, movable: true, cursor: None, z, drag: Drag::default(), lift: 0.0, floor: (0.0, 0.0),
        };
        if r.is_extra() {
            (r.selectable, r.movable) = (false, false);
        }
        r
    }
    pub(crate) fn of_roi(uid: u64, tool_id: &str, roi: [f64; 4], angle: f64, ellipse: bool) -> Region {
        let [x, y, w, h] = roi;
        Region::new(uid, tool_id, Body::Box { w: w.max(2.0), h: h.max(2.0), ellipse }, p(x, y), angle)
    }

    pub fn is_polygon(&self) -> bool {
        matches!(self.body, Body::Poly(_))
    }
    pub fn is_box(&self) -> bool {
        matches!(self.body, Body::Box { .. })
    }
    pub(crate) fn is_extra(&self) -> bool {
        matches!(self.body, Body::Extra(_))
    }
    pub fn is_ellipse(&self) -> bool {
        matches!(self.body, Body::Box { ellipse: true, .. })
    }
    pub fn selected(&self) -> bool {
        self.selected
    }
    /// "rect", "ellipse" or "polygon"
    pub fn shape_name(&self) -> &'static str {
        match &self.body {
            Body::Poly(_) => "polygon",
            Body::Box { ellipse: true, .. } => "ellipse",
            Body::Extra(b) if b.ellipse => "ellipse",
            _ => "rect",
        }
    }

    /// The outline's own box, before the turn, in the area's coordinates.
    pub fn local_rect(&self) -> Rect {
        match &self.body {
            Body::Box { w, h, .. } => Rect::new(0.0, 0.0, *w, *h),
            Body::Poly(pts) => Rect::around(pts),
            Body::Extra(b) => b.rect,
        }
    }
    fn turned_by(&self) -> f64 {
        if let Body::Extra(b) = &self.body { b.angle } else { self.angle }
    }
    fn placed(&self) -> Placed {
        Placed::new(self.pos, self.local_rect().center(), self.turned_by())
    }
    pub fn to_scene(&self, q: P) -> P {
        if self.turned_by() == 0.0 { self.pos + q } else { self.placed().out(q) }
    }
    /// The same reckoned in Python's order (`_local_to_scene`): the last bit
    /// decides how a half is rounded.
    pub(crate) fn local_to_scene(&self, q: P) -> P {
        let c = self.local_rect().center();
        self.pos + c + rot(q - c, self.turned_by())
    }
    pub fn from_scene(&self, q: P) -> P {
        if self.turned_by() == 0.0 { q - self.pos } else { self.placed().back(q) }
    }
    pub(crate) fn rect_to_scene(&self, r: &Rect) -> Rect {
        if self.turned_by() == 0.0 {
            return r.moved(self.pos.x, self.pos.y);
        }
        Rect::around(&r.corners().map(|c| self.to_scene(c)))
    }
    /// The upright box round the area as it lies on the picture.
    pub fn bounds(&self) -> Rect {
        self.rect_to_scene(&self.local_rect())
    }

    /// `[x, y, w, h]` in whole pixels, before the turn.
    pub fn roi(&self) -> Roi {
        match &self.body {
            Body::Poly(_) => {
                let r = self.bounds();
                [r.x as i64, r.y as i64, r.w as i64, r.h as i64]
            }
            Body::Box { w, h, .. } => [self.pos.x, self.pos.y, *w, *h].map(|v| round(v) as i64),
            Body::Extra(b) => b.geometry().0,
        }
    }
    /// A polygon's points on the picture.
    pub fn points(&self) -> Vec<P> {
        match &self.body {
            Body::Poly(pts) => pts.iter().map(|q| *q + self.pos).collect(),
            _ => vec![],
        }
    }
    pub fn signed_angle(&self) -> f64 {
        signed(self.angle)
    }
    pub(crate) fn set_roi(&mut self, roi: [f64; 4], angle: Option<f64>) {
        self.pos = p(roi[0], roi[1]);
        if let Body::Box { w, h, .. } = &mut self.body {
            (*w, *h) = (roi[2].max(2.0), roi[3].max(2.0));
        }
        if let Some(a) = angle {
            self.angle = a;
        }
    }
    /// From its centre on the picture and its size; the turn stays.
    pub(crate) fn apply_box(&mut self, c: P, nw: f64, nh: f64) {
        if let Body::Box { w, h, .. } = &mut self.body {
            (*w, *h) = (nw.max(2.0), nh.max(2.0));
            self.pos = p(c.x - *w / 2.0, c.y - *h / 2.0);
        }
    }

    pub(crate) fn handles(&self) -> &'static [Grip] {
        use Grip::*;
        if self.is_polygon() {
            &[TL, TR, BR, BL]
        } else if self.is_ellipse() {
            &[TM, BM, ML, MR]
        } else {
            &[TL, TM, TR, ML, MR, BL, BM, BR]
        }
    }
    /// The turning grip above the box. `s`: picture pixels per screen pixel.
    pub(crate) fn grip(&self, s: f64) -> P {
        let r = self.local_rect();
        p(r.center().x, r.y - 24.0 * s)
    }
    /// What the pointer (in the area's coordinates) is over.
    pub(crate) fn hit(&self, q: P, s: f64) -> Option<Grip> {
        if !self.selected || self.locked {
            return None;
        }
        let (r, tol) = (self.local_rect(), HANDLE * s * 2.2);
        let near = |a: P, t: f64| (q.x - a.x).abs() <= t && (q.y - a.y).abs() <= t;
        if let Some(g) = self.handles().iter().find(|g| near(g.at(&r), tol)) {
            return Some(*g);
        }
        if self.layer != Layer::Tools {
            return None;
        }
        if near(self.grip(s), tol * 1.6) {
            return Some(Grip::Rot);
        }
        (!r.contains(q) && r.corners().iter().any(|c| (q.x - c.x).hypot(q.y - c.y) <= ROT_ZONE * s + tol)).then_some(Grip::Rot)
    }
    /// A polygon's corner handle, or point, under the pointer.
    pub(crate) fn box_handle(&self, q: P, s: f64) -> Option<Grip> {
        let (r, tol) = (self.local_rect(), HANDLE * s * 2.6);
        self.handles().iter().copied().filter(|_| self.selected)
            .find(|g| (q.x - g.at(&r).x).abs() <= tol && (q.y - g.at(&r).y).abs() <= tol)
    }
    pub(crate) fn vertex(&self, q: P, s: f64) -> Option<usize> {
        let tol = HANDLE * s * 2.6;
        let Body::Poly(pts) = &self.body else { return None };
        if !self.selected {
            return None;
        }
        pts.iter().position(|a| (q.x - a.x).abs() <= tol && (q.y - a.y).abs() <= tol)
    }

    /// What a click hits, as outlines on the picture. `k`: the zoom.
    pub(crate) fn hit_shape(&self, k: f64) -> Vec<Vec<P>> {
        let (r, s) = (self.local_rect(), 1.0 / k.max(0.02));
        let bx = |r: Rect| r.corners().to_vec();
        let local = match &self.body {
            Body::Poly(pts) => {
                let m = HANDLE * s * 2.6;
                if self.selected { vec![bx(r.grown(m, m, m, m))] } else { vec![pts.clone()] }
            }
            Body::Box { ellipse: round, .. } => {
                if self.selected && !self.locked {
                    let tools = self.layer == Layer::Tools;
                    let m = if tools { ROT_ZONE } else { HANDLE * 2.6 } * s;
                    let mut v = vec![bx(r.grown(m, m, m, m))];
                    if tools {
                        let (g, t) = (self.grip(s), HANDLE * 3.0 * s);
                        v.push(bx(Rect::new(g.x - t, g.y - t, 2.0 * t, 2.0 * t)));
                        v.push(bx(Rect::new(r.center().x - t / 2.0, g.y, t, r.y - g.y)));
                    }
                    v
                } else if *round {
                    vec![ellipse(&r)]
                } else {
                    vec![bx(r)]
                }
            }
            Body::Extra(_) => {
                let k = k.max(1e-6);
                let (e, rz) = (ExtraBox::EDGE / k, ExtraBox::ROT / k);
                let mut v = vec![bx(r.grown(e, e, e, e))];
                v.extend(r.corners().iter().map(|c| bx(Rect::new(c.x - rz, c.y - rz, 2.0 * rz, 2.0 * rz))));
                v
            }
        };
        local.into_iter().map(|o| o.into_iter().map(|q| self.to_scene(q)).collect()).collect()
    }

    /// Qt's bounding box of everything drawn, on the picture: the area with
    /// its handles, name and result.
    pub fn extent(&self, k: f64) -> Rect {
        let s = 1.0 / k.max(0.02);
        let r = self.local_rect();
        let (ch, cw) = match &self.caption {
            Some(c) => {
                let t = result_tag(&r, &c.lines, c.long, self.floor);
                (t.rect.h + self.lift, (t.rect.right() - r.right()).max(0.0))
            }
            None => (0.0, 0.0),
        };
        let r = match &self.body {
            Body::Box { .. } => {
                let m = (ROT_ZONE + 6.0) * s;
                r.grown(m, m + 34.0 * s + ch, m + cw, m + 12.0 * s)
            }
            Body::Poly(_) => {
                let m = 16.0 * s;
                r.grown(m, m + 14.0 * s + ch, m + cw, m)
            }
            Body::Extra(_) => {
                let m = ExtraBox::ROT / k.max(1e-6) + 2.0;
                r.grown(m, m, m, m)
            }
        };
        self.rect_to_scene(&r)
    }
}

pub const TAG_MIN_SCREEN_PX: f64 = 9.0;
pub const TAG_MAX_SCREEN_PX: f64 = 24.0;

/// One line of a result tag in picture pixels: a third of its box, between
/// 1/220 and 1/60 of the picture, and within `floor` (the smallest and the
/// largest at this zoom).
pub fn result_tag_height(box_h: f64, long: f64, floor: (f64, f64)) -> f64 {
    let h = floor.0.max(long / 220.0).max((long / 60.0).min(box_h * 0.32));
    if floor.1 > 0.0 { floor.0.max(h.min(floor.1)) } else { h }
}
/// Where a result's words go.
#[derive(Debug, Clone, PartialEq)]
pub struct Tag {
    pub rect: Rect,
    /// letter size, picture pixels
    pub px: f64,
    pub line: f64,
    pub pad: f64,
}
/// On the box's top left corner, sitting on its top edge, as wide as its words.
pub fn result_tag(r: &Rect, lines: &[String], long: f64, floor: (f64, f64)) -> Tag {
    let th = result_tag_height(r.h, long, floor);
    let px = (round(th * 0.70)).max(1.0);
    let pad = th * 0.25;
    let w = lines.iter().map(|t| text::width(t, text::Weight::SemiBold, px)).fold(0.0, f64::max) + 2.0 * pad;
    let h = th * lines.len() as f64;
    Tag { rect: Rect::new(r.x, r.y - h, w, h), px, line: th, pad }
}

/// White or near-black, whichever has the higher contrast on this colour.
pub fn ink_on(c: Rgb) -> Rgb {
    let lin = |v: u8| {
        let v = v as f64 / 255.0;
        if v <= 0.03928 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
    };
    let lum = 0.2126 * lin(c[0]) + 0.7152 * lin(c[1]) + 0.0722 * lin(c[2]);
    if (lum + 0.05) / 0.05 > 1.05 / (lum + 0.05) { rgb("#111316") } else { rgb("#FFFFFF") }
}

