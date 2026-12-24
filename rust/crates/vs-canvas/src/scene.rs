//! What Qt did underneath canvas.py: QGraphicsView's scrolling and zooming,
//! and QGraphicsScene's delivery of the pointer to the areas, so that the same
//! movements give the same result to the pixel.
use crate::canvas::Canvas;
use crate::geom::{overlap, p, q_round, round, Rect, P};
use crate::region::{Body, ExtraBox, Grip, Region, Zone};
use crate::types::*;

pub(crate) const DRAG_DISTANCE: i64 = 10;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DragMode {
    None,
    Band,
    Hand,
}
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Bar {
    min: i64,
    max: i64,
    pub val: i64,
    step: i64,
    page: i64,
}
#[derive(Debug, Clone)]
struct Last {
    at: (i64, i64),
    /// where the viewport began then
    origin: (i64, i64),
    buttons: Vec<Button>,
    mods: Mods,
}
/// One pointer event on its way to an area.
#[derive(Clone, Copy)]
struct Ev<'a> {
    at: P,
    button: Button,
    buttons: &'a [Button],
    mods: Mods,
}

pub(crate) struct Qt {
    pub size: (i64, i64),
    pub margins: Option<(i64, i64, i64, i64)>,
    pub vw: i64,
    pub vh: i64,
    /// the zoom
    pub k: f64,
    pub scene: Rect,
    indent: P,
    pub h: Bar,
    pub v: Bar,
    centre: P,
    transforming: bool,
    last: Option<Last>,
    press_at: (i64, i64),
    press_scene: P,
    pub drag_mode: DragMode,
    banding: bool,
    band_adds: bool,
    /// the marquee, in the viewport
    pub band: Option<(i64, i64, i64, i64)>,
    hand: bool,
    hand_moves: u32,
    accepted: bool,
    pub cursor: Cursor,
    stored: Option<Cursor>,
    grabber: Option<u64>,
    last_grabber: Option<u64>,
    down: Vec<(Button, P)>,
    hover: Option<u64>,
    /// selected, some perhaps not any more (Qt tidies this up lazily)
    set: Vec<u64>,
    changing: u32,
    pub sel_blocked: bool,
    initial: Vec<(u64, P)>,
    pub held: Mods,
}

impl Qt {
    /// The zoom as QTransform uses it: next to 1 it is none.
    pub fn m(&self) -> f64 {
        if (self.k - 1.0).abs() <= 1e-12 { 1.0 } else { self.k }
    }
    pub fn new() -> Qt {
        Qt {
            size: (0, 0), margins: None, vw: 0, vh: 0, k: 1.0, scene: Rect::default(), indent: P::default(),
            h: Bar::default(), v: Bar::default(), centre: P::default(), transforming: false, last: None, press_at: (0, 0),
            press_scene: P::default(), drag_mode: DragMode::Band, banding: false, band_adds: false, band: None, hand: false,
            hand_moves: 0, accepted: false, cursor: Cursor::Arrow, stored: None, grabber: None, last_grabber: None,
            down: vec![], hover: None, set: vec![], changing: 0, sel_blocked: false, initial: vec![], held: Mods::default(),
        }
    }
    pub fn scroll(&self) -> (i64, i64) {
        (-self.indent.x as i64 + self.h.val, (self.v.val as f64 - self.indent.y) as i64)
    }
}

/// Qt's rounding of the scroll range: a half goes up, below 0 too.
fn bound(d: f64) -> i64 {
    if d >= 0.0 {
        return (d + 0.5) as i64;
    }
    let n = (d - 1.0) as i64;
    (d - n as f64 + 0.5) as i64 + n
}

impl Canvas {
    // -- the view --------------------------------------------------------
    pub(crate) fn view_centre(&self) -> (i64, i64) {
        ((self.qt.vw - 1).div_euclid(2), (self.qt.vh - 1).div_euclid(2))
    }
    /// The exact middle, in the scene.
    fn middle(&self) -> P {
        self.scene_at(p(self.qt.vw as f64 / 2.0, self.qt.vh as f64 / 2.0))
    }
    pub(crate) fn map_to_scene(&self, at: (i64, i64)) -> P {
        self.scene_at(p(at.0 as f64, at.1 as f64))
    }
    fn scene_at(&self, at: P) -> P {
        let (sx, sy) = self.qt.scroll();
        let q = p(at.x + sx as f64, at.y + sy as f64);
        if self.qt.m() == 1.0 { q } else { p(q.x * (1.0 / self.qt.k), q.y * (1.0 / self.qt.k)) }
    }
    fn set_bar(&mut self, across: bool, v: i64) {
        let b = if across { &mut self.qt.h } else { &mut self.qt.v };
        let v = v.min(b.max).max(b.min);
        if b.val != v {
            b.val = v;
            if !self.qt.transforming {
                self.qt.centre = self.middle();
                self.replay();
            }
        }
    }
    pub(crate) fn scroll_h(&mut self, v: i64) {
        self.set_bar(true, v);
    }
    pub(crate) fn scroll_v(&mut self, v: i64) {
        self.set_bar(false, v);
    }
    fn recalculate(&mut self) {
        let (k, s) = (self.qt.m(), self.qt.scene);
        let r = Rect::new(k * s.x, k * s.y, k * s.w, k * s.h);
        let centre = self.qt.centre;
        for (across, lo, hi, size) in [(true, r.left(), r.right(), self.qt.vw), (false, r.top(), r.bottom(), self.qt.vh)] {
            let (a, b) = (bound(lo), bound(hi - size as f64));
            let old = if across { self.qt.indent.x } else { self.qt.indent.y };
            let new = if a >= b { (size / 2) as f64 - (lo + hi) / 2.0 } else { 0.0 };
            *if across { &mut self.qt.indent.x } else { &mut self.qt.indent.y } = new;
            let bar = if across { &mut self.qt.h } else { &mut self.qt.v };
            (bar.min, bar.max) = if a >= b { (0, 0) } else { (a, b) };
            if a < b {
                (bar.page, bar.step) = (size, size / 20);
            }
            let val = bar.val;
            self.set_bar(across, val);
            if a < b && old != 0.0 {
                self.set_bar(across, -old as i64);
            }
        }
        self.qt.centre = centre;
    }
    pub(crate) fn center_on(&mut self, q: P) {
        let k = self.qt.m();
        if self.qt.indent.x == 0.0 {
            self.scroll_h(q_round(q.x * k - self.qt.vw as f64 / 2.0));
        }
        if self.qt.indent.y == 0.0 {
            self.scroll_v(q_round(q.y * k - self.qt.vh as f64 / 2.0));
        }
        self.qt.centre = q;
    }
    /// `centred`: about the middle of the view; else the scroll bars stay.
    pub(crate) fn set_transform(&mut self, k: f64, centred: bool) {
        if k == self.qt.k {
            return;
        }
        self.qt.k = k;
        self.qt.transforming = true;
        self.recalculate();
        if centred {
            self.center_on(self.qt.centre);
        }
        self.replay();
        self.qt.transforming = false;
    }
    pub(crate) fn fit_in_view(&mut self, r: Rect) {
        self.set_transform(self.qt.k * (1.0 / self.qt.m()), true);
        let k = self.qt.m();
        let (w, h) = ((self.qt.vw - 4) as f64, (self.qt.vh - 4) as f64);
        if w <= 0.0 || h <= 0.0 || r.w <= 0.0 || r.h <= 0.0 {
            return;
        }
        self.set_transform(k * (w / (k * r.w)).min(h / (k * r.h)), true);
        self.center_on(r.center());
    }
    pub(crate) fn set_scene_rect(&mut self, r: Rect) {
        if r != self.qt.scene {
            self.qt.scene = r;
            self.recalculate();
        }
    }
    pub(crate) fn view_resized(&mut self) {
        let c = self.qt.centre;
        self.recalculate();
        self.center_on(c);
    }
    pub(crate) fn scroll_to(&mut self, r: Rect, margin: i64) {
        let k = self.qt.k;
        let (sx, sy) = self.qt.scroll();
        let r = (k * r.x, k * r.y, k * r.x + k * r.w, k * r.y + k * r.h);
        for (across, lo, hi, at, size) in [(true, r.0, r.2, sx, self.qt.vw), (false, r.1, r.3, sy, self.qt.vh)] {
            let m = margin as f64;
            if lo <= at as f64 + m {
                self.set_bar(across, (lo - m - 0.5) as i64);
            }
            if hi >= (at + size) as f64 - m {
                self.set_bar(across, (hi - size as f64 + m + 0.5) as i64);
            }
        }
    }
    /// Arrow and page keys with nothing to nudge.
    pub(crate) fn scroll_key(&mut self, key: Key, alone: bool) -> bool {
        let (h, v) = (self.qt.h, self.qt.v);
        match key {
            Key::Left => self.scroll_h(h.val - h.step),
            Key::Right => self.scroll_h(h.val + h.step),
            Key::Up => self.scroll_v(v.val - v.step),
            Key::Down => self.scroll_v(v.val + v.step),
            Key::PageUp if alone => self.scroll_v(v.val - v.page),
            Key::PageDown if alone => self.scroll_v(v.val + v.page),
            _ => return false,
        }
        true
    }
    pub(crate) fn set_drag_mode(&mut self, m: DragMode) {
        if self.qt.drag_mode == m {
            return;
        }
        if self.qt.drag_mode == DragMode::Hand {
            self.qt.cursor = Cursor::Arrow;
            if m == DragMode::None {
                self.qt.hand = false;
            }
        }
        self.qt.drag_mode = m;
        if m == DragMode::Hand {
            self.qt.stored = None;
            self.qt.cursor = Cursor::OpenHand;
        }
    }

    // -- the pointer, as the view gets it --------------------------------
    /// The view moved under the pointer: the last movement again.
    fn replay(&mut self) {
        if let Some(l) = self.qt.last.clone() {
            // Qt looks the areas up where the pointer was on the screen, and
            // the viewport may have moved since
            let (x, y, ..) = self.viewport();
            let look = (l.at.0 + l.origin.0 - x, l.at.1 + l.origin.1 - y);
            self.handle_move(l.at, look, &l.buttons, l.mods);
            if let Some(n) = &mut self.qt.last {
                n.origin = l.origin;
            }
        }
    }
    fn store(&mut self, at: (i64, i64), buttons: &[Button], mods: Mods) {
        let (l, t, ..) = self.viewport();
        self.qt.last = Some(Last { at, origin: (l, t), buttons: buttons.to_vec(), mods });
        self.qt.accepted = false;
    }
    fn begin_press(&mut self, at: P, buttons: &[Button], mods: Mods) -> P {
        let at = (q_round(at.x), q_round(at.y));
        self.store(at, buttons, mods);
        self.qt.press_at = at;
        self.qt.press_scene = self.map_to_scene(at);
        self.qt.press_scene
    }
    pub(crate) fn view_press(&mut self, at: P, button: Button, buttons: &[Button], mods: Mods) {
        let s = self.begin_press(at, buttons, mods);
        if self.qt.grabber.is_none() {
            self.dispatch_hover(self.qt.press_at, s);
        }
        self.qt.accepted = self.scene_press(Ev { at: s, button, buttons, mods }, false);
        if self.qt.accepted {
            return;
        }
        if self.qt.drag_mode == DragMode::Band && !self.qt.banding {
            self.qt.banding = true;
            self.qt.band = None;
            self.qt.band_adds = mods.ctrl;
            if !mods.ctrl {
                self.clear_selection();
            }
        } else if self.qt.drag_mode == DragMode::Hand && button == Button::Left {
            (self.qt.hand, self.qt.hand_moves) = (true, 0);
            self.qt.cursor = Cursor::ClosedHand;
        }
    }
    pub(crate) fn view_double(&mut self, at: P, button: Button, buttons: &[Button], mods: Mods) {
        let s = self.begin_press(at, buttons, mods);
        self.qt.accepted = self.scene_press(Ev { at: s, button, buttons, mods }, true);
    }
    pub(crate) fn view_move(&mut self, at: P, buttons: &[Button], mods: Mods) {
        let at = (q_round(at.x), q_round(at.y));
        if self.qt.drag_mode == DragMode::Hand && self.qt.hand {
            let from = self.qt.last.as_ref().map_or(at, |l| l.at);
            self.scroll_h(self.qt.h.val - (at.0 - from.0));
            self.scroll_v(self.qt.v.val - (at.1 - from.1));
            self.qt.hand_moves += 1;
        }
        self.handle_move(at, at, buttons, mods);
    }
    fn handle_move(&mut self, at: (i64, i64), under: (i64, i64), buttons: &[Button], mods: Mods) {
        self.stretch_band(at, buttons);
        self.store(at, buttons, mods);
        if self.qt.hand {
            return;
        }
        let s = self.map_to_scene(at);
        if let Some(u) = self.qt.grabber {
            self.send_move(u, Ev { at: s, button: Button::Left, buttons, mods });
            self.qt.accepted = true;
            if !buttons.is_empty() {
                return;
            }
        } else if buttons.is_empty() {
            self.dispatch_hover(under, s);
        }
        // Qt looks the areas up only for the hover: with a button held on
        // nothing, the view's own pointer comes back
        let look = self.qt.grabber.is_none() && buttons.is_empty();
        match if look { self.cursor_at(under) } else { None } {
            Some(c) => self.show_item_cursor(c),
            None => if let Some(c) = self.qt.stored.take() {
                self.qt.cursor = c;
            },
        }
    }
    fn cursor_at(&self, at: (i64, i64)) -> Option<Cursor> {
        self.items_at(at).into_iter().find_map(|u| self.item(u)?.cursor)
    }
    fn show_item_cursor(&mut self, c: Cursor) {
        if self.qt.stored.is_none() {
            self.qt.stored = Some(self.qt.cursor);
        }
        self.qt.cursor = c;
    }
    pub(crate) fn view_release(&mut self, at: P, button: Button, buttons: &[Button], mods: Mods) {
        if self.qt.drag_mode == DragMode::Band && buttons.is_empty() {
            (self.qt.banding, self.qt.band) = (false, None);
        } else if self.qt.drag_mode == DragMode::Hand && button == Button::Left {
            self.qt.cursor = Cursor::OpenHand;
            self.qt.hand = false;
            if !self.qt.accepted && self.qt.hand_moves <= 6 {
                self.clear_selection();
            }
        }
        let at = (q_round(at.x), q_round(at.y));
        self.store(at, buttons, mods);
        let Some(u) = self.qt.grabber else { return };
        let s = self.map_to_scene(at);
        self.send_release(u, Ev { at: s, button, buttons, mods });
        self.qt.accepted = true;
        if buttons.is_empty() {
            self.qt.last_grabber = self.qt.grabber.take();
            self.qt.down.clear();
            self.dispatch_hover(at, s);
            match self.cursor_at(at) {
                Some(c) => self.show_item_cursor(c),
                None => if let Some(c) = self.qt.stored.take() {
                    self.qt.cursor = if self.qt.drag_mode == DragMode::Hand { Cursor::OpenHand } else { c };
                },
            }
        }
    }
    pub(crate) fn view_left(&mut self) {
        self.qt.last = None;
        self.hover_out();
    }
    fn stretch_band(&mut self, at: (i64, i64), buttons: &[Button]) {
        if self.qt.drag_mode != DragMode::Band || !self.qt.banding {
            return;
        }
        let from = self.qt.press_at;
        if (from.0 - at.0).abs() + (from.1 - at.1).abs() < DRAG_DISTANCE {
            return;
        }
        if buttons.is_empty() {
            (self.qt.banding, self.qt.band) = (false, None);
            return;
        }
        let (sx, sy) = self.qt.scroll();
        let m = (q_round(self.qt.press_scene.x * self.qt.k - sx as f64), q_round(self.qt.press_scene.y * self.qt.k - sy as f64));
        let b = (m.0.min(at.0), m.1.min(at.1), (m.0 - at.0).abs() + 1, (m.1 - at.1).abs() + 1);
        self.qt.band = Some(b);
        let area = Rect::between(self.map_to_scene((b.0, b.1)), self.map_to_scene((b.0 + b.2, b.1 + b.3)));
        let hit = self.items_in(&area);
        self.selected_items();
        let was = self.qt.set.clone();
        self.qt.changing += 1;
        let mut changed = false;
        for u in &hit {
            if self.item(*u).is_some_and(|r| r.selectable) {
                changed |= !self.item(*u).is_some_and(|r| r.selected);
                self.set_selected(*u, true);
            }
        }
        if !self.qt.band_adds {
            for u in was.into_iter().filter(|u| !hit.contains(u)) {
                self.set_selected(u, false);
                changed = true;
            }
        }
        self.qt.changing -= 1;
        if changed {
            self.selection_changed();
        }
    }

    // -- the scene -------------------------------------------------------
    fn all(&self) -> impl Iterator<Item = &Region> {
        self.regions.iter().chain(&self.labels).chain(&self.extras)
    }
    pub(crate) fn item(&self, u: u64) -> Option<&Region> {
        self.all().find(|r| r.uid == u)
    }
    pub(crate) fn item_mut(&mut self, u: u64) -> Option<&mut Region> {
        self.regions.iter_mut().chain(&mut self.labels).chain(&mut self.extras).find(|r| r.uid == u)
    }
    /// What lies under a pixel of the viewport, the topmost first.
    pub(crate) fn items_at(&self, at: (i64, i64)) -> Vec<u64> {
        let (a, k) = (self.map_to_scene(at), self.qt.k);
        self.items_in(&Rect::new(a.x, a.y, 1.0 / k, 1.0 / k))
    }
    fn items_in(&self, area: &Rect) -> Vec<u64> {
        let c = area.corners();
        let mut hit: Vec<&Region> = self.all()
            .filter(|r| r.visible && r.hit_shape(self.qt.k).iter().any(|o| overlap(&c, o))).collect();
        hit.sort_by(|a, b| b.z.total_cmp(&a.z).then(b.uid.cmp(&a.uid)));
        hit.into_iter().map(|r| r.uid).collect()
    }
    pub(crate) fn remove_item(&mut self, u: u64) {
        for l in [&mut self.regions, &mut self.labels, &mut self.extras] {
            l.retain(|r| r.uid != u);
        }
        for g in [&mut self.qt.grabber, &mut self.qt.last_grabber, &mut self.qt.hover] {
            g.take_if(|g| *g == u);
        }
        let n = self.qt.set.len();
        self.qt.set.retain(|s| *s != u);
        if self.qt.set.len() != n && self.qt.changing == 0 {
            self.selection_changed();
        }
    }
    pub(crate) fn set_flags(&mut self, u: u64, free: bool) {
        let Some(r) = self.item_mut(u) else { return };
        (r.selectable, r.movable) = (free, free);
        if !free && r.selected {
            self.set_selected(u, false);
        }
    }
    pub(crate) fn set_visible(&mut self, u: u64, on: bool) {
        let Some(r) = self.item_mut(u) else { return };
        r.visible = on;
        if !on {
            self.qt.grabber.take_if(|g| *g == u);
            self.set_selected(u, false);
        }
    }

    // -- selection -------------------------------------------------------
    pub(crate) fn selected_items(&mut self) -> Vec<u64> {
        let set: Vec<u64> = self.qt.set.iter().copied().filter(|u| self.item(*u).is_some_and(|r| r.selected)).collect();
        self.qt.set = set.clone();
        set
    }
    pub(crate) fn set_selected(&mut self, u: u64, on: bool) {
        let Some(r) = self.item_mut(u) else { return };
        let on = on && r.selectable && r.visible;
        if r.selected == on {
            return;
        }
        r.selected = on;
        if on && !self.qt.set.contains(&u) {
            self.qt.set.push(u);
        }
        if self.qt.changing == 0 {
            self.selection_changed();
        }
    }
    pub(crate) fn clear_selection(&mut self) {
        self.qt.changing += 1;
        let set = std::mem::take(&mut self.qt.set);
        for u in &set {
            self.set_selected(*u, false);
        }
        self.qt.changing -= 1;
        if self.qt.changing == 0 && !set.is_empty() {
            self.selection_changed();
        }
    }

    // -- hover -----------------------------------------------------------
    fn hover_out(&mut self) {
        if let Some(r) = self.qt.hover.take().and_then(|u| self.item_mut(u)) {
            r.hover = false;
        }
    }
    fn dispatch_hover(&mut self, at: (i64, i64), s: P) {
        let top = self.items_at(at).first().copied();
        if self.qt.hover != top {
            self.hover_out();
        }
        let Some(u) = top else { return };
        self.qt.hover = top;
        let sc = 1.0 / self.qt.k.max(0.02);
        let k = self.qt.k.max(1e-6);
        let Some(r) = self.item_mut(u) else { return };
        let q = r.from_scene(s);
        r.cursor = match &r.body {
            Body::Poly(_) => Some(match (r.box_handle(q, sc), r.vertex(q, sc)) {
                (Some(Grip::TL | Grip::BR), _) => Cursor::SizeFDiag,
                (Some(_), _) => Cursor::SizeBDiag,
                (_, Some(_)) => Cursor::Cross,
                _ => Cursor::SizeAll,
            }),
            Body::Box { .. } => {
                r.hover = true;
                Some(match r.hit(q, sc) {
                    Some(g) => g.cursor(r.angle),
                    None if r.locked || !r.movable => Cursor::Arrow,
                    None => Cursor::SizeAll,
                })
            }
            Body::Extra(b) => b.zone(q, k).map(|z| match z {
                Zone::Move => Cursor::SizeAll,
                Zone::Rot => Cursor::Rotate,
                Zone::Side(t, b_, l, rt) => match (t, b_, l, rt) {
                    (true, _, true, _) => Grip::TL,
                    (true, _, _, true) => Grip::TR,
                    (_, true, true, _) => Grip::BL,
                    (_, true, _, true) => Grip::BR,
                    (true, ..) => Grip::TM,
                    (_, true, ..) => Grip::BM,
                    (_, _, true, _) => Grip::ML,
                    _ => Grip::MR,
                }.cursor(b.angle),
            }),
        };
    }

    // -- press, move, release on the areas -------------------------------
    /// True when an area took it.
    fn scene_press(&mut self, e: Ev, double: bool) -> bool {
        if let Some(u) = self.qt.grabber {
            self.send_press(u, e, double);
            return true;
        }
        for u in self.items_at(self.qt.press_at) {
            let Some(r) = self.item(u) else { continue };
            if r.is_extra() && e.button != Button::Left {
                continue;
            }
            self.qt.grabber = Some(u);
            // a double click whose first click was on something else is a press
            let double = double && self.qt.last_grabber.is_none_or(|l| l == u);
            if self.send_press(u, e, double) {
                self.qt.down = e.buttons.iter().map(|b| (*b, e.at)).collect();
                self.qt.last_grabber = Some(u);
                return true;
            }
            self.qt.grabber = None;
        }
        (self.qt.grabber, self.qt.last_grabber) = (None, None);
        if self.qt.drag_mode != DragMode::Hand && !e.mods.ctrl {
            self.clear_selection();
        }
        false
    }
    fn down_at(&self, e: &Ev) -> P {
        self.qt.down.iter().find(|d| d.0 == Button::Left).map_or(e.at, |d| d.1)
    }
    /// QGraphicsItem's own press: select, and be moved.
    fn base_press(&mut self, u: u64, e: Ev) -> bool {
        let Some(r) = self.item(u) else { return false };
        if e.button == Button::Left && r.selectable {
            if !e.mods.ctrl && !r.selected {
                self.qt.changing += 1;
                self.clear_selection();
                self.qt.changing -= 1;
                self.set_selected(u, true);
            }
            return true;
        }
        r.movable
    }
    pub(crate) fn set_pos(&mut self, u: u64, to: P) {
        self.set_pos_seen(u, to, P::default());
    }
    /// `seen`: how far from its place Qt has the area at this moment.
    pub(crate) fn set_pos_seen(&mut self, u: u64, to: P, seen: P) {
        let Some(r) = self.item(u).filter(|r| r.pos != to) else { return };
        let to = if r.is_box() && r.drag.grab.is_none() { self.constrain_move(u, to, seen) } else { to };
        self.item_mut(u).expect("listed").pos = to;
    }
    fn base_move(&mut self, u: u64, e: Ev) {
        if !e.buttons.contains(&Button::Left) || !self.item(u).is_some_and(|r| r.movable) {
            return;
        }
        let mut move_ = self.selected_items();
        if !move_.contains(&u) {
            move_.push(u);
        }
        if self.qt.initial.is_empty() {
            self.qt.initial = move_.iter().filter_map(|m| self.item(*m).map(|r| (*m, r.pos))).collect();
        }
        let down = self.down_at(&e);
        for m in move_ {
            let Some(r) = self.item(m).filter(|r| r.movable) else { continue };
            let from = self.qt.initial.iter().find(|i| i.0 == m).map_or(P::default(), |i| i.1);
            // there and back as Qt does it: half pixels round the same way
            let through = |q: P| r.to_scene(r.from_scene(q));
            let to = from + through(e.at) - through(down);
            self.set_pos(m, to);
            self.set_selected(m, true);
        }
    }
    fn base_release(&mut self, u: u64, e: Ev) {
        if e.button == Button::Left && self.item(u).is_some_and(|r| r.selectable) && e.at == self.down_at(&e) {
            if e.mods.ctrl {
                let on = self.item(u).is_some_and(|r| r.selected);
                self.set_selected(u, !on);
            } else {
                self.qt.changing += 1;
                let mut changed = false;
                for o in self.selected_items().into_iter().filter(|o| *o != u) {
                    self.set_selected(o, false);
                    changed = true;
                }
                self.qt.changing -= 1;
                if !self.item(u).is_some_and(|r| r.selected) {
                    self.set_selected(u, true);
                } else if changed {
                    self.selection_changed();
                }
            }
        }
        if e.buttons.is_empty() {
            self.qt.initial.clear();
        }
    }

    fn send_press(&mut self, u: u64, e: Ev, double: bool) -> bool {
        let sc = 1.0 / self.qt.k.max(0.02);
        let k = self.qt.k.max(1e-6);
        let hand = self.mode == Mode::Hand;
        let Some(r) = self.item_mut(u) else { return false };
        let q = r.from_scene(e.at);
        if let Body::Extra(b) = &r.body {
            let Some(z) = b.zone(q, k) else { return false };
            r.drag.zone = Some(z);
            (r.drag.start, r.drag.moved, r.drag.origin, r.drag.origin_angle) = (e.at, false, b.rect, b.angle);
            r.drag.rot_centre = r.to_scene(r.local_rect().center());
            return true;
        }
        if r.is_polygon() {
            if double {
                return self.change_points(u, q, sc);
            }
            if hand {
                return false;
            }
            if e.mods.shift && r.vertex(q, sc).is_none() {
                r.drag.shift_select = true;
                let on = r.selected;
                self.set_selected(u, !on);
                return true;
            }
            r.drag.scale = r.box_handle(q, sc);
            if r.drag.scale.is_some() {
                r.drag.origin = r.local_rect();
                if let Body::Poly(pts) = &r.body {
                    r.drag.start_pts = pts.clone();
                }
                self.emit(Event::EditBegan("resize region".into()));
                return true;
            }
            r.drag.vertex = r.vertex(q, sc);
            let point = r.drag.vertex.is_some();
            self.emit(Event::EditBegan(if point { "move vertex" } else { "move region" }.into()));
            return point || self.base_press(u, e);
        }
        if hand {
            return false;
        }
        let (tools, free) = (r.layer == Layer::Tools, !r.locked);
        let grip = r.hit(q, sc);
        r.drag.mods = e.mods;
        if e.mods.shift && grip.is_none() {
            r.drag.grab = None;
            if !r.selected {
                r.drag.shift_select = true;
                self.set_selected(u, true);
                return true;
            }
            (r.drag.shift_toggle, r.drag.shift_moved) = (true, false);
            if !free || !r.movable {
                return true;
            }
            if tools {
                self.emit(Event::EditBegan("move region".into()));
            }
            self.base_press(u, e);
            self.begin_move(e.mods);
            return true;
        }
        r.drag.grab = grip;
        r.drag.origin = r.local_rect();
        r.drag.origin_angle = r.angle;
        let c = r.local_to_scene(r.drag.origin.center());
        match grip {
            Some(Grip::Rot) => {
                r.drag.rotating = true;
                r.drag.rot_centre = c;
                r.drag.rot_start = (e.at.y - c.y).atan2(e.at.x - c.x).to_degrees();
            }
            Some(g) => {
                r.drag.anchor = r.local_to_scene(g.opposite().at(&r.drag.origin));
                r.drag.centre0 = c;
            }
            None => r.drag.dup_armed |= e.mods.alt,
        }
        if tools && free {
            self.emit(Event::EditBegan(match grip {
                Some(Grip::Rot) => "rotate region",
                Some(_) => "resize region",
                None => "move region",
            }.into()));
        }
        if grip.is_some() {
            return true;
        }
        let took = self.base_press(u, e);
        self.begin_move(Mods::default());
        took
    }

    fn send_move(&mut self, u: u64, e: Ev) {
        let k = self.qt.k.max(1e-6);
        let held = e.mods | self.qt.held;
        let Some(r) = self.item_mut(u) else { return };
        let d = r.drag.clone();
        let q = r.from_scene(e.at);
        match &mut r.body {
            Body::Extra(b) => {
                let Some(z) = d.zone else { return };
                let by = e.at - d.start;
                if !d.moved && (by.x.abs() + by.y.abs()) * k < 3.0 {
                    return;
                }
                r.drag.moved = true;
                return b.dragged(z, &d, e.at, held);
            }
            Body::Poly(pts) => {
                if let Some(g) = d.scale {
                    let (a, from) = (g.opposite().at(&d.origin), g.at(&d.origin));
                    let f = |c: f64, a: f64, g: f64| if (g - a).abs() > 1e-6 { ((c - a) / (g - a)).abs().max(0.05) } else { 1.0 };
                    let (sx, sy) = (f(q.x, a.x, from.x), f(q.y, a.y, from.y));
                    *pts = d.start_pts.iter().map(|v| p(a.x + (v.x - a.x) * sx, a.y + (v.y - a.y) * sy)).collect();
                } else if let Some(i) = d.vertex {
                    // undo may have taken the point away meanwhile; Python's error there does nothing either
                    if let Some(v) = pts.get_mut(i) {
                        *v = q;
                    }
                } else {
                    self.base_move(u, e);
                }
                return;
            }
            Body::Box { .. } => {}
        }
        let (tools, id) = (r.layer == Layer::Tools, r.tool_id.clone());
        if d.dup_armed {
            r.drag.dup_armed = false;
            if tools {
                let ids = self.selected_ids();
                return self.emit(Event::DuplicateRequested(if ids.is_empty() { vec![id] } else { ids }));
            }
        }
        if d.rotating {
            let c = d.rot_centre;
            let mut deg = d.origin_angle + ((e.at.y - c.y).atan2(e.at.x - c.x).to_degrees() - d.rot_start);
            if (held | d.mods).shift {
                deg = round(deg / 15.0) * 15.0;
            }
            r.angle = deg.rem_euclid(360.0) + 0.0;
            let (a, shown) = (r.angle, r.signed_angle());
            self.emit(Event::AngleChanged(id, a));
            self.hud = Some((format!("{shown:.1}°"), e.at));
            return;
        }
        if d.grab.is_none() {
            r.drag.shift_moved |= d.shift_toggle;
            self.base_move(u, e);
        } else {
            self.resize_to(u, e.at, held | d.mods);
        }
        let Some(r) = self.item(u) else { return };
        let (roi, size) = (r.roi(), r.local_rect());
        if tools {
            self.emit(Event::LiveGeometry(id, roi));
        }
        self.hud = Some((if d.grab.is_none() { format!("X {}  Y {}", roi[0], roi[1]) }
            else { format!("W {}  H {}", round(size.w), round(size.h)) }, e.at));
    }

    fn send_release(&mut self, u: u64, e: Ev) {
        let Some(r) = self.item_mut(u) else { return };
        let d = r.drag.clone();
        let id = r.tool_id.clone();
        if let Body::Extra(b) = &r.body {
            if r.drag.zone.take().is_some() {
                let (roi, a) = b.geometry();
                self.emit(if d.moved { Event::ExtraChanged(u, roi, a) } else { Event::ExtraClicked(u) });
            }
            return;
        }
        if r.is_polygon() {
            r.drag.shift_select = false;
            if d.shift_select {
                return;
            }
            (r.drag.vertex, r.drag.scale) = (None, None);
            self.base_release(u, e);
            if let Some(r) = self.item(u) {
                let pts = r.points();
                self.emit(Event::PolygonCommitted(id, pts));
            }
            return;
        }
        r.drag.dup_armed = false;
        self.hud = None;
        let r = self.item_mut(u).expect("held");
        if d.shift_select {
            r.drag.shift_select = false;
            return;
        }
        if d.shift_toggle {
            r.drag.shift_toggle = false;
            self.end_move();
            self.clear_guides();
            if d.shift_moved { self.commit_selection() } else { self.set_selected(u, false) }
            return;
        }
        r.drag.grab = None;
        if d.rotating {
            r.drag.rotating = false;
            let a = r.angle;
            self.emit(Event::AngleChanged(id, a));
            return self.commit_selection();
        }
        self.base_release(u, e);
        self.end_move();
        self.clear_guides();
        self.commit_selection();
    }

    /// Double click on a polygon: on a point removes it, else adds one.
    fn change_points(&mut self, u: u64, q: P, sc: f64) -> bool {
        let Some(r) = self.item_mut(u) else { return false };
        let i = r.vertex(q, sc);
        if let Body::Poly(pts) = &mut r.body {
            match i {
                Some(i) if pts.len() > 3 => drop(pts.remove(i)),
                _ => {
                    let far = |k: usize| {
                        let (a, b) = (pts[k], pts[(k + 1) % pts.len()]);
                        ((a.x + b.x) / 2.0 - q.x).powi(2) + ((a.y + b.y) / 2.0 - q.y).powi(2)
                    };
                    let at = (0..pts.len()).min_by(|a, b| far(*a).total_cmp(&far(*b))).unwrap_or(0);
                    pts.insert(at + 1, q);
                }
            }
        }
        let e = Event::PolygonCommitted(r.tool_id.clone(), r.points());
        self.emit(e);
        true
    }
}

impl ExtraBox {
    fn dragged(&mut self, z: Zone, d: &crate::region::Drag, at: P, mods: Mods) {
        let (r0, c, by) = (d.origin, d.rot_centre, at - d.start);
        match z {
            Zone::Rot => {
                let angle = |q: P| (q.y - c.y).atan2(q.x - c.x).to_degrees();
                let mut deg = d.origin_angle + (angle(at) - angle(d.start));
                if mods.shift {
                    deg = round(deg / 15.0) * 15.0;
                }
                self.angle = deg.rem_euclid(360.0) + 0.0;
            }
            Zone::Move => self.rect = r0.moved(by.x, by.y),
            Zone::Side(top, bottom, left, right) => {
                let v = crate::geom::rot(by, -d.origin_angle);
                let (mut x0, mut y0, mut x1, mut y1) = (r0.left(), r0.top(), r0.right(), r0.bottom());
                if left {
                    x0 = (x0 + v.x).min(r0.right() - 4.0);
                }
                if right {
                    x1 = (x1 + v.x).max(r0.left() + 4.0);
                }
                if top {
                    y0 = (y0 + v.y).min(r0.bottom() - 4.0);
                }
                if bottom {
                    y1 = (y1 + v.y).max(r0.top() + 4.0);
                }
                let r = Rect::new(x0, y0, x1 - x0, y1 - y0);
                // the opposite side stays where it was on the picture
                let m = c + crate::geom::rot(r.center() - r0.center(), d.origin_angle);
                self.rect = Rect::new(m.x - r.w / 2.0, m.y - r.h / 2.0, r.w, r.h);
            }
        }
    }
}
