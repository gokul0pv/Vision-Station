//! Which look is on, and every open window that follows it. All of this is
//! for the window thread.
use crate::{design, window};
use slint::{Color, Window};
use std::cell::{Cell, RefCell};
use std::rc::Rc;

/// What a window's `Theme` global is filled from.
#[derive(Clone, Debug, PartialEq)]
pub struct Look {
    pub dark: bool,
    pub glass: bool,
    pub motion: bool,
    /// Hints show their keys, "(F5)".
    pub keys: bool,
    pub font: String,
    pub mono: String,
}

type Shown = Box<dyn Fn(&mut dyn FnMut(&Window)) -> bool>;
struct Follower {
    fill: Box<dyn Fn(&Look, bool) -> bool>,
    window: Shown,
    /// how many dialogs wait on top of it
    waiting: Cell<u32>,
    shown: Cell<bool>,
}

impl Follower {
    fn alive(&self) -> bool {
        let mut yes = false;
        (self.window)(&mut |_| yes = true);
        yes
    }
}

thread_local! {
    static LOOK: RefCell<Look> = RefCell::new(Look { dark: false, glass: false, motion: true, keys: false, font: "Inter".into(), mono: "Consolas".into() });
    static WINDOWS: RefCell<Vec<Rc<Follower>>> = const { RefCell::new(Vec::new()) };
    static CHANGED: RefCell<Vec<Rc<dyn Fn(&Look)>>> = const { RefCell::new(Vec::new()) };
    static READY: Cell<bool> = const { Cell::new(false) };
}

/// Registers the bundled typeface and reads the PC's animation setting. Once,
/// before the first window; later calls do nothing (follow_theme! calls it).
pub fn init() {
    if READY.replace(true) {
        return;
    }
    let mut fonts = slint::fontique_012::shared_collection();
    for data in [&include_bytes!("../assets/fonts/Inter-Regular.ttf")[..], include_bytes!("../assets/fonts/Inter-Medium.ttf"),
                 include_bytes!("../assets/fonts/Inter-SemiBold.ttf"), include_bytes!("../assets/fonts/Inter-Bold.ttf")] {
        fonts.register_fonts(slint::fontique_012::fontique::Blob::new(std::sync::Arc::new(data)), None);
    }
    let mut first = |names: &[&str], or: &str| names.iter().find(|n| fonts.family_id(n).is_some()).unwrap_or(&or).to_string();
    let (font, mono) = (first(&design::FONTS, "Inter"), first(&[&design::MONO_FONTS[..], &["Menlo", "Courier New"]].concat(), "Consolas"));   // the last two: Python's "monospace"
    let motion = std::env::var("VS_MOTION").map_or(true, |v| v != "0") && window::animations_on();
    LOOK.with_borrow_mut(|l| *l = Look { font, mono, motion, ..l.clone() });
}

pub fn look() -> Look {
    LOOK.with_borrow(Clone::clone)
}

pub fn is_dark() -> bool {
    LOOK.with_borrow(|l| l.dark)
}

/// A colour of the current mode by its name in design.py: colour("accent").
pub fn colour(name: &str) -> Color {
    LOOK.with_borrow(|l| design::colour_of(name, l.dark, false))
}

/// "light", "dark", or anything else to follow Windows. Returns what it became.
pub fn apply(mode: &str) -> &'static str {
    let dark = match mode {
        "dark" => true,
        "light" => false,
        _ => window::system_prefers_dark(),
    };
    change(|l| l.dark = dark);
    if dark { "dark" } else { "light" }
}

pub fn set_glass(on: bool) {
    change(|l| l.glass = on);
}
pub fn set_motion(on: bool) {
    change(|l| l.motion = on);
}
/// Settings > General > Show keyboard shortcuts in hints.
pub fn set_keys_in_hints(on: bool) {
    change(|l| l.keys = on);
}

/// Changes the look; every window that follows it is filled again.
pub fn change(f: impl FnOnce(&mut Look)) {
    init();
    let mut new = look();
    f(&mut new);
    if new == look() {
        return;
    }
    LOOK.with_borrow_mut(|l| *l = new.clone());
    refresh();
    for f in CHANGED.with_borrow(Clone::clone) {
        f(&new);
    }
}

/// Runs `f` after every change, for code that draws pictures in the theme's colours.
pub fn on_change(f: impl Fn(&Look) + 'static) {
    CHANGED.with_borrow_mut(|c| c.push(Rc::new(f)));
}

fn followers() -> Vec<Rc<Follower>> {
    WINDOWS.with_borrow(Clone::clone)
}

/// Fills all windows, and forgets those that are gone.
fn refresh() {
    let l = look();
    let gone: Vec<_> = followers().into_iter().filter(|w| !(w.fill)(&l, w.waiting.get() > 0)).collect();
    WINDOWS.with_borrow_mut(|all| all.retain(|w| !gone.iter().any(|g| Rc::ptr_eq(g, w))));
    for w in followers() {
        (w.window)(&mut |win| window::title_bar(win));
    }
}

/// What `follow_theme!` calls.
#[doc(hidden)]
pub fn follow(fill: Box<dyn Fn(&Look, bool) -> bool>, window: Shown) {
    init();
    let f = Rc::new(Follower { fill, window, waiting: Cell::new(0), shown: Cell::new(false) });
    (f.fill)(&look(), false);
    // those of closed windows go: a program may run for weeks
    let gone: Vec<_> = followers().into_iter().filter(|w| !w.alive()).collect();
    WINDOWS.with_borrow_mut(|all| {
        all.retain(|w| !gone.iter().any(|g| Rc::ptr_eq(g, w)));
        all.push(f);
    });
}

/// How many windows are kept (tests).
#[doc(hidden)]
pub fn followed() -> usize {
    WINDOWS.with_borrow(Vec::len)
}

/// The window at this address, if it follows the theme and still exists.
pub(crate) fn window_at(at: usize, f: &mut dyn FnMut(&Window)) {
    for w in followers() {
        (w.window)(&mut |win| if win as *const Window as usize == at { f(win) });
    }
}

/// True once for the window at this address: it was not shown before.
pub(crate) fn first_show(at: usize) -> bool {
    let mut first = false;
    for w in followers() {
        (w.window)(&mut |win| if win as *const Window as usize == at { first |= !w.shown.replace(true) });
    }
    first
}

/// Marks a window as waiting for a dialog on top of it (+1) or no longer (-1).
pub(crate) fn wait_at(at: usize, by: i32) {
    for w in followers() {
        let mut me = false;
        (w.window)(&mut |win| me = win as *const Window as usize == at);
        if me {
            w.waiting.set(w.waiting.get().saturating_add_signed(by));
            (w.fill)(&look(), w.waiting.get() > 0);
        }
    }
}

/// Gives a window made in any crate the current look and every later change:
///
/// ```ignore
/// let ui = MainWindow::new()?;
/// vs_ui::follow_theme!(ui);
/// ```
///
/// The crate's main .slint file must `export { Theme } from "@vs/all.slint";`
/// and the generated `Theme` be in scope (or named: `follow_theme!(ui, ui::Theme)`).
#[macro_export]
macro_rules! follow_theme {
    ($win:expr) => { $crate::follow_theme!($win, Theme) };
    ($win:expr, $theme:path) => {{
        use $theme as VsTheme;
        let weak = ::slint::ComponentHandle::as_weak(&$win);
        {
            let g = ::slint::ComponentHandle::global::<VsTheme>(&$win);
            // the struct is this crate's own type: without a handler yet, the
            // callback gives an empty one
            let blank = g.invoke_icon_art("".into());
            g.on_icon_art(move |name| {
                let mut a = blank.clone();
                $crate::fill_art!(a, name);
                a
            });
            g.on_without_keys(|t| if $crate::theme::look().keys { t } else { $crate::hints::without_keys(&t).into() });
            g.on_blocked_clicked($crate::window::raise_top);
            g.set_attached(true);
        }
        let shown = weak.clone();
        $crate::theme::follow(
            ::std::boxed::Box::new(move |look, blocked| {
                let Some(w) = weak.upgrade() else { return false };
                let g = ::slint::ComponentHandle::global::<VsTheme>(&w);
                g.set_dark(look.dark);
                g.set_glass(look.glass);
                g.set_motion(look.motion);
                g.set_font(look.font.as_str().into());
                g.set_mono(look.mono.as_str().into());
                g.set_blocked(blocked);
                true
            }),
            ::std::boxed::Box::new(move |f| match shown.upgrade() {
                Some(w) => { f(::slint::ComponentHandle::window(&w)); true }
                None => false,
            }),
        );
    }};
}

#[doc(hidden)]
#[macro_export]
macro_rules! fill_art {
    ($a:ident, $name:expr) => {
        if let Some(art) = $crate::icons::art(&$name) {
            $a.fill = art.fill.into();
            $a.line = art.line;
            $a.ink_on_top = art.ink_on_top;
            $a.ink_stroke = art.ink_stroke.into();
            $a.accent_stroke = art.accent_stroke.into();
            $a.accent_fill = art.accent_fill.into();
            $a.own_colour = art.colour.is_some();
            $a.colour = $crate::design::argb(art.colour.unwrap_or(0));
        }
    };
}
