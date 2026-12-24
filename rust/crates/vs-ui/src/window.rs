//! Around windows: shown on top of another one that then waits, their size
//! and place kept, the title bar in the design's colours, and Windows' own
//! settings. Everything but `on_window_thread` is for the window thread.
use crate::theme;
use serde_json::{json, Value};
use slint::winit_030::WinitWindowAccessor;
use slint::{CloseRequestResponse, ComponentHandle, LogicalPosition, LogicalSize, PhysicalPosition, Timer, Window};
use std::cell::RefCell;
use std::rc::Rc;
use std::time::Duration;

/// Runs `f` on the window thread, from any thread. Lost when no window
/// program runs (any more).
pub fn on_window_thread(f: impl FnOnce() + Send + 'static) {
    let _ = slint::invoke_from_event_loop(f);
}

/// Runs `f` on the window thread after `ms`, once what happens now is done.
pub fn later(ms: u64, f: impl FnOnce() + 'static) {
    Timer::single_shot(Duration::from_millis(ms), f);
}

/// The size the window's Slint asks for (preferred-width, -height), for its
/// first show: Slint 1.19 on a real screen can take the smallest allowed, and
/// has done so already when the window was drawn on before. A window shown
/// again keeps the size it had.
fn preferred(w: &Window) -> Option<LogicalSize> {
    if !theme::first_show(address(w)) || w.is_visible() {
        return None;
    }
    use slint::private_unstable_api::re_exports::{ItemTreeRc, Orientation, WindowInner};
    let c = WindowInner::from_pub(w).try_component()?;
    let c = ItemTreeRc::borrow_pin(&c);
    let [x, y] = [Orientation::Horizontal, Orientation::Vertical].map(|o| c.as_ref().layout_info(o).preferred_bounded());
    (x > 0.0 && y > 0.0).then(|| LogicalSize::new(x, y))
}

/// Shows a window in the design's colours; `place` is what `place()` gave the
/// last time, or null: then it has its preferred size, or the one it had before.
pub fn show<T: ComponentHandle + 'static>(ui: &T, place: &Value) {
    let n = |k: &str| place[k].as_f64();
    let w = ui.window();
    let asked = preferred(w);
    if let (Some(width), Some(height)) = (n("w"), n("h")) {
        w.set_size(LogicalSize::new(width.clamp(200.0, 20000.0) as f32, height.clamp(120.0, 20000.0) as f32));
    } else if let Some(size) = asked {
        w.set_size(size);
    }
    if let (Some(x), Some(y)) = (n("x"), n("y")) {
        w.set_position(LogicalPosition::new(x as f32, y as f32));
    }
    if place["maximized"] == true {
        w.set_maximized(true);
    }
    let _ = ui.show();
    let ui = ui.as_weak();
    later(0, move || {
        if let Some(ui) = ui.upgrade() {
            title_bar(ui.window());
            back_on_screen(ui.window());
        }
    });
}

/// Size and place to keep in the settings, given to `show` the next time.
pub fn place(w: &Window) -> Value {
    let (k, p, s) = (w.scale_factor(), w.position(), w.size());
    let r = |v: f32| (v / k).round() as f64;
    json!({"x": r(p.x as f32), "y": r(p.y as f32), "w": r(s.width as f32), "h": r(s.height as f32), "maximized": w.is_maximized()})
}

/// A place saved with another screen can lie outside all of them: then the
/// window comes to the middle of the first.
fn back_on_screen(w: &Window) {
    let to = w.with_winit_window(|win| {
        let (p, s) = (win.outer_position().ok()?, win.outer_size());
        let mut screens = win.available_monitors().map(|m| (m.position(), m.size()));
        let first = screens.next()?;
        // enough of the title bar to take hold of
        let seen = |(mp, ms): (slint::winit_030::winit::dpi::PhysicalPosition<i32>, slint::winit_030::winit::dpi::PhysicalSize<u32>)| {
            p.x + (s.width as i32) > mp.x + 60 && p.x < mp.x + ms.width as i32 - 60 && p.y >= mp.y - 20 && p.y < mp.y + ms.height as i32 - 40
        };
        if seen(first) || screens.any(seen) {
            return None;
        }
        let half = |a: u32, b: u32| (a.saturating_sub(b) / 2) as i32;
        Some(PhysicalPosition::new(first.0.x + half(first.1.width, s.width), first.0.y + half(first.1.height, s.height)))
    });
    if let Some(Some(p)) = to {
        w.set_position(p);
    }
}

/// Places a window of its own (a popup) at this point of `owner`'s content.
pub fn below(owner: &Window, popup: &Window, (x, y): (f32, f32)) {
    let k = owner.scale_factor();
    let content = owner.with_winit_window(|w| w.inner_position().ok().map(|p| (p.x, p.y))).flatten();
    let from = content.unwrap_or_else(|| (owner.position().x, owner.position().y));
    popup.set_position(PhysicalPosition::new(from.0 + (x * k) as i32, from.1 + (y * k) as i32));
}

// ------------------------------------------------------------ one on another
struct Modal {
    /// address of the dialog's and of its owner's `Window`, only compared
    me: usize,
    owner: Option<usize>,
    with: Box<dyn Fn(&mut dyn FnMut(&Window))>,
}

thread_local! {
    static MODALS: RefCell<Vec<Rc<Modal>>> = const { RefCell::new(Vec::new()) };
}

pub(crate) fn address(w: &Window) -> usize {
    w as *const Window as usize
}

/// Shows `dialog` over `owner`, which takes no clicks or keys until
/// `close_modal`. The dialog is kept alive until then. `on_x` is asked when
/// its x is clicked: true closes it. Without an owner it stands over the
/// dialog that is open now, or alone.
pub fn open_modal<T: ComponentHandle + 'static>(owner: Option<&Window>, dialog: &T, on_x: impl Fn() -> bool + 'static) {
    let top = MODALS.with_borrow(|m| m.last().cloned());
    let owner_at = owner.map(address).or(top.as_ref().map(|t| t.me));
    let kept = dialog.clone_strong();
    MODALS.with_borrow_mut(|m| m.push(Rc::new(Modal { me: address(dialog.window()), owner: owner_at, with: Box::new(move |f| f(kept.window())) })));
    let weak = dialog.as_weak();
    dialog.window().on_close_requested(move || {
        if on_x() {
            if let Some(d) = weak.upgrade() {
                close_modal(&d);
            }
        }
        CloseRequestResponse::KeepWindowShown
    });
    if let Some(size) = preferred(dialog.window()) {
        dialog.window().set_size(size);
    }
    let _ = dialog.show();
    if let Some(at) = owner_at {
        theme::wait_at(at, 1);
    }
    let weak = dialog.as_weak();
    later(0, move || {
        let Some(d) = weak.upgrade() else { return };
        title_bar(d.window());
        if let Some(at) = owner_at {
            theme::window_at(at, &mut |o| {
                let (p, s, me) = (o.position(), o.size(), d.window().size());
                let screen = o.with_winit_window(|w| w.current_monitor().map(|m| ((m.position().x, m.size().width), (m.position().y, m.size().height)))).flatten();
                let (x, y) = (over(p.x, s.width, me.width, screen.map(|m| m.0)), over(p.y, s.height, me.height, screen.map(|m| m.1)));
                d.window().set_position(PhysicalPosition::new(x, y.max(p.y.max(0))));
                native::own(d.window(), o);
            });
        }
    });
}

/// Where something `me` long starts to stand in the middle of what starts at
/// `at` and is `size` long, but on the screen (start, length).
fn over(at: i32, size: u32, me: u32, screen: Option<(i32, u32)>) -> i32 {
    let mid = at + (size as i32 - me as i32) / 2;
    screen.map_or(mid, |(from, long)| mid.min(from + long as i32 - me as i32).max(from))
}

/// Hides a dialog and gives its owner back to the user.
pub fn close_modal(dialog: &impl ComponentHandle) {
    let me = address(dialog.window());
    let Some(m) = MODALS.with_borrow_mut(|all| all.iter().position(|m| m.me == me).map(|i| all.remove(i))) else {
        let _ = dialog.hide();
        return;
    };
    if let Some(at) = m.owner {
        theme::window_at(at, &mut native::free);      // first, or Windows brings another program to the front
        theme::wait_at(at, -1);
    }
    let _ = dialog.hide();
    later(0, move || drop(m));                        // it may be running one of its own callbacks
}

/// How many dialogs are open.
pub fn modals() -> usize {
    MODALS.with_borrow(Vec::len)
}

#[cfg(feature = "testing")]
pub(crate) fn top_address() -> Option<usize> {
    MODALS.with_borrow(|m| m.last().map(|m| m.me))
}

/// The dialog that waits for an answer to the front: its owner was clicked.
pub fn raise_top() {
    if let Some(m) = MODALS.with_borrow(|m| m.last().cloned()) {
        (m.with)(&mut to_front);
    }
}

pub fn to_front(w: &Window) {
    w.with_winit_window(|w| {
        w.set_minimized(false);
        w.focus_window();
    });
}

// ------------------------------------------------------------ the system
/// Windows' app mode is dark.
pub fn system_prefers_dark() -> bool {
    native::prefers_dark()
}
/// Settings > Accessibility > Visual effects > Animation effects.
pub fn animations_on() -> bool {
    native::animations()
}
/// Title bar, its words and the window's edge in the design's colours
/// (Windows 11); nothing elsewhere.
pub fn title_bar(w: &Window) {
    let l = theme::look();
    let c = |k| crate::design::colour_of(k, l.dark, false);
    native::title_bar(w, l.dark, c("bg"), c("text"), c("stroke"));
}

#[cfg(windows)]
mod native {
    use super::*;
    use raw_window_handle::{HasWindowHandle, RawWindowHandle};
    use slint::Color;
    use windows_sys::Win32::Foundation::HWND;
    use windows_sys::Win32::Graphics::Dwm::DwmSetWindowAttribute;
    use windows_sys::Win32::System::Registry::{RegGetValueW, HKEY_CURRENT_USER, RRF_RT_REG_DWORD};
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::EnableWindow;
    use windows_sys::Win32::UI::WindowsAndMessaging::{SetWindowLongPtrW, SystemParametersInfoW, GWLP_HWNDPARENT, SPI_GETCLIENTAREAANIMATION};

    fn hwnd(w: &Window) -> Option<HWND> {
        w.with_winit_window(|w| match w.window_handle().ok()?.as_raw() {
            RawWindowHandle::Win32(h) => Some(h.hwnd.get() as HWND),
            _ => None,
        })?
    }
    pub fn own(dialog: &Window, owner: &Window) {
        if let (Some(d), Some(o)) = (hwnd(dialog), hwnd(owner)) {
            unsafe {
                SetWindowLongPtrW(d, GWLP_HWNDPARENT, o as _);
                EnableWindow(o, 0);
            }
        }
    }
    pub fn free(owner: &Window) {
        if let Some(o) = hwnd(owner) {
            unsafe { EnableWindow(o, 1) };
        }
    }
    pub fn title_bar(w: &Window, dark: bool, bg: Color, text: Color, edge: Color) {
        let Some(h) = hwnd(w) else { return };
        let set = |attr: u32, v: u32| unsafe { DwmSetWindowAttribute(h, attr, (&v as *const u32).cast(), 4) };
        let cref = |c: Color| (c.blue() as u32) << 16 | (c.green() as u32) << 8 | c.red() as u32;
        if set(20, dark as u32) != 0 {
            set(19, dark as u32);                     // immersive dark mode, its older number
        }
        set(35, cref(bg));
        set(36, cref(text));
        set(34, cref(edge));
        set(33, 2);                                   // rounded corners
    }
    pub fn prefers_dark() -> bool {
        let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
        let (key, name) = (wide(r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"), wide("AppsUseLightTheme"));
        let (mut v, mut n) = (1u32, 4u32);
        let ok = unsafe { RegGetValueW(HKEY_CURRENT_USER, key.as_ptr(), name.as_ptr(), RRF_RT_REG_DWORD, std::ptr::null_mut(), (&mut v as *mut u32).cast(), &mut n) };
        ok == 0 && v == 0
    }
    pub fn animations() -> bool {
        let mut v = 1i32;
        let ok = unsafe { SystemParametersInfoW(SPI_GETCLIENTAREAANIMATION, 0, (&mut v as *mut i32).cast(), 0) };
        ok == 0 || v != 0
    }
}

#[cfg(not(windows))]
mod native {
    use super::*;
    pub fn own(_: &Window, _: &Window) {}
    pub fn free(_: &Window) {}
    pub fn title_bar(_: &Window, _: bool, _: slint::Color, _: slint::Color, _: slint::Color) {}
    pub fn prefers_dark() -> bool {
        cfg!(target_os = "macos") && std::process::Command::new("defaults").args(["read", "-g", "AppleInterfaceStyle"]).output().is_ok_and(|o| o.stdout.starts_with(b"Dark"))
    }
    pub fn animations() -> bool {
        true
    }
}

#[cfg(test)]
#[test]
fn a_dialog_stays_on_the_screen() {
    assert_eq!(over(100, 800, 400, Some((0, 1440))), 300);
    assert_eq!(over(20, 500, 1400, Some((0, 1440))), 0);
    assert_eq!(over(1000, 400, 800, Some((0, 1440))), 640);
    assert_eq!(over(-1900, 800, 400, Some((-1920, 1920))), -1700);       // a screen on the left
    assert_eq!(over(20, 500, 1400, None), -430);
}
