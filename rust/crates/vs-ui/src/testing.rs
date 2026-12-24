//! Windows without a screen, for tests: drawn by the software renderer into
//! pictures, with a mouse and keys that are functions. One test program, one
//! thread: put everything into one #[test], or start the program with
//! `harness = false`.
use slint::platform::software_renderer::{MinimalSoftwareWindow, RepaintBufferType};
use slint::platform::{EventLoopProxy, Key, Platform, PointerEventButton, WindowAdapter, WindowEvent};
use slint::{ComponentHandle, EventLoopError, LogicalPosition, PhysicalSize, PlatformError, Rgb8Pixel, SharedPixelBuffer, Window};
use std::cell::{Cell, RefCell};
use std::path::Path;
use std::rc::Rc;
use std::sync::Mutex;
use std::time::Duration;

thread_local! {
    static NOW: Cell<Duration> = const { Cell::new(Duration::ZERO) };
    static QUIET: Cell<bool> = const { Cell::new(false) };
    static FILES: RefCell<std::collections::VecDeque<Vec<std::path::PathBuf>>> = const { RefCell::new(std::collections::VecDeque::new()) };
    static MADE: RefCell<Vec<Rc<MinimalSoftwareWindow>>> = const { RefCell::new(Vec::new()) };
}

/// What other threads want done on the window thread; `wait` does it.
static WANTED: Mutex<Vec<Box<dyn FnOnce() + Send>>> = Mutex::new(Vec::new());
struct Post;
impl EventLoopProxy for Post {
    fn quit_event_loop(&self) -> Result<(), EventLoopError> {
        Ok(())
    }
    fn invoke_from_event_loop(&self, f: Box<dyn FnOnce() + Send>) -> Result<(), EventLoopError> {
        WANTED.lock().unwrap().push(f);
        Ok(())
    }
}

struct NoScreen;
impl Platform for NoScreen {
    fn create_window_adapter(&self) -> Result<Rc<dyn WindowAdapter>, PlatformError> {
        let w = MinimalSoftwareWindow::new(RepaintBufferType::NewBuffer);
        MADE.with_borrow_mut(|m| m.push(w.clone()));
        Ok(w)
    }
    fn duration_since_start(&self) -> Duration {
        NOW.get()
    }
    fn new_event_loop_proxy(&self) -> Option<Box<dyn EventLoopProxy>> {
        Some(Box::new(Post))
    }
}

/// Call first, before any window is made.
pub fn no_screen() {
    let _ = slint::platform::set_platform(Box::new(NoScreen));
    QUIET.set(true);
    crate::init();
    crate::theme::set_motion(false);
}

/// What the next file window (`files::ask_...`) answers; without one it is
/// as if Cancel was pressed. The system's own never opens in a test.
pub fn next_files(paths: &[&str]) {
    FILES.with_borrow_mut(|f| f.push_back(paths.iter().map(Into::into).collect()));
}
pub(crate) fn file_answer() -> Option<Vec<std::path::PathBuf>> {
    QUIET.get().then(|| FILES.with_borrow_mut(|f| f.pop_front()).unwrap_or_default())
}

/// Lets time pass: timers and animations go on, and what other threads sent
/// with `window::on_window_thread` (or a `Weak`) is done. For real threads:
/// `until`.
pub fn wait(ms: u64) {
    for _ in 0..ms.div_ceil(10) {
        let wanted = std::mem::take(&mut *WANTED.lock().unwrap());
        wanted.into_iter().for_each(|f| f());
        NOW.set(NOW.get() + Duration::from_millis(10));
        slint::platform::update_timers_and_animations();
    }
}

/// Waits, in real time too, until `done` says so. False after `seconds`.
pub fn until(seconds: f64, mut done: impl FnMut() -> bool) -> bool {
    let end = std::time::Instant::now() + Duration::from_secs_f64(seconds);
    loop {
        wait(10);
        if done() {
            return true;
        }
        if std::time::Instant::now() > end {
            return false;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn adapter(w: &Window) -> Rc<MinimalSoftwareWindow> {
    MADE.with_borrow(|m| m.iter().find(|a| std::ptr::eq(&***a as &Window, w)).cloned()).expect("no_screen() comes before the window")
}

/// The dialog that waits for an answer (vs_ui::dialogs and open_modal), at this
/// size; a real screen would give it the size it asks for.
pub fn dialog(width: u32, height: u32) -> Rc<MinimalSoftwareWindow> {
    let at = crate::window::top_address().expect("no dialog is open");
    let a = MADE.with_borrow(|m| m.iter().find(|a| std::ptr::from_ref::<Window>(a) as usize == at).cloned()).unwrap();
    a.set_size(PhysicalSize::new(width, height));
    a.dispatch_event(WindowEvent::WindowActiveChanged(true));
    wait(20);
    a
}

/// Shows the window at this size (logical pixels) and scale.
pub fn show(ui: &impl ComponentHandle, width: u32, height: u32, scale: f32) {
    let w = ui.window();
    w.dispatch_event(WindowEvent::ScaleFactorChanged { scale_factor: scale });
    ui.show().unwrap();
    w.set_size(PhysicalSize::new((width as f32 * scale) as u32, (height as f32 * scale) as u32));
    w.dispatch_event(WindowEvent::WindowActiveChanged(true));
    wait(20);
}

/// What the window shows now.
pub fn picture(w: &Window) -> SharedPixelBuffer<Rgb8Pixel> {
    let (a, size) = (adapter(w), w.size());
    let mut buf = SharedPixelBuffer::<Rgb8Pixel>::new(size.width, size.height);
    for _ in 0..2 {      // the first pass may still settle the layout
        slint::platform::update_timers_and_animations();
        a.request_redraw();
        a.draw_if_needed(|r| {
            r.render(buf.make_mut_slice(), size.width as usize);
        });
    }
    buf
}

pub fn save(w: &Window, file: impl AsRef<Path>) {
    let p = picture(w);
    let file = file.as_ref();
    std::fs::create_dir_all(file.parent().unwrap()).unwrap();
    let mut e = png::Encoder::new(std::io::BufWriter::new(std::fs::File::create(file).unwrap()), p.width(), p.height());
    e.set_color(png::ColorType::Rgb);
    e.set_depth(png::BitDepth::Eight);
    e.write_header().unwrap().write_image_data(p.as_bytes()).unwrap();
}

pub fn move_to(w: &Window, x: f32, y: f32) {
    w.dispatch_event(WindowEvent::PointerMoved { position: LogicalPosition::new(x, y) });
    wait(10);
}
pub fn press(w: &Window, x: f32, y: f32, button: PointerEventButton) {
    move_to(w, x, y);
    w.dispatch_event(WindowEvent::PointerPressed { position: LogicalPosition::new(x, y), button });
    wait(10);
}
pub fn release(w: &Window, x: f32, y: f32, button: PointerEventButton) {
    w.dispatch_event(WindowEvent::PointerReleased { position: LogicalPosition::new(x, y), button });
    wait(10);
}
pub fn click(w: &Window, x: f32, y: f32) {
    press(w, x, y, PointerEventButton::Left);
    release(w, x, y, PointerEventButton::Left);
}
pub fn right_click(w: &Window, x: f32, y: f32) {
    press(w, x, y, PointerEventButton::Right);
    release(w, x, y, PointerEventButton::Right);
}
pub fn drag(w: &Window, from: (f32, f32), to: (f32, f32)) {
    press(w, from.0, from.1, PointerEventButton::Left);
    for i in 1..=8 {
        let k = i as f32 / 8.0;
        move_to(w, from.0 + (to.0 - from.0) * k, from.1 + (to.1 - from.1) * k);
    }
    release(w, to.0, to.1, PointerEventButton::Left);
}
/// Positive: up.
pub fn wheel(w: &Window, x: f32, y: f32, delta: f32) {
    w.dispatch_event(WindowEvent::PointerScrolled { position: LogicalPosition::new(x, y), delta_x: 0.0, delta_y: delta });
    wait(10);
}
pub fn key(w: &Window, k: Key) {
    let text: slint::SharedString = k.into();
    w.dispatch_event(WindowEvent::KeyPressed { text: text.clone() });
    w.dispatch_event(WindowEvent::KeyReleased { text });
    wait(10);
}
pub fn type_text(w: &Window, text: &str) {
    for c in text.chars() {
        w.dispatch_event(WindowEvent::KeyPressed { text: c.into() });
        w.dispatch_event(WindowEvent::KeyReleased { text: c.into() });
    }
    wait(10);
}
