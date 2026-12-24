//! From the first window to the last: a splash while the jobs are opened (on
//! a thread) and the networks made ready, then the main window; at the end
//! the station is closed, whatever ended the windows.
use crate::ui::Splash;
use crate::{crash, os, App};
use slint::winit_030::{winit, WinitWindowAccessor};
use slint::{ComponentHandle, Timer, TimerMode};
use std::cell::RefCell;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::rc::Rc;
use std::time::{Duration, Instant};
use vs_engine::paths;
use vs_station::settings::GLASS;
use vs_station::{Controller, Settings, Setup};
use vs_ui::{dialogs, theme, window};

/// The main window opens after this long even when the networks are not ready.
const WARM_CAP: Duration = Duration::from_secs(20);
const DEMO: &str = "demo_led_panel";

/// A projects folder, with the demo shipped beside the program in it when it
/// is empty, so that there is something to open. Nothing is ever overwritten.
pub fn first_run(root: &Path) {
    let demo = paths::home().join("demo").join(DEMO);
    let made = std::fs::create_dir_all(root).and_then(|()| {
        if demo.is_dir() && std::fs::read_dir(root)?.next().is_none() {
            copy(&demo, &root.join(DEMO))?;
        }
        Ok(())
    });
    if let Err(e) = made {
        eprintln!("[paths] first-run set-up skipped: {e}");
    }
}
fn copy(from: &Path, to: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(to)?;
    for e in std::fs::read_dir(from)? {
        let e = e?;
        let to = to.join(e.file_name());
        if e.file_type()?.is_dir() {
            copy(&e.path(), &to)?;
        } else {
            std::fs::copy(e.path(), to)?;
        }
    }
    Ok(())
}

/// The splash at step `i` of three, `done` of the line filled.
pub fn splash_at(s: &Splash, i: i32, note: Option<&str>) {
    s.set_current(i);
    s.set_done(s.get_done().max((i as f32 / 3.0 + 0.04).min(1.0)));
    if let Some(n) = note {
        s.set_note(n.into());
    }
}
fn in_the_middle(s: &Splash) {
    let to = s.window().with_winit_window(|w: &winit::window::Window| {
        let m = w.current_monitor().or_else(|| w.primary_monitor())?;
        let (at, all, own) = (m.position(), m.size(), w.outer_size());
        Some(slint::PhysicalPosition::new(at.x + (all.width as i32 - own.width as i32) / 2, at.y + (all.height as i32 - own.height as i32) / 2))
    });
    if let Some(Some(to)) = to {
        s.window().set_position(to);
    }
}

/// The program while it runs: nothing, then the windows, or why there are none.
#[derive(Default)]
pub struct Begun {
    pub app: RefCell<Option<Rc<App>>>,
    pub failed: RefCell<Option<String>>,
    splash: RefCell<Option<Splash>>,
    warm: Timer,
}
thread_local! {
    static NOW: RefCell<Option<Rc<Begun>>> = const { RefCell::new(None) };
}
/// A line in the main window's status bar, from any thread; lost before there is one.
pub fn say(text: String) {
    window::on_window_thread(move || {
        let app = NOW.with_borrow(|b| b.as_ref().and_then(|b| b.app.borrow().clone()));
        if let Some(a) = app {
            a.main.status(&text, 10000);
        }
    });
}

impl Begun {
    /// Shows the splash and starts opening the jobs; needs the event loop
    /// to get on.
    pub fn begin(setup: impl FnOnce() -> Setup + Send + 'static) -> Result<Rc<Begun>, slint::PlatformError> {
        let me = Rc::new(Begun::default());
        NOW.with_borrow_mut(|n| *n = Some(me.clone()));
        let s = Splash::new()?;
        vs_ui::follow_theme!(s, crate::ui::Theme);
        splash_at(&s, 0, None);
        s.show()?;
        let weak = s.as_weak();
        // there is no native window before the event loop runs: waited for
        let _ = slint::spawn_local(async move {
            let Some(s) = weak.upgrade() else { return };
            if s.window().winit_window().await.is_ok() {
                in_the_middle(&s);
            }
        });
        *me.splash.borrow_mut() = Some(s);
        let opened = std::thread::Builder::new().name("start".into()).spawn(move || {
            let c = catch_unwind(AssertUnwindSafe(|| Controller::new(setup()))).unwrap_or_else(|_| Err("the jobs could not be opened (details in logs/crash.log)".into()));
            window::on_window_thread(move || if let Some(b) = NOW.with_borrow(Clone::clone) {
                b.opened(c);
            });
        });
        if let Err(e) = opened {
            me.fail(e.to_string());
        }
        Ok(me)
    }
    fn opened(self: &Rc<Self>, c: Result<Controller, String>) {
        let c = match c {
            Ok(c) => c,
            Err(e) => return self.fail(e),
        };
        let (x, y) = (c.clone(), c.clone());
        os::on_console_close(move || x.hand_back_light());
        os::on_session_end(move || session_ends(&y));
        match App::new(c.clone()) {
            Ok(app) => *self.app.borrow_mut() = Some(app),
            Err(e) => {
                c.end();
                return self.fail(e.to_string());
            }
        }
        if let Some(s) = &*self.splash.borrow() {
            splash_at(s, 1, Some("The first board is inspected at full speed once this is done."));
        }
        let (start, me) = (Instant::now(), Rc::downgrade(self));
        self.warm.start(TimerMode::Repeated, Duration::from_millis(30), move || {
            let Some(me) = me.upgrade() else { return };
            let t = start.elapsed();
            if c.view().warming && t < WARM_CAP {
                // fast at first, slower as it goes; never claims to be done
                if let Some(s) = &*me.splash.borrow() {
                    s.set_done(s.get_done().max((1.0 + 1.0 - (-t.as_secs_f32() / 4.0).exp()) / 3.0));
                }
                return;
            }
            me.warm.stop();
            me.show();
        });
    }
    fn show(&self) {
        let splash = self.splash.take();
        if let Some(s) = &splash {
            splash_at(s, 2, None);
        }
        let app = self.app.borrow().clone();
        if let Some(app) = app {
            app.main.show();
            app.c.open_cameras();           // in the background: ready for the first part
        }
        if let Some(s) = splash {
            let _ = s.hide();
        }
    }
    fn fail(&self, why: String) {
        crash::note(&format!("not started: {why}"));
        eprintln!("Vision Station did not start: {why}");
        *self.failed.borrow_mut() = Some(why.clone());
        if let Some(s) = self.splash.take() {
            let _ = s.hide();
        }
        dialogs::message(None, dialogs::Kind::Warning, "Vision Station", &format!("Vision Station could not start: {why}"), || {
            let _ = slint::quit_event_loop();
        });
    }
    /// The splash is gone and the main window open.
    pub fn is_open(&self) -> bool {
        self.app.borrow().is_some() && self.splash.borrow().is_none()
    }
    /// After the event loop, however it ended: the light handed back, results
    /// written. Edits not saved stay as drafts, offered at the next start.
    pub fn end(&self) {
        self.warm.stop();
        NOW.with_borrow_mut(|n| n.take());
        if let Some(app) = self.app.take() {
            app.main.keep_place();
            app.c.end();
            app.end();
            // Live Camera and Settings let go on threads, which would end with the program
            app.c.cameras().wait_closed(Duration::from_secs(10));
        }
        self.splash.take();
    }
}

/// Windows takes the program down when this returns: what `Begun::end` does,
/// from a thread of its own. The windows stay as they are, only the main
/// one's place is kept; `Begun::end` at the same time or after it does no harm.
pub fn session_ends(c: &Controller) {
    window::on_window_thread(|| {
        let app = NOW.with_borrow(|b| b.as_ref().and_then(|b| b.app.borrow().clone()));
        if let Some(a) = app {
            a.main.keep_place();
        }
    });
    c.end();
}

/// Cmd+Q on a Mac ends the program from inside the event loop, which then
/// never returns: the orderly end is done there.
struct Quit;
impl slint::winit_030::CustomApplicationHandler for Quit {
    fn exiting(&mut self, _: &winit::event_loop::ActiveEventLoop) -> slint::winit_030::EventResult {
        if let Some(b) = NOW.with_borrow(Clone::clone) {
            b.end();
        }
        slint::winit_030::EventResult::Propagate
    }
}

/// The application, until its main window is closed.
pub fn station(settings: &Settings, setup: impl FnOnce() -> Setup + Send + 'static) -> i32 {
    if cfg!(target_os = "macos") {
        let chosen = slint::BackendSelector::new().with_winit_custom_application_handler(Quit).select();
        if let Err(e) = chosen {
            eprintln!("Vision Station: {e}");
        }
    }
    vs_ui::init();
    theme::set_glass(settings.yes(GLASS, false));
    theme::apply(&settings.theme());
    let begun = match Begun::begin(setup) {
        Ok(b) => b,
        Err(e) => {
            crash::note(&format!("no window: {e}"));
            eprintln!("Vision Station: no window: {e}");
            return 1;
        }
    };
    // a panic in a window's code comes out here; it is in crash.log already.
    // Slint cannot go on after one, so the program ends, in order
    let ran = catch_unwind(AssertUnwindSafe(slint::run_event_loop_until_quit));
    begun.end();
    match ran {
        Ok(Ok(())) if begun.failed.borrow().is_none() => 0,
        Ok(Err(e)) => {
            crash::note(&format!("the windows ended: {e}"));
            1
        }
        _ => 1,
    }
}
