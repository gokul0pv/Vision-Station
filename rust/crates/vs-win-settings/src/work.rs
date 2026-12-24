//! Slow commands away from the window's thread, their answers back on it. One
//! that panics answers too, with why, so that no window waits for good.
use std::any::Any;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc::{channel, Sender};

type Answer = Box<dyn Any + Send>;
type Then = Box<dyn FnOnce(Answer)>;
type Job = Box<dyn FnOnce() + Send>;
thread_local! {
    static NEXT: Cell<u64> = const { Cell::new(0) };
    static WAITING: RefCell<HashMap<u64, Then>> = RefCell::new(HashMap::new());
}

/// Commands that touch the same camera and light: one after the other.
pub struct Line(Sender<Job>);
impl Line {
    pub fn new() -> Line {
        let (s, jobs) = channel::<Job>();
        std::thread::spawn(move || jobs.into_iter().for_each(|j| j()));
        Line(s)
    }
    /// `f` in its turn; `then` gets its answer on the window's thread.
    pub fn run<T: Send + 'static>(&self, f: impl FnOnce() -> T + Send + 'static, then: impl FnOnce(Result<T, String>) + 'static) {
        let _ = self.0.send(job(f, then));
    }
}
/// `f` at once, beside everything else.
pub fn beside<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static, then: impl FnOnce(Result<T, String>) + 'static) {
    let j = job(f, then);
    std::thread::spawn(j);
}
fn job<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static, then: impl FnOnce(Result<T, String>) + 'static) -> Job {
    let id = NEXT.replace(NEXT.get() + 1);
    let then: Then = Box::new(move |a| {
        if let Ok(a) = a.downcast::<Result<T, String>>() {
            then(*a);
        }
    });
    WAITING.with_borrow_mut(|w| w.insert(id, then));
    Box::new(move || {
        let a: Answer = Box::new(catch_unwind(AssertUnwindSafe(f)).map_err(|p| {
            let why = p.downcast_ref::<String>().map(String::as_str).or_else(|| p.downcast_ref::<&str>().copied()).unwrap_or("no reason given");
            format!("The command stopped unexpectedly: {why}")
        }));
        vs_ui::window::on_window_thread(move || {
            let then = WAITING.with_borrow_mut(|w| w.remove(&id));
            if let Some(then) = then {
                then(a);
            }
        });
    })
}
/// How many answers are still to come.
pub fn waiting() -> usize {
    WAITING.with_borrow(HashMap::len)
}
