//! Slow commands away from the window's thread, their answers back on it.
use std::any::Any;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};

type Then = Box<dyn FnOnce(Box<dyn Any + Send>)>;
thread_local! {
    static NEXT: Cell<u64> = const { Cell::new(0) };
    static WAITING: RefCell<HashMap<u64, Then>> = RefCell::new(HashMap::new());
}

/// What a person reads when a command stopped where none should.
pub fn stopped(why: &str) -> String {
    format!("This stopped unexpectedly and may not be finished: {why}")
}
/// `f` on a thread of its own; `then` gets its answer on the window's, or why
/// it stopped: a window that waits is never left waiting.
pub fn beside<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static, then: impl FnOnce(Result<T, String>) + 'static) {
    let id = NEXT.replace(NEXT.get() + 1);
    let then: Then = Box::new(move |a| {
        if let Ok(a) = a.downcast::<Result<T, String>>() {
            then(*a);
        }
    });
    WAITING.with_borrow_mut(|w| w.insert(id, then));
    std::thread::spawn(move || {
        let a = catch_unwind(AssertUnwindSafe(f)).map_err(|p| {
            p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| "no reason given".into())
        });
        let a: Box<dyn Any + Send> = Box::new(a);
        vs_ui::window::on_window_thread(move || {
            let then = WAITING.with_borrow_mut(|w| w.remove(&id));
            if let Some(then) = then {
                then(a);
            }
        });
    });
}
/// How many answers are still to come.
pub fn waiting() -> usize {
    WAITING.with_borrow(HashMap::len)
}
