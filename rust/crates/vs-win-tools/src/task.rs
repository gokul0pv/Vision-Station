//! Work on a thread of its own, its answer fetched by a timer of the window's.
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Mutex};

pub struct Task<T>(Arc<Mutex<Option<Result<T, String>>>>);
impl<T: Send + 'static> Task<T> {
    pub fn run(name: &str, f: impl FnOnce() -> Result<T, String> + Send + 'static) -> Task<T> {
        let slot = Arc::new(Mutex::new(None));
        let to = slot.clone();
        let put = move |v| *to.lock().unwrap_or_else(|e| e.into_inner()) = Some(v);
        let started = std::thread::Builder::new().name(name.into()).spawn(move || {
            put(catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|p| {
                Err(p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| "it stopped unexpectedly".into()))
            }));
        });
        if let Err(e) = started {
            *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(Err(e.to_string()));
        }
        Task(slot)
    }
    /// The answer, once.
    pub fn take(&self) -> Option<Result<T, String>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).take()
    }
}
