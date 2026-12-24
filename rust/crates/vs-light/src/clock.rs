//! Time, as something a test can hold still.
use crate::lock;
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Python's `threading.Event`.
#[derive(Default)]
pub struct Flag {
    on: Mutex<bool>,
    told: Condvar,
}
impl Flag {
    pub fn set(&self) {
        *lock(&self.on) = true;
        self.told.notify_all();
    }
    pub fn clear(&self) {
        *lock(&self.on) = false;
    }
    pub fn is_set(&self) -> bool {
        *lock(&self.on)
    }
    fn wait_real(&self, seconds: f64) -> bool {
        let g = lock(&self.on);
        let (g, _) = self.told.wait_timeout_while(g, Duration::from_secs_f64(seconds.max(0.0)), |on| !*on).unwrap_or_else(|e| e.into_inner());
        *g
    }
}

pub type Job = Box<dyn FnOnce() + Send>;

pub trait Clock: Send + Sync {
    /// seconds, only ever forwards
    fn now(&self) -> f64;
    fn sleep(&self, seconds: f64);
    /// until the flag is set or the time is over; whether it is set
    fn wait(&self, flag: &Flag, seconds: f64) -> bool;
    /// `job` on another thread after so long, unless the flag given back is set first
    fn after(&self, seconds: f64, job: Job) -> Arc<Flag>;
}

pub struct RealClock;
impl Clock for RealClock {
    fn now(&self) -> f64 {
        static START: OnceLock<Instant> = OnceLock::new();
        // never 0: "tried at 0" means not tried yet
        START.get_or_init(Instant::now).elapsed().as_secs_f64() + 1.0
    }
    fn sleep(&self, seconds: f64) {
        if seconds > 0.0 {
            std::thread::sleep(Duration::from_secs_f64(seconds));
        }
    }
    fn wait(&self, flag: &Flag, seconds: f64) -> bool {
        flag.wait_real(seconds)
    }
    fn after(&self, seconds: f64, job: Job) -> Arc<Flag> {
        let cancel = Arc::new(Flag::default());
        let c = cancel.clone();
        let made = std::thread::Builder::new().name("light-retry".into()).spawn(move || {
            if !c.wait_real(seconds) {
                job();
            }
        });
        if let Err(e) = made {
            eprintln!("[light] no thread for a retry: {e}");
        }
        cancel
    }
}

struct Later {
    at: f64,
    n: usize,
    cancel: Arc<Flag>,
    job: Job,
}
#[derive(Default)]
struct Times {
    now: f64,
    n: usize,
    later: Vec<Later>,
}
/// A clock that moves only when told to, or when somebody waits on it; what is
/// due then runs on that same thread.
pub struct FakeClock(Mutex<Times>);
impl FakeClock {
    pub fn new(now: f64) -> Arc<FakeClock> {
        Arc::new(FakeClock(Mutex::new(Times { now, ..Default::default() })))
    }
    /// The time moves, nothing that is due runs yet.
    pub fn bump(&self, seconds: f64) {
        lock(&self.0).now += seconds;
    }
    pub fn at(&self, at: f64, job: Job) -> Arc<Flag> {
        let mut t = lock(&self.0);
        let cancel = Arc::new(Flag::default());
        t.n += 1;
        let n = t.n;
        t.later.push(Later { at, n, cancel: cancel.clone(), job });
        cancel
    }
    /// Runs the next thing due until `end`; false (and the time is `end`) when there is none.
    fn step(&self, end: f64) -> bool {
        let job = {
            let mut t = lock(&self.0);
            t.later.retain(|l| !l.cancel.is_set());
            let next = (0..t.later.len()).filter(|i| t.later[*i].at <= end).min_by(|a, b| {
                let (a, b) = (&t.later[*a], &t.later[*b]);
                a.at.total_cmp(&b.at).then(a.n.cmp(&b.n))
            });
            match next {
                Some(i) => {
                    let l = t.later.remove(i);
                    t.now = t.now.max(l.at);
                    l.job
                }
                None => {
                    t.now = t.now.max(end);
                    return false;
                }
            }
        };
        job();
        true
    }
}
impl Clock for FakeClock {
    fn now(&self) -> f64 {
        lock(&self.0).now
    }
    fn sleep(&self, seconds: f64) {
        let end = self.now() + seconds;
        while self.step(end) {}
    }
    fn wait(&self, flag: &Flag, seconds: f64) -> bool {
        let end = self.now() + seconds;
        loop {
            if flag.is_set() {
                return true;
            }
            if !self.step(end) {
                return flag.is_set();
            }
        }
    }
    fn after(&self, seconds: f64, job: Job) -> Arc<Flag> {
        self.at(self.now() + seconds, job)
    }
}
