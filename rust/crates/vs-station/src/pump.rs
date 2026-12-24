//! One lock round everything the station knows, and one thread that brings
//! what other threads and timers have to say, in order.
use crate::controller::Core;
use crate::event::Event;
use crate::source::held;
use crate::view::View;
use std::collections::{BinaryHeap, VecDeque};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

pub(crate) type Act = Box<dyn FnOnce(&mut Core) + Send>;
/// Something to be done on the station's thread, now or later.
struct Due(Instant, u64, Act);
impl PartialEq for Due {
    fn eq(&self, o: &Due) -> bool {
        (self.0, self.1) == (o.0, o.1)
    }
}
impl Eq for Due {}
impl PartialOrd for Due {
    fn partial_cmp(&self, o: &Due) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Due {
    fn cmp(&self, o: &Due) -> std::cmp::Ordering {
        (o.0, o.1).cmp(&(self.0, self.1)) // the earliest on top
    }
}
#[derive(Clone)]
pub(crate) struct Post(Sender<(Instant, Act)>);
impl Post {
    pub fn new() -> (Post, Receiver<(Instant, Act)>) {
        let (a, b) = channel();
        (Post(a), b)
    }
    pub fn now(&self, f: impl FnOnce(&mut Core) + Send + 'static) {
        self.after(Duration::ZERO, f);
    }
    /// The program closed meanwhile: nothing.
    pub fn after(&self, d: Duration, f: impl FnOnce(&mut Core) + Send + 'static) {
        let _ = self.0.send((Instant::now() + d, Box::new(f)));
    }
}

/// Sent once the lock is let go.
pub(crate) enum Out {
    Tell(Event),
    /// anything that may wait or call back
    Do(Box<dyn FnOnce() + Send>),
}
#[derive(Default)]
struct Outbox {
    waiting: VecDeque<Out>,
    busy: bool,
    /// said before anybody listened
    early: VecDeque<Out>,
}
pub(crate) type Heard = Arc<dyn Fn(Event) + Send + Sync>;
pub(crate) struct Shared {
    core: Mutex<Core>,
    view: Mutex<Arc<View>>,
    out: Mutex<Outbox>,
    heard: Mutex<Vec<Heard>>,
}
impl Shared {
    pub fn new(core: Core, inbox: Receiver<(Instant, Act)>) -> Arc<Shared> {
        let s = Arc::new(Shared { core: Mutex::new(core), view: Mutex::default(), out: Mutex::default(), heard: Mutex::default() });
        let weak = Arc::downgrade(&s);
        std::thread::Builder::new().name("station".into()).spawn(move || pump(weak, inbox)).expect("a thread can be started");
        s
    }
    /// Only looked at: nothing follows from it.
    pub fn read<R>(&self, f: impl FnOnce(&Core) -> R) -> R {
        f(&held(&self.core))
    }
    /// A command: what it set off is carried out, the view brought up to date,
    /// and then everybody told.
    pub fn with<R>(&self, f: impl FnOnce(&mut Core) -> R) -> R {
        let mut c = held(&self.core);
        let r = f(&mut c);
        c.react();
        let view = c.look();
        {
            let mut v = held(&self.view);
            if **v != view {
                *v = Arc::new(view);
                c.out.push(Out::Tell(Event::Changed(v.clone())));
            }
        }
        held(&self.out).waiting.extend(c.out.drain(..));
        drop(c);
        self.deliver();
        r
    }
    pub fn view(&self) -> Arc<View> {
        held(&self.view).clone()
    }
    pub fn listen(&self, f: Heard) {
        {
            let mut o = held(&self.out);
            held(&self.heard).push(f);
            let mut all = std::mem::take(&mut o.early);
            all.append(&mut o.waiting);
            o.waiting = all;
        }
        self.deliver();
    }
    /// One at a time: a listener's own commands are told about after it.
    fn deliver(&self) {
        if std::mem::replace(&mut held(&self.out).busy, true) {
            return;
        }
        loop {
            let next = {
                let mut o = held(&self.out);
                let mut n = o.waiting.pop_front();
                if held(&self.heard).is_empty() {
                    // `view` tells a listener that comes later what changed
                    while let Some(Out::Tell(e)) = n {
                        if !matches!(e, Event::Changed(_)) && o.early.len() < 100 {
                            o.early.push_back(Out::Tell(e));
                        }
                        n = o.waiting.pop_front();
                    }
                }
                o.busy = n.is_some();
                n
            };
            match next {
                None => return,
                Some(Out::Do(f)) => guarded("a call", f),
                Some(Out::Tell(e)) => {
                    let all = held(&self.heard).clone();
                    for f in all {
                        guarded("a window", || f(e.clone()));
                    }
                }
            }
        }
    }
}
/// A panic is written down and ends neither the thread nor the program.
pub(crate) fn guarded(who: &str, f: impl FnOnce()) {
    if let Err(e) = catch_unwind(AssertUnwindSafe(f)) {
        eprintln!("[station] {who} stopped: {}", panic_text(&*e));
    }
}
pub(crate) fn panic_text(e: &(dyn std::any::Any + Send)) -> String {
    e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default()
}
fn pump(shared: Weak<Shared>, inbox: Receiver<(Instant, Act)>) {
    let (mut due, mut n) = (BinaryHeap::<Due>::new(), 0);
    loop {
        let wait = due.peek().map_or(Duration::from_secs(1), |d| d.0.saturating_duration_since(Instant::now()));
        match inbox.recv_timeout(wait) {
            Ok((at, act)) => {
                n += 1;
                due.push(Due(at, n, act));
                continue; // everything already said is put in order first
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return,
        }
        let Some(s) = shared.upgrade() else { return };
        if due.peek().is_some_and(|d| d.0 <= Instant::now()) {
            let act = due.pop().expect("just seen").2;
            guarded("a step", || s.with(act));
        }
    }
}
