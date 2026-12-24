//! The light, the barcode scanner and the Windows Firewall rule.
//!
//! Every time and every serial port comes from outside (`clock`, `port`), so
//! tests neither wait nor need a device: see `fake`. Callbacks come from any
//! thread, never with a lock held.
pub mod clock;
pub mod fake;
pub mod firewall;
pub mod level;
pub mod light;
pub mod port;
pub mod reader;
pub mod scanner;

pub use clock::{Clock, FakeClock, Flag, RealClock};
pub use light::{level_now, Env, Light, LightController, LightError, LightEvent};
pub use port::{list_ports, open_serial, Opener, Port, PortSettings};
pub use reader::{AutoReader, Found, Lines, SameBoard, ScanEvent, State};
pub use scanner::{AutoScanner, SerialScanner};

use std::sync::{Mutex, MutexGuard};

/// The lock, also after another thread panicked while it held it.
pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}
/// A callback of the window's: its panic stops neither the light nor the reader.
pub(crate) fn guarded(f: impl FnOnce()) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
}
