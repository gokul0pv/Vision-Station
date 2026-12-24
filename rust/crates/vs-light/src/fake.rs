//! Devices for tests, here and in the programs built on this crate.
use crate::light::frame;
use crate::lock;
use crate::port::{Opener, Port};
use crate::{Clock, FakeClock};
use std::collections::BTreeMap;
use std::io;
use std::sync::{Arc, Mutex};

/// A light controller as measured on the DCS2: '$' for a setting, '&' for a bad
/// frame, the frame with the value for a read; on and off keep the brightness.
#[derive(Default)]
pub struct Controller {
    /// channel -> on, brightness
    pub channels: BTreeMap<i64, (bool, i64)>,
    pub sent: Vec<String>,
    /// answers nothing
    pub dead: bool,
    pub opened: usize,
    out: Vec<u8>,
}
pub type SharedController = Arc<Mutex<Controller>>;
pub fn controller(channels: i64, level: i64) -> SharedController {
    Arc::new(Mutex::new(Controller { channels: (1..=channels).map(|c| (c, (true, level))).collect(), ..Default::default() }))
}
impl Controller {
    fn answer(&mut self, data: &[u8]) {
        let f = String::from_utf8_lossy(data).into_owned();
        self.sent.push(f.clone());
        let part = |a: usize, b: usize, radix| f.get(a..b).and_then(|t| i64::from_str_radix(t, radix).ok());
        let (cmd, ch, v) = (f.chars().nth(1).unwrap_or('?'), part(2, 3, 10).unwrap_or(-1), part(3, 6, 16).unwrap_or(-1));
        let good = frame(cmd, ch, v) == f;
        let said = match (self.channels.get_mut(&ch).filter(|_| good), cmd) {
            (Some(c), '1' | '2') => {
                c.0 = cmd == '1';
                "$".into()
            }
            (Some(c), '3') => {
                c.1 = v;
                "$".into()
            }
            (Some(c), '4') => frame('4', ch, c.1),
            _ => "&".into(),
        };
        self.out.extend(said.into_bytes());
    }
}
struct OnController(SharedController);
impl Port for OnController {
    fn write(&mut self, data: &[u8]) -> io::Result<()> {
        let mut c = lock(&self.0);
        if !c.dead {
            c.answer(data);
        }
        Ok(())
    }
    fn read(&mut self, n: usize) -> io::Result<Vec<u8>> {
        let mut c = lock(&self.0);
        let n = n.min(c.out.len());
        Ok(c.out.drain(..n).collect())
    }
    fn reset_input(&mut self) -> io::Result<()> {
        lock(&self.0).out.clear();
        Ok(())
    }
}
/// Opens that controller at `port`, nothing at any other.
pub fn light_opener(port: &str, dev: &SharedController) -> Opener {
    let (port, dev) = (port.to_string(), dev.clone());
    Arc::new(move |s| {
        if s.name != port {
            return Err(format!("could not open port '{}'", s.name));
        }
        lock(&dev).opened += 1;
        Ok(Box::new(OnController(dev.clone())) as Box<dyn Port>)
    })
}

/// A Keyence SR: LON reads the code of the board under it, LOFF with nothing
/// read answers ERROR.
#[derive(Default)]
pub struct Barcodes {
    /// the code under the reader
    pub board: Option<String>,
    pub dead: bool,
    /// triggers so far
    pub lons: usize,
    out: Vec<u8>,
    reading: bool,
}
pub type SharedBarcodes = Arc<Mutex<Barcodes>>;
impl Barcodes {
    /// A hand scanner's button pressed: these bytes come in.
    pub fn send(&mut self, bytes: &[u8]) {
        self.out.extend_from_slice(bytes);
    }
}
struct OnBarcodes {
    dev: SharedBarcodes,
    clock: Arc<dyn Clock>,
    wait: f64,
    /// opened at the speed the reader is set to
    fits: bool,
}
impl Port for OnBarcodes {
    fn write(&mut self, data: &[u8]) -> io::Result<()> {
        let mut d = lock(&self.dev);
        if !self.fits || d.dead {
        } else if data == b"LON\r" {
            d.lons += 1;
            d.reading = d.board.is_none();
            if let Some(b) = d.board.clone() {
                d.send(format!("{b}\r").as_bytes());
            }
        } else if data == b"LOFF\r" && std::mem::take(&mut d.reading) {
            d.send(b"ERROR\r");
        }
        Ok(())
    }
    fn read(&mut self, n: usize) -> io::Result<Vec<u8>> {
        let take = |d: &mut Barcodes| {
            let n = n.min(d.out.len());
            d.out.drain(..n).collect::<Vec<u8>>()
        };
        if self.fits {
            let got = take(&mut lock(&self.dev));
            if !got.is_empty() {
                return Ok(got);
            }
        }
        self.clock.sleep(self.wait);
        Ok(if self.fits { take(&mut lock(&self.dev)) } else { vec![] })
    }
    fn reset_input(&mut self) -> io::Result<()> {
        lock(&self.dev).out.clear();
        Ok(())
    }
}
/// Opens every port of `ports`; the reader answers on the one at that speed.
pub fn reader_opener(ports: &[&str], at: (&str, i64, &str), dev: &SharedBarcodes, clock: Arc<dyn Clock>) -> Opener {
    let ports: Vec<String> = ports.iter().map(|p| p.to_string()).collect();
    let (port, baud, parity) = (at.0.to_string(), at.1, at.2.to_string());
    let dev = dev.clone();
    Arc::new(move |s| {
        if !ports.contains(&s.name) {
            return Err(format!("could not open port '{}'", s.name));
        }
        let fits = (s.name.as_str(), s.baud, s.parity.as_str()) == (&port, baud, &parity);
        Ok(Box::new(OnBarcodes { dev: dev.clone(), clock: clock.clone(), wait: s.read_s, fits }) as Box<dyn Port>)
    })
}

/// A port that plays back what another program's port did: every call has to be
/// the next one recorded, at the same moment. `(time, call, answer, seconds)`,
/// where the answer is None for a call that failed.
pub struct Tape {
    pub calls: Mutex<std::collections::VecDeque<Call>>,
    pub clock: Arc<FakeClock>,
    /// what is due runs while a read waits (a reader's thread), or only after
    pub runs: bool,
    /// what did not agree, the first
    pub wrong: Mutex<Option<String>>,
}
#[derive(Debug, Clone)]
pub struct Call {
    pub at: f64,
    pub what: String,
    /// the bytes read, or the error
    pub answer: Result<Vec<u8>, String>,
    pub seconds: f64,
}
impl Tape {
    fn next(&self, what: &str) -> Result<Vec<u8>, String> {
        let now = self.clock.now();
        let c = lock(&self.calls).pop_front();
        let Some(c) = c.filter(|c| c.what == what && (c.at - now).abs() < 1e-6) else {
            lock(&self.wrong).get_or_insert_with(|| format!("{what} at {now:.4}, not the call recorded"));
            // a loop that went astray still has to end
            self.clock.sleep(0.05);
            return Err("not on the tape".into());
        };
        if self.runs {
            self.clock.sleep(c.seconds);
        } else {
            self.clock.bump(c.seconds);
        }
        c.answer
    }
}
struct OnTape(Arc<Tape>);
impl Port for OnTape {
    fn write(&mut self, data: &[u8]) -> io::Result<()> {
        self.0.next(&format!("write {}", data.escape_ascii())).map(drop).map_err(io::Error::other)
    }
    fn read(&mut self, n: usize) -> io::Result<Vec<u8>> {
        self.0.next(&format!("read {n}")).map_err(io::Error::other)
    }
    fn reset_input(&mut self) -> io::Result<()> {
        self.0.next("reset").map(drop).map_err(io::Error::other)
    }
}
impl Drop for OnTape {
    fn drop(&mut self) {
        let _ = self.0.next("close");
    }
}
pub fn tape_opener(tape: &Arc<Tape>) -> Opener {
    let tape = tape.clone();
    Arc::new(move |s| {
        tape.next(&format!("open {} {} {} {} {}", s.name, s.baud, s.parity, s.read_s, s.write_s))?;
        Ok(Box::new(OnTape(tape.clone())) as Box<dyn Port>)
    })
}
