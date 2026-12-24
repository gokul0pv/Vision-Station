//! Serial ports, behaving as pyserial's do: a read gives what came within the
//! port's time, a write that cannot go out ends with "Write timeout".
use std::io::{self, ErrorKind, Read, Write};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// An open port; dropped, it is closed.
pub trait Port: Send {
    fn write(&mut self, data: &[u8]) -> io::Result<()>;
    /// Up to `n` bytes: returns when they are all there or the port's time is over.
    fn read(&mut self, n: usize) -> io::Result<Vec<u8>>;
    /// What came and was not read is dropped.
    fn reset_input(&mut self) -> io::Result<()>;
}
/// 8 data bits and 1 stop bit always.
#[derive(Debug, Clone, PartialEq)]
pub struct PortSettings {
    pub name: String,
    pub baud: i64,
    /// "E", "N" or "O"
    pub parity: String,
    pub read_s: f64,
    pub write_s: f64,
}
/// Opens a port, or says why not.
pub type Opener = Arc<dyn Fn(&PortSettings) -> Result<Box<dyn Port>, String> + Send + Sync>;

struct Real {
    p: Box<dyn serialport::SerialPort>,
    read: Duration,
    write: Duration,
}
fn late() -> io::Error {
    io::Error::new(ErrorKind::TimedOut, "Write timeout")
}
impl Port for Real {
    fn write(&mut self, data: &[u8]) -> io::Result<()> {
        self.p.set_timeout(self.write)?;
        let mut left = data;
        while !left.is_empty() {
            match self.p.write(left) {
                // Windows calls a write out of time a success of 0 bytes
                Ok(0) => return Err(late()),
                Ok(n) => left = &left[n..],
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) if e.kind() == ErrorKind::TimedOut => return Err(late()),
                Err(e) => return Err(e),
            }
        }
        // no flush: it waits without a limit when an adapter is stuck
        Ok(())
    }
    fn read(&mut self, n: usize) -> io::Result<Vec<u8>> {
        let end = Instant::now() + self.read;
        let (mut out, mut buf) = (vec![], vec![0; n]);
        while out.len() < n {
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break;
            }
            self.p.set_timeout(left.max(Duration::from_millis(1)))?;
            match self.p.read(&mut buf[..n - out.len()]) {
                Ok(0) => return Err(io::Error::new(ErrorKind::UnexpectedEof, "the port gives no data any more (device disconnected?)")),
                Ok(k) => out.extend_from_slice(&buf[..k]),
                Err(e) if matches!(e.kind(), ErrorKind::TimedOut | ErrorKind::Interrupted | ErrorKind::WouldBlock) => {}
                Err(e) => return Err(e),
            }
        }
        Ok(out)
    }
    fn reset_input(&mut self) -> io::Result<()> {
        Ok(self.p.clear(serialport::ClearBuffer::Input)?)
    }
}

/// The real thing. RTS and DTR are switched on, as pyserial does: some
/// adapters and readers send nothing without them.
pub fn open_serial(s: &PortSettings) -> Result<Box<dyn Port>, String> {
    use serialport::{ClearBuffer, DataBits, FlowControl, Parity, StopBits};
    let baud = u32::try_from(s.baud).map_err(|_| format!("Not a valid baudrate: {}", s.baud))?;
    let parity = match s.parity.as_str() {
        "E" => Parity::Even,
        "O" => Parity::Odd,
        "N" => Parity::None,
        p => return Err(format!("Not a valid parity: '{p}'")),
    };
    let secs = Duration::from_secs_f64;
    let mut p = serialport::new(&s.name, baud).data_bits(DataBits::Eight).parity(parity).stop_bits(StopBits::One)
        .flow_control(FlowControl::None).dtr_on_open(true).timeout(secs(s.read_s)).open().map_err(|e| e.to_string())?;
    let _ = p.write_request_to_send(true);
    let _ = p.clear(ClearBuffer::All);
    Ok(Box::new(Real { p, read: secs(s.read_s), write: secs(s.write_s) }))
}
pub fn real_opener() -> Opener {
    Arc::new(open_serial)
}

/// (port, description) of this PC's serial ports, COM2 before COM10.
pub fn list_ports() -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = serialport::available_ports().unwrap_or_default().into_iter()
        // a Mac shows each port twice; pyserial gives the one for calling out
        .filter(|p| !p.port_name.starts_with("/dev/tty.") || !cfg!(target_os = "macos"))
        .map(|p| {
            let about = match p.port_type {
                serialport::SerialPortType::UsbPort(u) => u.product.unwrap_or_default(),
                _ => String::new(),
            };
            (p.port_name, about)
        }).collect();
    out.sort_by_cached_key(|p| port_order(&p.0));
    out
}
pub fn port_order(name: &str) -> (u128, String) {
    let digits: String = name.chars().filter(char::is_ascii_digit).collect();
    (if digits.is_empty() { 0 } else { digits.parse().unwrap_or(u128::MAX) }, name.into())
}
