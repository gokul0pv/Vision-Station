//! What the user sets for a camera.
use serde_json::{json, Map, Value};

/// The part of the sensor that is used.
#[derive(Debug, Clone, PartialEq)]
pub enum Roi {
    /// The whole sensor.
    Full,
    /// x, y, width, height
    Box([i64; 4]),
}

/// Plain data the window edits and the camera applies, in the units an
/// operator thinks in (ms, the camera's own gain unit). 0, "" or None for an
/// optional setting means "leave the camera's own value".
#[derive(Debug, Clone, PartialEq)]
pub struct CameraSettings {
    /// "" = the first camera found; an IP address, a serial number or a name
    pub address: String,
    pub auto_exposure: bool,
    pub exposure_ms: f64,
    pub auto_gain: bool,
    /// In the camera's own unit (dB or raw).
    pub gain_db: f64,
    pub auto_white_balance: bool,
    /// "auto" or a format the camera lists
    pub pixel_format: String,
    /// 1.0 = off (linear)
    pub gamma: Option<f64>,
    pub black_level: Option<f64>,
    /// Frames per second at most; 0 = as fast as possible.
    pub frame_rate: f64,
    /// "free" (continuous) or "hardware"
    pub trigger: String,
    pub trigger_source: String,
    pub trigger_edge: String,
    pub trigger_delay_us: f64,
    pub roi: Option<Roi>,
    pub reverse_x: bool,
    pub reverse_y: bool,
    /// Clockwise, in degrees. A sensor that can does an exact half turn itself.
    pub rotation: f64,
    /// GigE packet size in bytes
    pub packet_size: i64,
    /// GigE delay between packets, in ticks
    pub inter_packet_delay: Option<i64>,
    /// GigE heartbeat (3000 unless changed)
    pub heartbeat_ms: i64,
    /// Every colour at gain 1, held: for a job that works in black and white
    /// from one colour.
    pub neutral_balance: bool,
    /// The colour gains, set every time the camera opens: left to the camera,
    /// a balance done once on a green board stayed in it and every picture
    /// was pink.
    pub balance_red: f64,
    pub balance_blue: f64,
}

impl Default for CameraSettings {
    fn default() -> Self {
        CameraSettings {
            address: String::new(), auto_exposure: false, exposure_ms: 10.0, auto_gain: false, gain_db: 0.0,
            auto_white_balance: true, pixel_format: "auto".into(), gamma: None, black_level: None, frame_rate: 0.0,
            trigger: "free".into(), trigger_source: "Line1".into(), trigger_edge: "RisingEdge".into(),
            trigger_delay_us: 0.0, roi: None, reverse_x: false, reverse_y: false, rotation: 0.0, packet_size: 0,
            inter_packet_delay: Some(0), heartbeat_ms: 0, neutral_balance: false, balance_red: 0.0, balance_blue: 0.0,
        }
    }
}

fn number(v: &Value) -> Option<f64> {
    v.as_f64().or(v.as_bool().map(|b| b as i64 as f64))
}

impl CameraSettings {
    /// Unknown keys are skipped. So is a value of the wrong kind: its setting
    /// keeps the default.
    pub fn from_dict(d: &Map<String, Value>) -> Self {
        let mut s = CameraSettings::default();
        for (k, v) in d {
            s.put(k, v);
        }
        s
    }
    fn put(&mut self, k: &str, v: &Value) {
        // null is 0, "" or false, as it is for Python's `x or 0`
        let text = |to: &mut String| match v {
            Value::String(t) => t.clone_into(to),
            Value::Null => to.clear(),
            _ => {}
        };
        let num = |to: &mut f64| *to = if v.is_null() { 0.0 } else { number(v).unwrap_or(*to) };
        let int = |to: &mut i64| *to = if v.is_null() { 0 } else { number(v).map_or(*to, |n| n as i64) };
        let yes = |to: &mut bool| *to = if v.is_null() { false } else { number(v).map_or(*to, |n| n != 0.0) };
        match k {
            "address" => text(&mut self.address),
            "auto_exposure" => yes(&mut self.auto_exposure),
            "exposure_ms" => self.exposure_ms = number(v).unwrap_or(self.exposure_ms),
            "auto_gain" => yes(&mut self.auto_gain),
            "gain_db" => num(&mut self.gain_db),
            "auto_white_balance" => yes(&mut self.auto_white_balance),
            "pixel_format" => text(&mut self.pixel_format),
            "gamma" => self.gamma = number(v),
            "black_level" => self.black_level = number(v),
            "frame_rate" => num(&mut self.frame_rate),
            "trigger" => text(&mut self.trigger),
            "trigger_source" => text(&mut self.trigger_source),
            "trigger_edge" => text(&mut self.trigger_edge),
            "trigger_delay_us" => num(&mut self.trigger_delay_us),
            "roi" => {
                self.roi = match v {
                    Value::String(t) if t == "full" => Some(Roi::Full),
                    Value::Array(a) => a.iter().map(|x| number(x).map(|n| n as i64)).collect::<Option<Vec<_>>>()
                        .and_then(|a| a.try_into().ok()).map(Roi::Box),
                    _ => None,
                }
            }
            "reverse_x" => yes(&mut self.reverse_x),
            "reverse_y" => yes(&mut self.reverse_y),
            "rotation" => num(&mut self.rotation),
            "packet_size" => int(&mut self.packet_size),
            "inter_packet_delay" => self.inter_packet_delay = number(v).map(|n| n as i64),
            "heartbeat_ms" => int(&mut self.heartbeat_ms),
            "neutral_balance" => yes(&mut self.neutral_balance),
            "balance_red" => num(&mut self.balance_red),
            "balance_blue" => num(&mut self.balance_blue),
            _ => {}
        }
    }
    /// Python's keys, in its order.
    pub fn to_dict(&self) -> Map<String, Value> {
        let roi = match &self.roi {
            None => Value::Null,
            Some(Roi::Full) => json!("full"),
            Some(Roi::Box(b)) => json!(b),
        };
        let v = json!({
            "address": self.address, "auto_exposure": self.auto_exposure, "exposure_ms": self.exposure_ms,
            "auto_gain": self.auto_gain, "gain_db": self.gain_db, "auto_white_balance": self.auto_white_balance,
            "pixel_format": self.pixel_format, "gamma": self.gamma, "black_level": self.black_level,
            "frame_rate": self.frame_rate, "trigger": self.trigger, "trigger_source": self.trigger_source,
            "trigger_edge": self.trigger_edge, "trigger_delay_us": self.trigger_delay_us, "roi": roi,
            "reverse_x": self.reverse_x, "reverse_y": self.reverse_y, "rotation": self.rotation,
            "packet_size": self.packet_size, "inter_packet_delay": self.inter_packet_delay,
            "heartbeat_ms": self.heartbeat_ms, "neutral_balance": self.neutral_balance,
            "balance_red": self.balance_red, "balance_blue": self.balance_blue,
        });
        v.as_object().cloned().unwrap_or_default()
    }
    pub(crate) fn turn(&self) -> f64 {
        self.rotation.rem_euclid(360.0)
    }
    /// Changes when a setting did that the camera only takes while it is not
    /// grabbing: acquisition is then stopped and started again.
    pub fn structural_key(&self) -> String {
        // only an exact half turn changes the sensor's mirror nodes
        format!("{:?}", (&self.address, &self.pixel_format, &self.roi, self.reverse_x, self.reverse_y, self.packet_size,
            &self.trigger, &self.trigger_source, &self.trigger_edge, self.heartbeat_ms, self.turn() == 180.0))
    }
}

/// Four numbers up to 255 with dots between them.
pub fn is_ip(text: &str) -> bool {
    let p: Vec<&str> = text.trim().split('.').collect();
    p.len() == 4 && p.iter().all(|g| (1..=3).contains(&g.len()) && g.bytes().all(|b| b.is_ascii_digit()) && g.parse::<u32>().is_ok_and(|n| n <= 255))
}
