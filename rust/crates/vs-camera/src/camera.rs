//! One Basler camera, set up in the units and under the names it has. Used by
//! one thread at a time: a window holds a `CameraThread` instead.
use crate::device::{create, first_line, Said};
use crate::{rotate_frame, Backend, CameraError, CameraSettings, Device, Grab, Nodes, Result, Roi, Value};
use serde_json::{json, Map, Value as Json};
use std::sync::Arc;
use vs_cv::Mat;

/// How long a refused open is tried again. A connection left by a program that
/// ended without closing is dropped by the camera after its heartbeat, 3 s
/// unless changed.
const OPEN_RETRY_S: f64 = 6.0;
const EXPOSURE: [&str; 2] = ["ExposureTime", "ExposureTimeAbs"];
const GAIN: [&str; 3] = ["Gain", "GainAbs", "GainRaw"];
const RATIO: [&str; 2] = ["BalanceRatioAbs", "BalanceRatio"];
const COLOURS: [&str; 3] = ["Red", "Green", "Blue"];

/// What the camera's gain is counted in, and its limits.
#[derive(Debug, Clone, PartialEq)]
pub struct GainUnit {
    /// "dB", or "raw" for the whole numbers of older GigE cameras
    pub unit: &'static str,
    pub min: Value,
    pub max: Value,
}

pub struct PylonCamera {
    index: usize,
    address: String,
    backend: Arc<dyn Backend>,
    cam: Option<Box<dyn Device>>,
    info: Map<String, Json>,
    is_gige: bool,
    pub(crate) last_grab_error: Option<String>,
    pub(crate) software_angle: f64,
}

/// Python's `max(a, b)` and `min(a, b)`: the first of two equals.
fn larger(a: Value, b: Value) -> Said<Value> {
    Ok(if b.number()? > a.number()? { b } else { a })
}
fn smaller(a: Value, b: Value) -> Said<Value> {
    Ok(if b.number()? < a.number()? { b } else { a })
}
fn held(v: f64, lo: &Value, hi: &Value) -> Said<f64> {
    let (lo, hi) = (lo.number()?, hi.number()?);
    let v = if lo > v { lo } else { v };
    Ok(if hi < v { hi } else { v })
}
fn dotted(v: i64) -> String {
    [24, 16, 8, 0].map(|s| ((v >> s) & 255).to_string()).join(".")
}
fn packed(t: &str) -> Result<i64> {
    let a: Vec<i64> = t.split('.').map(|x| x.trim().parse()).collect::<std::result::Result<_, _>>()
        .map_err(|_| CameraError(format!("{t} is not an IP address")))?;
    match a[..] {
        [a, b, c, d, ..] => Ok(a << 24 | b << 16 | c << 8 | d),
        _ => Err(CameraError(format!("{t} is not an IP address"))),
    }
}

impl PylonCamera {
    /// Not opened yet. "" = the camera with this number among those found.
    pub fn new(backend: Arc<dyn Backend>, index: usize, address: &str) -> Self {
        PylonCamera { index, address: address.into(), backend, cam: None, info: Map::new(), is_gige: false, last_grab_error: None, software_angle: 0.0 }
    }
    pub fn open(&mut self) -> Result<Map<String, Json>> {
        self.open_unless(&|| false)
    }
    /// `stop`: give up waiting for a camera that is held.
    pub(crate) fn open_unless(&mut self, stop: &dyn Fn() -> bool) -> Result<Map<String, Json>> {
        let clock = self.backend.clock();
        let deadline = clock.now() + OPEN_RETRY_S;
        let mut cam = loop {
            let mut cam = create(&*self.backend, &self.address, self.index)?;
            let Err(e) = cam.open() else { break cam };
            let msg = first_line(&e).to_string();
            let low = msg.to_lowercase();
            let busy = ["controlled by another", "exclusive", "access denied", "not accessible", "in use"].iter().any(|k| low.contains(k));
            cam.destroy();
            drop(cam);
            if busy && clock.now() < deadline && !stop() {
                clock.sleep(0.5);
                continue;
            }
            let name = if self.address.is_empty() { format!("camera {}", self.index) } else { self.address.clone() };
            if !busy {
                return Err(CameraError(format!("The camera ({name}) would not open: {msg}")));
            }
            let holders = self.backend.holders();
            let who = if holders.is_empty() {
                " - Pylon Viewer, another copy of this application, or another PC on the camera network".into()
            } else {
                format!(": {}", holders.join(", "))
            };
            return Err(CameraError(format!("The camera ({name}) is held by another connection{who}. Close it and press Retry. If nothing else is open, the camera keeps a connection from a program that ended abruptly for a few seconds - wait and retry. ({msg})")));
        };
        let d = cam.info();
        let info = json!({"vendor": d.vendor, "model": d.model, "serial": d.serial, "address": self.address});
        self.info = info.as_object().cloned().unwrap_or_default();
        self.is_gige = d.class.to_lowercase().contains("gige");
        self.last_grab_error = None;
        if let Err(e) = lean_pixel_format(&mut *cam, &*self.backend) {
            self.backend.log(&format!("pixel format left as it was: {e}"));
        }
        self.cam = Some(cam);
        Ok(self.info.clone())
    }
    /// vendor, model, serial, address
    pub fn info(&self) -> &Map<String, Json> {
        &self.info
    }
    pub fn is_gige(&self) -> bool {
        self.is_gige
    }
    pub fn is_open(&self) -> bool {
        self.cam.is_some()
    }
    /// Why the last frame was thrown away; None after a good one.
    pub fn last_grab_error(&self) -> Option<&str> {
        self.last_grab_error.as_deref()
    }

    // -- the names other camera families use --------------------------------
    /// The first of `names` this camera has and can write (or read).
    fn node(&self, names: &[&'static str], writable: bool) -> Option<&'static str> {
        let cam = self.cam.as_ref()?;
        names.iter().copied().find(|n| {
            cam.has(Nodes::Camera, n) && if writable { cam.writable(Nodes::Camera, n) } else { cam.readable(Nodes::Camera, n) }
        })
    }
    fn dev(&self) -> Said<&dyn Device> {
        self.cam.as_deref().ok_or_else(|| "the camera is closed".into())
    }
    fn get(&self, n: &str) -> Said<Value> {
        self.dev()?.get(Nodes::Camera, n)
    }
    fn limits(&self, n: &str) -> Said<(Value, Value)> {
        let d = self.dev()?;
        Ok((d.min(Nodes::Camera, n)?, d.max(Nodes::Camera, n)?))
    }
    fn set(&mut self, n: &str, v: impl Into<Value>) -> Said<()> {
        self.cam.as_mut().ok_or("the camera is closed")?.set(Nodes::Camera, n, v.into())
    }
    fn options(&self, n: &str) -> Vec<String> {
        self.cam.as_ref().map_or(vec![], |c| c.options(Nodes::Camera, n))
    }
    /// `whole`: None = as the setting itself is counted
    fn set_number(&mut self, names: &[&'static str], value: f64, whole: Option<bool>) -> Said<()> {
        let Some(n) = self.node(names, true) else { return Ok(()) };
        let (lo, hi) = self.limits(n)?;
        let v = held(value, &lo, &hi)?;
        let whole = match whole {
            Some(w) => w,
            None => matches!(self.get(n)?, Value::Int(_)),
        };
        if !whole {
            return self.set(n, v);
        }
        let mut v = v.round_ties_even() as i64;
        let step = self.dev()?.step(Nodes::Camera, n).unwrap_or(1);
        if step > 1 && v < hi.whole()? { // the maximum is always allowed
            let lo = lo.whole()?;
            v = lo + (v - lo).div_euclid(step) * step;
        }
        self.set(n, v)
    }
    fn set_enum(&mut self, names: &[&'static str], value: &str) -> Said<bool> {
        let Some(n) = self.node(names, true) else { return Ok(false) };
        let o = self.options(n);
        if !o.is_empty() && !o.iter().any(|x| x == value) {
            return Ok(false);
        }
        self.set(n, value).map(|_| true)
    }
    fn set_bool(&mut self, names: &[&'static str], value: bool) -> Said<bool> {
        let Some(n) = self.node(names, true) else { return Ok(false) };
        self.set(n, value).map(|_| true)
    }

    // -- applying settings ----------------------------------------------------
    /// Every setting, each on its own, so that one the camera lacks does not
    /// stop the rest. Not `structural`: without those that need acquisition
    /// stopped (`CameraSettings::structural_key`).
    pub fn apply_settings(&mut self, s: &CameraSettings, structural: bool) {
        if !self.cam.as_ref().is_some_and(|c| c.is_open()) {
            return;
        }
        type Step = (&'static str, fn(&mut PylonCamera, &CameraSettings) -> Said<()>);
        let mut steps: Vec<Step> = vec![];
        if structural {
            steps.extend::<[Step; 6]>([("heartbeat", Self::heartbeat), ("pixel format", Self::pixel_format), ("mirror", Self::reverse),
                ("region", Self::roi), ("packet size", Self::packet_size), ("trigger", Self::trigger)]);
        } else if s.turn() != 180.0 {
            self.software_angle = s.turn();
        }
        steps.extend::<[Step; 7]>([("exposure", Self::exposure), ("gain", Self::gain), ("white balance", Self::white_balance), ("gamma", Self::gamma),
            ("black level", Self::black_level), ("frame rate", Self::frame_rate), ("inter-packet delay", Self::packet_delay)]);
        for (what, f) in steps {
            if let Err(e) = f(self, s) {
                self.backend.log(&format!("{what} not applied: {e}"));
            }
        }
    }
    fn automatic(&mut self, node: &'static str, on: bool) -> Said<()> {
        match self.node(&[node], true) {
            Some(n) => self.set(n, if on { "Continuous" } else { "Off" }),
            None => Ok(()),
        }
    }
    fn exposure(&mut self, s: &CameraSettings) -> Said<()> {
        self.automatic("ExposureAuto", s.auto_exposure)?;
        if s.auto_exposure {
            return Ok(());
        }
        let n = self.node(&EXPOSURE, true).ok_or("no writable exposure node on this camera")?;
        let (lo, hi) = self.limits(n)?;
        self.set(n, smaller(larger(Value::Float(s.exposure_ms * 1000.0), lo)?, hi)?) // ms -> us
    }
    /// `Gain` and `GainAbs` are in decibels, `GainRaw` in whole units of the
    /// sensor, often 0-512: 3 dB written there is no gain at all.
    fn gain(&mut self, s: &CameraSettings) -> Said<()> {
        self.automatic("GainAuto", s.auto_gain)?;
        if s.auto_gain {
            return Ok(());
        }
        let n = self.node(&GAIN, true).ok_or("no writable gain node on this camera")?;
        let (lo, hi) = self.limits(n)?;
        let v = held(s.gain_db, &lo, &hi)?;
        if n == "GainRaw" { self.set(n, v.round_ties_even() as i64) } else { self.set(n, v) }
    }
    /// The gain's unit on this camera; None when it has no gain to set.
    pub fn gain_unit(&self) -> Result<Option<GainUnit>> {
        let Some(n) = self.node(&GAIN, true) else { return Ok(None) };
        let (min, max) = self.limits(n).map_err(CameraError)?;
        Ok(Some(GainUnit { unit: if n == "GainRaw" { "raw" } else { "dB" }, min, max }))
    }
    fn white_balance(&mut self, s: &CameraSettings) -> Said<()> {
        if s.neutral_balance {
            self.set_neutral_balance().map_err(|e| e.0)?;
        } else if s.balance_red > 0.0 && s.balance_blue > 0.0 && !s.auto_white_balance {
            // every time: whatever the camera was left with is replaced
            self.set_balance_ratios(s.balance_red, s.balance_blue, 1.0).map_err(|e| e.0)?;
        } else {
            self.automatic("BalanceWhiteAuto", s.auto_white_balance)?;
        }
        Ok(())
    }
    /// The selector and the gain it selects.
    fn ratio_nodes(&self) -> Option<(&'static str, &'static str)> {
        Some((self.node(&["BalanceRatioSelector"], true)?, self.node(&RATIO, true)?))
    }
    fn set_ratio(&mut self, (sel, ratio): (&'static str, &'static str), colour: &str, v: f64) -> Said<()> {
        self.set(sel, colour)?;
        let (lo, hi) = self.limits(ratio)?;
        self.set(ratio, larger(lo, smaller(hi, Value::Float(v))?)?)
    }
    /// Automatic balance off and every colour at gain 1, or the nearest the
    /// camera allows. False when it cannot.
    pub fn set_neutral_balance(&mut self) -> Result<bool> {
        self.automatic("BalanceWhiteAuto", false).map_err(CameraError)?;
        let Some(n) = self.ratio_nodes() else { return Ok(false) };
        for c in COLOURS {
            let _ = self.set_ratio(n, c, 1.0);
        }
        Ok(true)
    }
    /// The camera's own balance, which makes the whole picture's average grey.
    /// Not for boards: see `balance_on_white`.
    pub fn white_balance_once(&mut self) -> Result<bool> {
        self.set_enum(&["BalanceWhiteAuto"], "Once").map_err(CameraError)
    }
    /// The red, green and blue gains now.
    pub fn balance_ratios(&mut self) -> Result<Option<[f64; 3]>> {
        let Some((sel, ratio)) = self.ratio_nodes() else { return Ok(None) };
        let mut out = [0.0; 3];
        for (o, c) in out.iter_mut().zip(COLOURS) {
            self.set(sel, c).map_err(CameraError)?;
            *o = self.get(ratio).and_then(|v| v.number()).map_err(CameraError)?;
        }
        Ok(Some(out))
    }
    /// Fixed colour gains, automatic balance off. False when the camera cannot.
    pub fn set_balance_ratios(&mut self, red: f64, blue: f64, green: f64) -> Result<bool> {
        self.automatic("BalanceWhiteAuto", false).map_err(CameraError)?;
        let Some(n) = self.ratio_nodes() else { return Ok(false) };
        for (c, v) in COLOURS.into_iter().zip([red, green, blue]) {
            self.set_ratio(n, c, v).map_err(CameraError)?;
        }
        Ok(true)
    }
    fn pixel_format(&mut self, s: &CameraSettings) -> Said<()> {
        if !s.pixel_format.is_empty() && s.pixel_format != "auto" {
            self.set_enum(&["PixelFormat"], &s.pixel_format)?;
        }
        Ok(())
    }
    /// None leaves the camera's own: off would darken every picture against
    /// the reference pictures taken with it on.
    fn gamma(&mut self, s: &CameraSettings) -> Said<()> {
        let Some(g) = s.gamma else { return Ok(()) };
        let on = (g - 1.0).abs() > 1e-3;
        self.set_bool(&["GammaEnable"], on)?;
        if on {
            self.set_enum(&["GammaSelector"], "User")?;
            self.set_number(&["Gamma"], g, Some(false))?;
        }
        Ok(())
    }
    fn black_level(&mut self, s: &CameraSettings) -> Said<()> {
        s.black_level.map_or(Ok(()), |b| self.set_number(&["BlackLevel", "BlackLevelAbs", "BlackLevelRaw"], b, None))
    }
    fn frame_rate(&mut self, s: &CameraSettings) -> Said<()> {
        self.set_bool(&["AcquisitionFrameRateEnable"], s.frame_rate > 0.0)?;
        if s.frame_rate > 0.0 {
            self.set_number(&["AcquisitionFrameRate", "AcquisitionFrameRateAbs"], s.frame_rate, Some(false))?;
        }
        Ok(())
    }
    /// Free run, or a frame per pulse on an input line. It is the trigger that
    /// starts a frame; the others are switched off.
    fn trigger(&mut self, s: &CameraSettings) -> Said<()> {
        if let Some(sel) = self.node(&["TriggerSelector"], true) {
            let options = self.options(sel);
            for other in options.iter().filter(|o| *o != "FrameStart") {
                if self.set(sel, other.as_str()).is_ok() {
                    let _ = self.set_enum(&["TriggerMode"], "Off");
                }
            }
            if options.is_empty() || options.iter().any(|o| o == "FrameStart") {
                self.set(sel, "FrameStart")?;
            }
        }
        let or = |t: &str, d: &str| if t.is_empty() { d.to_string() } else { t.to_string() };
        let hardware = s.trigger == "hardware";
        if hardware {
            self.set_enum(&["TriggerSource"], &or(&s.trigger_source, "Line1"))?;
            self.set_enum(&["TriggerActivation"], &or(&s.trigger_edge, "RisingEdge"))?;
            self.set_number(&["TriggerDelay", "TriggerDelayAbs"], s.trigger_delay_us, Some(false))?;
        }
        self.set_enum(&["TriggerMode"], if hardware { "On" } else { "Off" }).map(|_| ())
    }
    /// Mirrors and half turn. A half turn is both mirrors, which the sensor
    /// does for free; other angles are turned frame by frame.
    fn reverse(&mut self, s: &CameraSettings) -> Said<()> {
        let half = s.turn() == 180.0;
        let x = self.set_bool(&["ReverseX"], s.reverse_x != half)?;
        let y = self.set_bool(&["ReverseY"], s.reverse_y != half)?;
        let on_sensor = half && x && y;
        if half && !on_sensor {
            // take back the mirror that did work, and turn frame by frame
            self.set_bool(&["ReverseX"], s.reverse_x)?;
            self.set_bool(&["ReverseY"], s.reverse_y)?;
        }
        self.software_angle = if on_sensor { 0.0 } else { s.turn() };
        Ok(())
    }
    /// None leaves the camera's own region: the reference pictures and boxes
    /// of the jobs are at that size, and it need not be the whole sensor. The
    /// offsets go to 0 first, so that the new size is always allowed.
    fn roi(&mut self, s: &CameraSettings) -> Said<()> {
        let Some(roi) = &s.roi else { return Ok(()) };
        self.set_number(&["OffsetX"], 0.0, None)?;
        self.set_number(&["OffsetY"], 0.0, None)?;
        let [x, y, w, h] = match roi {
            Roi::Full => [0, 0, self.max_of(&["WidthMax", "Width"]).unwrap_or(0), self.max_of(&["HeightMax", "Height"]).unwrap_or(0)],
            Roi::Box(b) => *b,
        };
        if w > 0 {
            self.set_number(&["Width"], w as f64, None)?;
        }
        if h > 0 {
            self.set_number(&["Height"], h as f64, None)?;
        }
        self.set_number(&["OffsetX"], x as f64, None)?;
        self.set_number(&["OffsetY"], y as f64, None)
    }
    fn max_of(&self, names: &[&'static str]) -> Option<i64> {
        names.iter().find_map(|n| {
            let n = self.node(&[n], false)?;
            let v = if n.ends_with("Max") { self.get(n) } else { self.dev().and_then(|d| d.max(Nodes::Camera, n)) };
            v.and_then(|v| v.whole()).ok()
        })
    }
    fn packet_size(&mut self, s: &CameraSettings) -> Said<()> {
        if s.packet_size == 0 { Ok(()) } else { self.set_number(&["GevSCPSPacketSize"], s.packet_size as f64, None) }
    }
    fn packet_delay(&mut self, s: &CameraSettings) -> Said<()> {
        s.inter_packet_delay.map_or(Ok(()), |d| self.set_number(&["GevSCPD"], d as f64, None))
    }
    fn heartbeat(&mut self, s: &CameraSettings) -> Said<()> {
        let Some(cam) = self.cam.as_mut().filter(|_| s.heartbeat_ms != 0) else { return Ok(()) };
        if cam.has(Nodes::Transport, "HeartbeatTimeout") {
            cam.set(Nodes::Transport, "HeartbeatTimeout", s.heartbeat_ms.into())?;
        }
        Ok(())
    }

    // -- the camera's own IP settings -----------------------------------------
    /// The address now and the one kept across a restart: {current_ip,
    /// current_mask, current_gateway, stored_ip, stored_mask, stored_gateway,
    /// stored_on, keeps_current}; None for a camera without them (USB). When
    /// what is stored does not fit the network, the camera comes back after a
    /// power cut where the PC cannot reach it.
    pub fn ip_config(&self) -> Result<Option<Map<String, Json>>> {
        let cam = self.dev().map_err(CameraError)?;
        let val = |n: &str| if cam.has(Nodes::Camera, n) { cam.get(Nodes::Camera, n).ok() } else { None };
        let whole = |v: Option<Value>| v.map_or(Ok(0), |v| v.whole()).map_err(CameraError);
        let Some(cur) = val("GevCurrentIPAddress") else { return Ok(None) };
        let on = match (val("GevCurrentIPConfigurationPersistentIP"), val("GevCurrentIPConfiguration")) {
            (Some(on), _) => on.number().map_or(true, |v| v != 0.0),
            (None, Some(cfg)) => cfg.whole().map_err(CameraError)? & 1 != 0,
            _ => false,
        };
        let at = |n: &str| whole(val(n)).map(dotted);
        let (ip, mask) = (dotted(whole(Some(cur))?), at("GevCurrentSubnetMask")?);
        let gateway = at("GevCurrentDefaultGateway")?;
        let (kept, kept_mask) = (at("GevPersistentIPAddress")?, at("GevPersistentSubnetMask")?);
        let keeps = on && kept == ip && kept_mask == mask;
        let v = json!({"current_ip": ip, "current_mask": mask, "current_gateway": gateway, "stored_ip": kept, "stored_mask": kept_mask,
            "stored_gateway": at("GevPersistentDefaultGateway")?, "stored_on": on, "keeps_current": keeps});
        Ok(v.as_object().cloned())
    }
    /// Stores an address in the camera, so that it comes back with it after a
    /// power cut; by default the one it has now. Returns `ip_config`.
    pub fn store_ip(&mut self, ip: Option<&str>, mask: Option<&str>, gateway: Option<&str>) -> Result<Map<String, Json>> {
        let now = self.ip_config()?.ok_or(CameraError("this camera has no IP settings to keep".into()))?;
        for (name, v, key) in [("GevPersistentIPAddress", ip, "current_ip"), ("GevPersistentSubnetMask", mask, "current_mask"),
                               ("GevPersistentDefaultGateway", gateway, "current_gateway")] {
            if !self.dev().map_err(CameraError)?.has(Nodes::Camera, name) {
                return Err(CameraError(format!("the camera has no {name} setting")));
            }
            let v = v.filter(|t| !t.is_empty()).unwrap_or(now[key].as_str().unwrap_or(""));
            self.set(name, packed(v)?).map_err(CameraError)?;
        }
        if let Err(e) = self.keep_ip() {
            self.backend.log(&format!("permanent-IP switch not set: {e}"));
        }
        Ok(self.ip_config()?.unwrap_or_default())
    }
    fn keep_ip(&mut self) -> Said<()> {
        let can = |c: &dyn Device, n| c.has(Nodes::Camera, n) && c.writable(Nodes::Camera, n);
        let (switch, bits) = ("GevCurrentIPConfigurationPersistentIP", "GevCurrentIPConfiguration");
        if can(self.dev()?, switch) {
            self.set(switch, true)?;
        } else if can(self.dev()?, bits) {
            let v = self.get(bits)?.whole()? | 1;
            self.set(bits, v)?;
        }
        Ok(())
    }

    /// Shortest and longest exposure, in microseconds.
    pub fn exposure_range_us(&self) -> Result<Option<(f64, f64)>> {
        let Some(n) = self.node(&EXPOSURE, true) else { return Ok(None) };
        let both = || { let (a, b) = self.limits(n)?; Ok((a.number()?, b.number()?)) };
        both().map(Some).map_err(CameraError)
    }
    /// What the settings window shows: the values now, their limits and the
    /// choices, all read from the camera.
    pub fn describe(&self) -> Result<Map<String, Json>> {
        let num = |names: &[&'static str]| -> Json {
            let Some(n) = self.node(names, false) else { return Json::Null };
            let Ok(v) = self.get(n) else { return Json::Null };
            match self.limits(n) {
                Ok((lo, hi)) => json!({"value": v.json(), "min": lo.json(), "max": hi.json(), "node": n}),
                Err(_) => json!({"value": v.json(), "node": n}),
            }
        };
        let choice = |n: &'static str| -> Json {
            match self.node(&[n], false).and_then(|n| self.get(n).ok()) {
                Some(v) => json!({"value": v.json(), "options": self.options(n), "node": n}),
                None => Json::Null,
            }
        };
        let beat = self.dev().ok().filter(|c| c.has(Nodes::Transport, "HeartbeatTimeout"))
            .and_then(|c| c.get(Nodes::Transport, "HeartbeatTimeout").and_then(|v| v.whole()).ok());
        let unit = self.gain_unit()?.map(|g| g.unit);
        let d = json!({"info": self.info, "gige": self.is_gige, "exposure_us": num(&EXPOSURE), "gain": num(&GAIN), "gain_unit": unit,
            "pixel_format": choice("PixelFormat"), "gamma": num(&["Gamma"]), "gamma_enable": num(&["GammaEnable"]),
            "black_level": num(&["BlackLevel", "BlackLevelAbs", "BlackLevelRaw"]),
            "frame_rate": num(&["AcquisitionFrameRate", "AcquisitionFrameRateAbs"]),
            "resulting_frame_rate": num(&["ResultingFrameRate", "ResultingFrameRateAbs"]),
            "trigger_source": choice("TriggerSource"), "trigger_activation": choice("TriggerActivation"), "trigger_mode": choice("TriggerMode"),
            "width": num(&["Width"]), "height": num(&["Height"]),
            "width_max": self.max_of(&["WidthMax", "Width"]), "height_max": self.max_of(&["HeightMax", "Height"]),
            "offset_x": num(&["OffsetX"]), "offset_y": num(&["OffsetY"]), "packet_size": num(&["GevSCPSPacketSize"]),
            "inter_packet_delay": num(&["GevSCPD"]), "white_balance": choice("BalanceWhiteAuto"),
            "heartbeat_ms": beat, "ip": self.ip_config().ok().flatten()});
        Ok(d.as_object().cloned().unwrap_or_default())
    }

    // -- grabbing -------------------------------------------------------------
    pub fn start(&mut self) -> Result<()> {
        self.cam.as_mut().ok_or(CameraError("the camera is closed".into()))?.start_grabbing().map_err(CameraError)
    }
    pub fn stop(&mut self) -> Result<()> {
        match self.cam.as_mut().filter(|c| c.is_grabbing()) {
            Some(c) => c.stop_grabbing().map_err(CameraError),
            None => Ok(()),
        }
    }
    /// One frame, or None when none came in time (normal while waiting for a
    /// trigger) or it was broken (`last_grab_error`). An error: unplugged...
    pub fn grab(&mut self, timeout_ms: u32) -> Result<Option<Mat>> {
        let Some(cam) = self.cam.as_mut().filter(|c| c.is_grabbing()) else { return Ok(None) };
        match cam.retrieve(timeout_ms).map_err(|e| CameraError(format!("grab failed: {e}")))? {
            Grab::Nothing => Ok(None),
            Grab::Failed(e) => {
                // kept: "the buffer was incompletely grabbed" is a network
                // fault, not a slow camera
                self.last_grab_error = Some(e.split('.').next().unwrap_or("").chars().take(160).collect());
                Ok(None)
            }
            Grab::Frame(f) => {
                self.last_grab_error = None;
                rotate_frame(&f, self.software_angle).map(Some)
            }
        }
    }
    /// Unplugged, or lost from the network.
    pub fn removed(&self) -> bool {
        self.cam.as_ref().is_some_and(|c| c.removed())
    }
    pub fn grabbing(&self) -> bool {
        self.cam.as_ref().is_some_and(|c| c.is_grabbing())
    }
    pub fn close(&mut self) {
        let _ = self.stop();
        if let Some(mut c) = self.cam.take() {
            c.close();
            c.destroy();
        }
    }
}
#[cfg(test)]
impl PylonCamera {
    /// Pulls the cable of the stand-in's camera (tools/pylonc_stub.c).
    pub(crate) fn pull(&mut self) {
        self.set("StubNext", -2).unwrap();
    }
}
impl Drop for PylonCamera {
    fn drop(&mut self) {
        self.close();
    }
}

/// A colour camera left in a YUV format sends two bytes for a pixel, its Bayer
/// format one, for the same picture. At 20 megapixels the YUV frames were more
/// than the network carries: they came incomplete, with a green band. Factory
/// settings bring YUV back, so this is looked at every time it opens.
fn lean_pixel_format(cam: &mut dyn Device, b: &dyn Backend) -> Said<()> {
    let (of, n) = (Nodes::Camera, "PixelFormat");
    if !cam.has(of, n) || !cam.writable(of, n) {
        return Ok(());
    }
    let Value::Text(now) = cam.get(of, n)? else { return Ok(()) };
    if !now.to_uppercase().starts_with("YUV") {
        return Ok(());
    }
    for want in cam.options(of, n).into_iter().filter(|f| f.starts_with("Bayer") && f.ends_with('8')) {
        if cam.set(of, n, want.as_str().into()).is_ok() {
            b.log(&format!("pixel format {now} -> {want} (half the data per frame)"));
            break;
        }
    }
    Ok(())
}
