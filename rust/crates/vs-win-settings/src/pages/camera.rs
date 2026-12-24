use super::*;
use vs_camera::{CameraSettings, Roi};
use vs_light::firewall;

const OWN: &str = "Camera's own";
const ROI: [&str; 4] = ["roiX", "roiY", "roiW", "roiH"];

/// Every camera setting, for one camera number.
pub struct CameraPage {
    pub form: Form,
    /// not on the page: set by the AI reference picture for a coloured light,
    /// and kept unless automatic white balance is switched on here
    neutral: bool,
}

impl CameraPage {
    pub fn new() -> CameraPage {
        let auto = || words("", "Auto", Look::Plain);
        let roi = |id, name| number(id, 0.0, 20000.0, 0, 1.0, "").wide(96.0).caption(name);
        let g = vec![
            Group::new("Connection", "An IP address reaches the camera directly, even where automatic discovery does not.")
                .row("Camera number", "Used by every inspection set to 'camera'",
                     [number("slot", 0.0, 7.0, 0, 1.0, "").wide(80.0).tip("The camera number inspections use. One camera: leave it at 0.")])
                .row("IP address or serial number", "Empty: the first camera found",
                     [field("address", 200.0).holder("e.g. 192.168.3.6"), button("findBtn", "Find...").tip("List the Basler cameras this PC can discover")])
                .wide([words("state", "Not connected", Look::Status),
                       button("connectBtn", "Connect").tip("Open the camera with these settings and read its ranges and current values"),
                       button("liveBtn", "Live View...")])
                .wide([words("fwNote", "", Look::Help), button("fwBtn", "Allow through Windows Firewall...")
                    .tip("Adds a firewall rule for this program, once. Windows asks for an administrator.")])
                .row("After a restart", "", [button("keepIpBtn", "Keep this address after restart").off()
                    .tip("Store the camera's current IP address and mask in the camera, so it is reachable after a power cycle without setting a temporary IP")])
                .wide([words("ipInfo", "Connect to see the address the camera keeps after a restart", Look::Help)]),
            Group::new("Picture", "")
                .row("Exposure", "Longer is brighter; a moving part blurs when it is too long",
                     [number("exposure", 0.01, 10000.0, 3, 1.0, " ms"), auto(), switch("autoExp", false)])
                .row("Gain", "Electronic brightening - adds noise; prefer exposure or light",
                     [words("gainUnit", "", Look::Help), number("gain", 0.0, 5000.0, 1, 1.0, ""), auto(), switch("autoGain", false)])
                .row("Green or pink picture", "Put a white card under the camera. Reset measures and saves the color correction.",
                     [button("resetColour", "Reset camera color")])
                .wide([words("colourStatus", "", Look::Status)])
                .row("White balance", "Keep Auto off: the gains below are set every time the camera opens", [
                    button("wbOnce", "Balance on white").tip("With the light on: the whitest things in view (a label, silkscreen, metal) are made white, and \
                        the colour gains are kept below. Not the camera's own balance, which made a green board's pictures pink."),
                    auto(), switch("autoWB", false)])
                .row("Red gain", "Pictures too pink: lower red and blue. Too green: raise them. Green stays at 1.",
                     [number("wbRed", 0.0, 15.99, 2, 0.05, "").special(OWN)])
                .row("Blue gain", "", [number("wbBlue", 0.0, 15.99, 2, 0.05, "").special(OWN),
                                       button("wbReset", "Clear gains").tip("Back to the camera's own colour gains (Camera's own)")])
                .row("Camera angle", "Positive turns clockwise. After changing the angle, capture a new reference and check existing region positions.",
                     [number("rotation", -180.0, 180.0, 1, 0.1, "\u{b0}")])
                .row("Mirror left-right", "", [switch("revX", false)])
                .row("Mirror top-bottom", "", [switch("revY", false)]),
            Group::new("Image quality", "")
                .row("Pixel format", "Automatic: Bayer 8-bit on a colour camera - full detail at full speed", [choice("pixfmt", list(&[("Automatic", "auto")]), 240.0)])
                .row("Gamma", "", [number("gamma", 0.0, 4.0, 2, 0.05, "").special(OWN).tip("1.00 = off (linear, best for measuring)")])
                .row("Black level", "", [number("black", -1.0, 4095.0, 0, 1.0, "").special(OWN)]),
            Group::new("Acquisition", "")
                .row("Trigger", "With a trigger, each part's picture is the next frame - a shorter cycle",
                     [choice("trigger", list(&[("Free run (continuous)", "free"), ("External trigger (input line)", "hardware")]), 240.0)])
                .row("Trigger input", "", [choice("trigSource", list(&[]), 160.0).editable()])
                .row("Trigger edge", "", [choice("trigEdge", list(&[]), 160.0)])
                .row("Trigger delay", "", [number("trigDelay", 0.0, 1000000.0, 0, 100.0, " \u{b5}s")])
                .row("Frame rate limit", "", [number("rate", 0.0, 1000.0, 2, 1.0, " fps").special("Maximum")]),
            Group::new("Sensor region", "A smaller region transfers faster. The picture is never scaled down.")
                .row("Region", "", [choice("roiMode", list(&[("As the camera has it", "keep"), ("Whole sensor", "full"), ("Custom region", "custom")]), 220.0)
                    .tip("Inspections' reference pictures and boxes are at the size the camera delivers - change this only when setting up a new one")])
                .wide([roi("roiX", "Left"), roi("roiY", "Top"), roi("roiW", "Width"), roi("roiH", "Height")]),
            Group::new("Network (GigE cameras)", "")
                .row("Packet size", "9000 with jumbo frames on the network card - fewer lost frames", [number("packet", 0.0, 16404.0, 0, 4.0, "").special(OWN)])
                .row("Inter-packet delay", "Raise it when frames arrive incomplete, especially with several cameras", [number("ipd", 0.0, 1000000.0, 0, 100.0, "")])
                .row("Heartbeat timeout", "How soon the camera frees itself after a program ends abruptly",
                     [number("heartbeat", 0.0, 60000.0, 0, 500.0, " ms").special(OWN)]),
        ];
        let mut p = CameraPage {
            form: Form { keeps: "the camera number and its IP address or serial number",
                         ..Form::new("Camera", "The application opens and sets up the camera itself - Pylon Viewer is not needed, and must be closed.", g) },
            neutral: false,
        };
        p.form.show_row("fwNote", false);
        p.form.show_row("colourStatus", false);
        p
    }
    pub fn slot(&self) -> i64 {
        self.form.num("slot") as i64
    }
    pub fn address(&self) -> String {
        self.form.trimmed("address")
    }
    /// What is kept for the camera number, and nothing connected.
    pub fn load(&mut self, s: Option<CameraSettings>) {
        self.form.show_row("colourStatus", false);
        self.show_settings(&s.unwrap_or_default());
        self.say("Not connected - press Connect to read the camera's ranges and current values", "");
    }
    pub fn say(&mut self, text: impl Into<String>, tone: &'static str) {
        self.form.say("state", text, tone);
    }
    pub fn restore_defaults(&mut self) {
        let s = CameraSettings { address: self.address(), ..Default::default() };
        self.show_settings(&s);
        self.say("Defaults shown - Apply or Done sends them to the camera", "");
    }
    /// This program needs its rule in Windows Firewall, or not.
    pub fn offer_firewall(&mut self, need: bool) {
        if need {
            self.form.set_text("fwNote", firewall::EXPLANATION);
        }
        self.form.show_row("fwNote", need);
    }
    pub fn firewall_answer(&mut self, allowed: bool) {
        if allowed {
            self.form.show_row("fwNote", false);
            self.say("Allowed. Pictures from the camera now reach this program - press Connect.", "pass");
        } else {
            self.say(format!("The firewall rule was not added - the administrator prompt was declined, or this account may not change the firewall. Ask IT \
                              to allow {} for inbound connections.", firewall::program().display()), "warn");
        }
    }

    pub fn show_settings(&mut self, s: &CameraSettings) {
        let f = &mut self.form;
        f.set_text("address", s.address.as_str());
        f.set_num("exposure", s.exposure_ms);
        f.set_num("gain", s.gain_db);
        f.set_num("wbRed", s.balance_red);
        f.set_num("wbBlue", s.balance_blue);
        for (id, on) in [("autoExp", s.auto_exposure), ("autoGain", s.auto_gain), ("autoWB", s.auto_white_balance), ("revX", s.reverse_x), ("revY", s.reverse_y)] {
            f.set_on(id, on);
        }
        self.neutral = s.neutral_balance;
        let angle = s.rotation.rem_euclid(360.0);
        f.set_num("rotation", if angle > 180.0 { angle - 360.0 } else { angle });
        let or = |v: &str, or: &str| if v.is_empty() { or.to_string() } else { v.to_string() };
        f.pick_or_add("pixfmt", &or(&s.pixel_format, "auto"));
        f.set_num("gamma", s.gamma.unwrap_or(0.0));
        f.set_num("black", s.black_level.unwrap_or(-1.0));
        f.pick_or_first("trigger", &json!(or(&s.trigger, "free")));
        for (id, some, v) in [("trigSource", &["Line1", "Line2", "Line3"][..], or(&s.trigger_source, "Line1")),
                              ("trigEdge", &["RisingEdge", "FallingEdge"], or(&s.trigger_edge, "RisingEdge"))] {
            let c = f.at_mut(id);
            if c.choices.is_empty() {
                c.choices = some.iter().map(|o| (o.to_string(), json!(o))).collect();
            }
            f.pick_or_add(id, &v);
        }
        f.set_num("trigDelay", s.trigger_delay_us);
        f.set_num("rate", s.frame_rate);
        let region = match &s.roi {
            None => 0,
            Some(Roi::Full) => 1,
            Some(Roi::Box(b)) => {
                for (id, v) in ROI.iter().zip(b) {
                    f.set_num(id, *v as f64);
                }
                2
            }
        };
        f.pick("roiMode", region);
        f.set_num("packet", s.packet_size as f64);
        f.set_num("ipd", s.inter_packet_delay.unwrap_or(0) as f64);
        f.set_num("heartbeat", s.heartbeat_ms as f64);
        self.sync_enabled();
    }
    pub fn settings(&self) -> CameraSettings {
        let f = &self.form;
        let auto_wb = f.on("autoWB");
        let filled = |v: String, or: &str| if v.is_empty() { or.to_string() } else { v };
        CameraSettings {
            address: self.address(),
            exposure_ms: f.num("exposure"), auto_exposure: f.on("autoExp"),
            gain_db: f.num("gain"), auto_gain: f.on("autoGain"),
            auto_white_balance: auto_wb, balance_red: f.num("wbRed"), balance_blue: f.num("wbBlue"),
            neutral_balance: self.neutral && !auto_wb,
            rotation: vs_engine::py::rf(f.num("rotation").rem_euclid(360.0), 1),
            pixel_format: filled(f.data_str("pixfmt"), "auto"),
            gamma: Some(f.num("gamma")).filter(|g| *g != 0.0),
            black_level: Some(f.num("black")).filter(|b| *b >= 0.0),
            reverse_x: f.on("revX"), reverse_y: f.on("revY"),
            trigger: filled(f.data_str("trigger"), "free"),
            trigger_source: filled(f.trimmed("trigSource"), "Line1"),
            trigger_edge: filled(filled(f.data_str("trigEdge"), &f.at("trigEdge").current()), "RisingEdge"),
            trigger_delay_us: f.num("trigDelay"),
            frame_rate: f.num("rate"),
            roi: match f.at("roiMode").index {
                0 => None,
                1 => Some(Roi::Full),
                _ => {
                    let b = ROI.map(|id| f.num(id) as i64);
                    (b[2] > 0 && b[3] > 0).then_some(Roi::Box(b))
                }
            },
            packet_size: f.num("packet") as i64,
            inter_packet_delay: Some(f.num("ipd") as i64),
            heartbeat_ms: f.num("heartbeat") as i64,
        }
    }
    fn sync_enabled(&mut self) {
        let f = &mut self.form;
        let hw = f.at("trigger").index == 1;
        for id in ["trigSource", "trigEdge", "trigDelay"] {
            f.enable(id, hw);
        }
        let own = f.at("roiMode").index == 2;
        for id in ROI {
            f.enable(id, own);
        }
        f.enable("exposure", !f.on("autoExp"));
        f.enable("gain", !f.on("autoGain"));
    }
    pub fn changed(&mut self, id: &str) -> Vec<Do> {
        match id {
            "slot" => return vec![Do::LoadCamera(self.slot())],
            "findBtn" => return vec![Do::FindCameras],
            "connectBtn" => return vec![Do::Connect],
            "liveBtn" => return vec![Do::Live],
            "fwBtn" => {
                self.say("Waiting for Windows to allow this program...", "");
                return vec![Do::AllowFirewall];
            }
            "keepIpBtn" => return vec![Do::KeepAddress],
            "wbOnce" => return vec![Do::Balance { save: false }],
            "resetColour" => return vec![Do::Balance { save: true }],
            "wbReset" => {
                self.form.set_num("wbRed", 0.0);
                self.form.set_num("wbBlue", 0.0);
            }
            _ => self.sync_enabled(),
        }
        vec![]
    }

    // ------------------------------------------------------------ the camera
    /// The cameras discovery found, as lines of a menu with what each puts in
    /// the address field.
    pub fn found(&mut self, found: Result<&[Dict], String>) -> Vec<(String, String)> {
        let (found, err) = match found {
            Ok(f) => (f, String::new()),
            Err(e) => (&[][..], format!(" ({e})")),
        };
        if found.is_empty() {
            self.say(format!("Discovery found no camera{err}. Type the camera's IP address - it works even where discovery does not (a firewall or a second \
                              network card often blocks discovery)."), "warn");
            return vec![];
        }
        self.say(format!("Found {} camera(s) - choose one.", found.len()), "");
        found.iter().map(|d| {
            let (ip, serial) = (string(d, "ip"), string(d, "serial"));
            let at = if ip.is_empty() { String::new() } else { format!("   {ip}") };
            (format!("{}   serial {serial}{at}", string(d, "model")), if ip.is_empty() { serial } else { ip })
        }).collect()
    }
    pub fn connecting(&mut self) {
        let a = self.address();
        self.say(format!("Connecting to {}...", if a.is_empty() { "the first camera found" } else { &a }), "");
    }
    /// It died, or took more than 20 s.
    pub fn not_opened(&mut self, error: &str) {
        self.say(if error.is_empty() { "The camera did not start." } else { error }, "fail");
    }
    /// It is open; `d`: what it says of itself.
    pub fn connected(&mut self, backend: &str, d: Option<&Dict>) {
        let Some(d) = d.filter(|d| !d.is_empty()) else {
            return self.say(format!("Connected ({backend}) - its settings cannot be read on this kind of camera."), "pass");
        };
        self.show_ranges(d);
        self.show_ip(d.get("ip"));
        let inside = |k: &str, sub: &str| d.get(k).and_then(|v| v.get(sub)).cloned();
        let or = |v: Option<Value>, or: &str| v.map_or(or.to_string(), |v| vs_core::py::to_str(&v));
        let fps = inside("resulting_frame_rate", "value").and_then(|v| v.as_f64()).filter(|v| *v != 0.0).map_or(String::new(), |v| format!(", {v:.1} frames/s"));
        self.say(format!("Connected - Basler {}, serial {}, {} x {} px{fps}", or(inside("info", "model"), "?"), or(inside("info", "serial"), "?"),
                         or(inside("width", "value"), "None"), or(inside("height", "value"), "None")), "pass");
    }
    fn show_ranges(&mut self, d: &Dict) {
        let f = &mut self.form;
        let num = |k: &str, sub: &str| d.get(k).and_then(|v| v.get(sub)).and_then(Value::as_f64);
        let options = |k: &str| d.get(k).and_then(|v| v.get("options")).and_then(Value::as_array).filter(|a| !a.is_empty())
            .map(|a| a.iter().filter_map(Value::as_str).map(String::from).collect::<Vec<_>>());
        if let (Some(lo), Some(hi)) = (num("exposure_us", "min"), num("exposure_us", "max")) {
            f.set_range("exposure", (lo / 1000.0).max(0.001), (hi / 1000.0).min(100000.0));
        }
        if let (Some(lo), Some(hi)) = (num("gain", "min"), num("gain", "max")) {
            f.set_range("gain", lo, hi);
            let raw = d.get("gain_unit").is_some_and(|u| u == "raw");
            f.set_decimals("gain", if raw { 0 } else { 1 });
            f.set_text("gainUnit", if raw { "camera units" } else { "dB" });
        }
        if let Some(o) = options("pixel_format") {
            let now = f.data("pixfmt").clone();
            f.at_mut("pixfmt").choices = [("Automatic".to_string(), json!("auto"))].into_iter().chain(o.into_iter().map(|o| (o.clone(), json!(o)))).collect();
            f.pick_or_first("pixfmt", &if now.is_null() { json!("auto") } else { now });
        }
        for (id, k) in [("trigSource", "trigger_source"), ("trigEdge", "trigger_activation")] {
            if let Some(o) = options(k) {
                let now = f.at(id).current();
                f.at_mut(id).choices = o.into_iter().map(|o| (o.clone(), json!(o))).collect();
                f.pick_or_first(id, &json!(now));
            }
        }
        let most = |k: &str| d.get(k).and_then(Value::as_f64).filter(|v| *v != 0.0);
        if let (Some(w), Some(h)) = (most("width_max"), most("height_max")) {
            for (id, m) in [("roiX", w), ("roiW", w), ("roiY", h), ("roiH", h)] {
                f.set_most(id, m.trunc());
            }
            if f.at("roiMode").index != 2 {
                for (id, k) in [("roiX", "offset_x"), ("roiY", "offset_y"), ("roiW", "width"), ("roiH", "height")] {
                    if let Some(v) = num(k, "value") {
                        f.set_num(id, v.trunc());
                    }
                }
            }
        }
        for (id, k) in [("black", "black_level"), ("gamma", "gamma"), ("rate", "frame_rate"), ("packet", "packet_size")] {
            if let Some(m) = num(k, "max") {
                f.set_most(id, if id == "packet" { m.trunc() } else { m });
            }
        }
    }
    pub fn show_ip(&mut self, ip: Option<&Value>) {
        let f = &mut self.form;
        let Some(ip) = ip.and_then(Value::as_object).filter(|i| !i.is_empty()) else {
            // its colour stays as it was
            f.set_text("ipInfo", "This camera has no IP settings (not a GigE camera).");
            return f.enable("keepIpBtn", false);
        };
        let now = format!("{} / {}", string(ip, "current_ip"), string(ip, "current_mask"));
        let keeps = yes(ip, "keeps_current", false);
        if keeps {
            f.say("ipInfo", format!("Now {now} - kept after a restart."), "");
        } else {
            let kept = if yes(ip, "stored_on", false) { format!("{} / {}", string(ip, "stored_ip"), string(ip, "stored_mask")) }
                       else { "none (it falls back to an automatic address)".into() };
            f.say("ipInfo", format!("Now {now}, but after a restart: {kept}. The camera will not be reachable after a power cycle - press Keep this address."), "warn");
        }
        f.enable("keepIpBtn", !keeps);
    }
    pub fn stored_ip(&mut self, ip: Result<Option<Value>, String>) {
        match ip {
            Err(e) => self.say(format!("The address could not be stored: {e}"), "fail"),
            Ok(ip) => {
                self.show_ip(ip.as_ref());
                if let Some(i) = ip.as_ref().and_then(Value::as_object).filter(|i| yes(i, "keeps_current", false)) {
                    self.say(format!("Stored in the camera: {} / {} - it keeps this address after a restart.", string(i, "stored_ip"), string(i, "stored_mask")), "pass");
                }
            }
        }
    }
    /// About the colours: under them, and with the connection.
    pub fn report(&mut self, text: &str, tone: &'static str) {
        self.say(text, tone);
        self.form.say("colourStatus", text, tone);
        self.form.show_row("colourStatus", true);
    }
    /// Why the colours cannot be measured now.
    pub fn may_balance(&mut self, kept: &CameraSettings, busy: bool, open: bool, save: bool) -> bool {
        if busy {
            self.report("Stop inspection before balancing the camera.", "warn");
        } else if self.address() != kept.address {
            self.report("Press Connect to use the new address first.", "warn");
        } else if !open && !save {
            self.report("Connect to the camera first.", "warn");
        } else {
            return true;
        }
        false
    }
    /// Measured: red and blue against green. With `save`, `kept` gets them, to be saved.
    pub fn balanced(&mut self, red: f64, blue: f64, kept: Option<&mut CameraSettings>) {
        let f = &mut self.form;
        f.set_on("autoWB", false);
        self.neutral = false;
        f.set_num("wbRed", red);
        f.set_num("wbBlue", blue);
        let (red, blue) = (f.num("wbRed"), f.num("wbBlue"));
        let end = match kept {
            Some(s) => {
                (s.auto_white_balance, s.neutral_balance, s.balance_red, s.balance_blue) = (false, false, red, blue);
                format!("Saved for camera {}.", self.slot())
            }
            None => "Press Apply or Done to save.".into(),
        };
        self.report(&format!("White balanced. Red {red:.2}, blue {blue:.2}. {end}"), "pass");
    }
}
impl Default for CameraPage {
    fn default() -> Self {
        Self::new()
    }
}
