use super::*;
use vs_light::light as l;

const KEPT: [&str; 4] = ["channels", "on_before_ms", "off_after_ms", "target_percent"];

/// The application's own light, as it is now.
#[derive(Clone, Debug, Default)]
pub struct LightNow {
    pub enabled: bool,
    pub error: String,
    pub connected: bool,
    pub port: String,
    pub lit: Option<bool>,
    pub is_on: Option<bool>,
    pub sent: Option<i64>,
    pub level: i64,
}
impl LightNow {
    /// Without `connected`, which waits for a command under way.
    pub fn at_once(l: &vs_light::Light) -> LightNow {
        LightNow { enabled: l.enabled(), error: l.error(), connected: false, port: l.port(), lit: l.lit(), is_on: l.is_on(), sent: l.sent_level(),
                   level: l.level() }
    }
    pub fn of(l: &vs_light::Light) -> LightNow {
        LightNow { connected: l.connected(), ..LightNow::at_once(l) }
    }
}

/// Whether Vision Station controls the light, where, when it is on, one
/// brightness, and whether pictures are kept as bright as the job's reference.
/// Channels and the times before and after are kept as they are.
pub struct LightPage {
    pub form: Form,
    kept: Dict,
}
impl LightPage {
    /// `ports`: this PC's serial ports, (name, description).
    pub fn new(ports: &[(String, String)]) -> LightPage {
        let items = ports.iter().map(|(dev, desc)| (format!("{dev}   {}", vs_core::py::strip(&desc.replace(&format!("({dev})"), ""))), json!(dev)));
        let g = vec![Group::new("Light", "When Vision Station closes, the controller is handed back as it was found and works on its own again.")
            .row("Use the light controller", "", [switch("enabled", false)])
            .row("Port", "", [choice("port", items, 320.0).editable(), button("findBtn", "Find").tip("Look for the light controller on every serial port")])
            .wide([words("state", "", Look::Status)])
            .row("Light is on", "", [radio("alwaysOn", "Always", true), radio("whenPicture", "Only while taking pictures", false)])
            .row("When Vision Station closes", "Leave it as it is: a light switched off stays off",
                 [radio("closeKeep", "Leave it as it is", true), radio("closeOn", "Switch it on", false)])
            .row("Brightness", "0-255. A job taught from a camera picture uses that picture's level instead",
                 [number("level", 0.0, 255.0, 0, 1.0, "").wide(90.0), button("onBtn", "Light on"), button("offBtn", "Light off")])
            .row("Keep pictures as bright as the job's reference", "Each picture sets the light for the next one, as the lamp ages or daylight changes",
                 [switch("auto", false)])];
        let d = l::defaults();
        LightPage {
            form: Form { keeps: "whether Vision Station controls the light and its port",
                         ..Form::new("Light", "The external light, switched and dimmed through its controller's serial port.", g) },
            kept: KEPT.iter().map(|k| (k.to_string(), d[*k].clone())).collect(),
        }
    }
    pub fn show_values(&mut self, d: &Dict, now: &LightNow) {
        let f = &mut self.form;
        f.set_on("enabled", yes(d, "enabled", false));
        let port = string(d, "port");
        if port.is_empty() {
            f.pick_data("port", &json!(""));
        } else {
            f.pick_or_add("port", &port);
        }
        let always = yes(d, "always_on", true);
        f.set_on("alwaysOn", always);
        f.set_on("whenPicture", !always);
        let on = d.get("on_close").is_some_and(|v| v == "on");
        f.set_on("closeOn", on);
        f.set_on("closeKeep", !on);
        let mut level = d.get("brightness").and_then(|b| b.get(0)).and_then(Value::as_f64).unwrap_or(255.0) as i64;
        if !yes(d, "set_brightness", false) {
            // the controller's own brightness was left alone so far: show it
            level = now.sent.unwrap_or(level);
        }
        f.set_num("level", level as f64);
        f.set_on("auto", yes(d, "auto", false));
        for k in KEPT {
            if let Some(v) = d.get(k) {
                let v = v.as_f64().map_or_else(|| v.clone(), |v| json!(v as i64));
                self.kept.insert(k.into(), v);
            }
        }
        self.show_state(now);
    }
    pub fn restore_defaults(&mut self, now: &LightNow) {
        let v = self.values();
        let mut d = l::defaults();
        for k in ["enabled", "port", "channels"] {
            d.insert(k.into(), v[k].clone());
        }
        self.show_values(&d, now);
    }
    pub fn port(&self) -> String {
        // chosen from the list, or typed
        let typed = self.form.text("port").split("   ").next().unwrap_or("");
        vs_core::py::strip(typed).into()
    }
    pub fn values(&self) -> Dict {
        let f = &self.form;
        let (mut v, level) = (self.kept.clone(), f.num("level") as i64);
        v.extend(dict(json!({"enabled": f.on("enabled"), "port": self.port(), "always_on": f.on("alwaysOn"), "set_brightness": true,
                             "on_close": if f.on("closeOn") { "on" } else { "keep" }, "brightness": [level, level, level, level],
                             "auto": f.on("auto"), "target": "reference"})));
        v
    }
    /// ...with what the application keeps and the page does not show.
    pub fn to_save(values: &Dict, have: &Dict) -> Dict {
        let (mut v, d) = (values.clone(), l::defaults());
        for k in l::KEPT {
            v.insert(k.into(), have.get(k).unwrap_or(&d[k]).clone());
        }
        v
    }
    pub fn say(&mut self, text: impl Into<String>, tone: &'static str) {
        self.form.say("state", text, tone);
    }
    pub fn show_state(&mut self, n: &LightNow) {
        if !n.enabled {
            self.say("Not controlled by Vision Station", "");
        } else if !n.error.is_empty() {
            self.say(n.error.clone(), "fail");
        } else if n.connected {
            let on = match n.lit.or(n.is_on) {
                Some(true) => "on",
                Some(false) => "off",
                None => "as it was",
            };
            self.say(format!("Connected on {} - light {on}, brightness {}", n.port, n.sent.unwrap_or(n.level)), "pass");
        } else {
            self.say("Not connected", "");
        }
    }
    pub fn changed(&mut self, id: &str) -> Vec<Do> {
        match id {
            "level" => vec![Do::SendLevel],
            "findBtn" => vec![Do::FindLight],
            "onBtn" => vec![Do::TestLight(true)],
            "offBtn" => vec![Do::TestLight(false)],
            _ => vec![],
        }
    }
    /// The search for the controller came back.
    pub fn found(&mut self, port: &str) {
        if port.is_empty() {
            return self.say("No light controller answered on any serial port. Is it switched on, and is its cable in?", "fail");
        }
        self.form.pick_or_add("port", port);
        self.say(format!("Light controller found on {port}."), "pass");
    }
    pub fn tested(&mut self, on: bool, port: &str, error: Option<String>) {
        match error {
            Some(e) => self.say(e, "fail"),
            None => self.say(format!("Light {} ({port}). Done or Apply puts the rule above back in charge.", if on { "on" } else { "off" }), "pass"),
        }
    }
}
