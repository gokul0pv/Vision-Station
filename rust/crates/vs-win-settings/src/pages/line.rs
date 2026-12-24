use super::*;

pub struct LinePage {
    pub form: Form,
    /// an application is open to keep them with, and what it keeps could be read
    pub available: bool,
}
impl LinePage {
    /// `c`: the open application's settings of the line; empty without one,
    /// or when they cannot be read, then with why.
    pub fn new(c: &Dict, why: &str) -> LinePage {
        let g = vec![
            Group::new("TCP/IP", "")
                .row("Listen for the line", "The server starts whenever this application is open", [switch("enabled", yes(c, "enabled", false))])
                .row("Port", "", [number("port", 1.0, 65535.0, 0, 1.0, "").wide(100.0)])
                .row("Send every result to all clients", "", [switch("broadcast", yes(c, "broadcast", false))]),
            Group::new("Commands", "One command per line. GET reads a value from the last run; a trigger that arrives during an inspection is answered BUSY.")
                .wide([words("", "TRIGGER  or  TRIGGER <job>  \u{2192}  RESULT <job> PASS|FAIL|ERROR <ms> <failed>, then DONE <verdict>\n\
                              GET <job>.<check>.<value>\nSTATUS \u{a0} PING \u{a0} VERSION", Look::Mono)]),
        ];
        let mut p = LinePage {
            form: Form { keeps: "whether the line is listened for, and its port (the PLC is set up for it)",
                         ..Form::new("Line connection", "A PLC or robot triggers inspections and reads results over TCP/IP. Saved with the application.", g) },
            available: false,
        };
        p.reload(c, why);
        p
    }
    pub fn reload(&mut self, c: &Dict, why: &str) {
        self.available = !c.is_empty();
        self.say(why);
        self.form.set_on("enabled", yes(c, "enabled", false));
        self.form.set_num("port", whole(c, "port", 3000) as f64);
        self.form.set_on("broadcast", yes(c, "broadcast", false));
        for id in ["enabled", "port", "broadcast"] {
            self.form.enable(id, self.available);
        }
    }
    /// Under the three settings: why they are grey, or were not saved.
    pub fn say(&mut self, why: &str) {
        self.form.groups[0].footer = why.into();
    }
    /// {"enabled", "port", "broadcast"}
    pub fn values(&self) -> Dict {
        let f = &self.form;
        dict(json!({"enabled": f.on("enabled"), "port": f.num("port") as i64, "broadcast": f.on("broadcast")}))
    }
    pub fn restore_defaults(&mut self) {
        if self.available {
            self.form.set_on("broadcast", false);
        }
    }
}
