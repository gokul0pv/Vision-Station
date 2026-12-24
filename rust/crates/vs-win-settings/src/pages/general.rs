use super::*;

/// What the page shows of the program and this PC.
#[derive(Clone, Debug, Default)]
pub struct GeneralNow {
    pub theme: String,
    pub glass: bool,
    pub advanced: bool,
    pub parallel: bool,
    pub training: bool,
    pub vivid: bool,
    pub size: String,
    /// how this PC trains, or why it cannot; None: not known yet
    pub trains: Option<Result<String, String>>,
    /// this PC in words
    pub pc: String,
}
pub struct GeneralPage {
    pub form: Form,
}

fn training_note(trains: &Option<Result<String, String>>) -> String {
    let how = match trains {
        Some(Ok(how)) => how.clone(),
        Some(Err(why)) => format!("not possible on this PC - {why}"),
        None => "looking at this PC".into(),
    };
    format!("Adds Model teaching run to Run's dropdown (Normal run stays the default): more pictures of the good part are taken, added to every \
             check's good pictures, and a detector learns the parts and text the job checks. It then confirms those checks on every run. Training: {how}.")
}

impl GeneralPage {
    pub fn new(n: &GeneralNow) -> GeneralPage {
        let g = vec![
            Group::new("Appearance", "")
                .row("Appearance", "", [choice("appearance", list(&[("Automatic (follow Windows)", "system"), ("Light", "light"), ("Dark", "dark")]), 220.0)])
                .row("Frosted glass", "Windows 11's frosted glass: what is behind the window shows through, blurred live by Windows, as in its own \
                     Settings and Start menu. Picture views stay solid.", [switch("glass", n.glass)]),
            Group::new("Working", "Advanced mode shows the engineering view: menu bar, Toolbox, every tool and setting, terminals and document tabs.")
                .row("Advanced mode", "For people who build inspections", [switch("advanced", n.advanced)])
                .row("Run inspections in parallel", "Overlaps a cycle's inspections on a PC with many cores", [switch("parallel", n.parallel)]),
            Group::new("AI training", "")
                .row("Use advanced model for training", "Run gets a Model teaching run, besides Normal run", [switch("useAdvanced", n.training)])
                .row("Clearer AI reference pictures", "The AI reference image stretches the picture's levels and lifts its colour; every run of that job \
                     gets the same. Each job's Picture settings can change it.", [switch("vivid", n.vivid)])
                .row("AI model size", "Bigger learns more but trains 2-4x longer and runs slower", [choice("modelSize",
                     list(&[("Small - fastest", "small"), ("Medium", "medium"), ("Large", "large"), ("Extra large - slowest", "xlarge")]), 280.0)]),
            Group::new("Installation", "")
                .row("Everything the application needs", "Camera driver, text reader, AI runtime and models, the graphics card",
                     [button("check", "Check installation...")])
                .wide([words("pc", "", Look::Help)]),
        ];
        let mut p = GeneralPage { form: Form { now: true, ..Form::new("General", "How the application looks and works on this PC.", g) } };
        p.form.pick_or_first("appearance", &json!(n.theme));
        p.form.pick_or_first("modelSize", &json!(n.size));
        p.set_pc(&n.trains, &n.pc);
        p
    }
    /// This PC was looked at.
    pub fn set_pc(&mut self, trains: &Option<Result<String, String>>, pc: &str) {
        let f = &mut self.form;
        f.groups[2].footer = training_note(trains);
        let possible = matches!(trains, Some(Ok(_)));
        // not possible here: it can be switched off, never on
        f.enable("useAdvanced", possible || f.on("useAdvanced"));
        f.enable("modelSize", possible);
        f.set_text("pc", pc);
    }
    /// The values as they are now, telling nobody.
    pub fn reload(&mut self, n: &GeneralNow) {
        let f = &mut self.form;
        f.pick_or_first("appearance", &json!(n.theme));
        f.set_on("glass", n.glass);
        f.set_on("advanced", n.advanced);
        f.set_on("parallel", n.parallel);
        f.set_on("useAdvanced", n.training);
        f.pick_or_first("modelSize", &json!(n.size));
    }
    pub fn changed(&mut self, id: &str) -> Vec<Do> {
        let f = &self.form;
        vec![match id {
            "appearance" => Do::Theme(f.data_str(id)),
            "glass" => Do::Glass(f.on(id)),
            "advanced" => Do::Advanced(f.on(id)),
            "parallel" => Do::Parallel(f.on(id)),
            "useAdvanced" => Do::Training(f.on(id)),
            "vivid" => Do::Vivid(f.on(id)),
            "modelSize" => Do::TrainingSize(f.data_str(id)),
            "check" => Do::CheckInstallation,
            _ => return vec![],
        }]
    }
    pub fn restore_defaults(&mut self) -> Vec<Do> {
        let mut out = vec![];
        for (id, e) in [("appearance", Edit::Pick(0)), ("advanced", Edit::On(false)), ("parallel", Edit::On(false)), ("useAdvanced", Edit::On(false)),
                        ("modelSize", Edit::Pick(0))] {
            if put(&mut self.form, id, &e) {
                out.extend(self.changed(id));
            }
        }
        out
    }
}
