use super::*;

pub struct SecurityPage {
    pub form: Form,
}
impl SecurityPage {
    pub fn new() -> SecurityPage {
        let g = vec![Group::new("Operator Mode", "In Operator Mode only Run, Continuous and the results are available. Leaving it asks for the \
                                 supervisor password, when one is set.")
            .row("Operator Mode", "", [button("operatorBtn", "Turn On Operator Mode")])
            .row("Supervisor password", "", [button("passwordBtn", "Set Password...")])];
        SecurityPage { form: Form { now: true, ..Form::new("Security", "Lock the application to running parts, so settings and inspections cannot be \
                                                           changed at the line.", g) } }
    }
    pub fn changed(&mut self, id: &str) -> Vec<Do> {
        match id {
            "operatorBtn" => vec![Do::OperatorMode],
            "passwordBtn" => vec![Do::Password],
            _ => vec![],
        }
    }
}
impl Default for SecurityPage {
    fn default() -> Self {
        Self::new()
    }
}
