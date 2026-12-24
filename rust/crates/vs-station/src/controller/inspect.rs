//! What the Run page's Inspect view (vs-win-main) is worked out from: the
//! board under way, the last one, and each job with its pictures.
use super::*;
use crate::event::RunResult;

#[derive(Debug, Clone, Default)]
pub struct InspectBoard {
    /// tells this board from every other one, also with the same code
    pub no: u64,
    pub label: String,
    pub index: usize,
    pub total: usize,
    pub taken: usize,
    pub done: bool,
    pub can_undo: bool,
    pub capturing: Option<String>,
    /// how long it took, once finished
    pub seconds: Option<f64>,
    /// each job with `BoardCycle::state_of` and its result
    pub jobs: Vec<(String, &'static str, Option<Value>)>,
}
#[derive(Clone)]
pub struct InspectJob {
    pub pid: String,
    pub name: String,
    pub spec: Arc<Dict>,
    pub reference: Option<Mat>,
    pub last: Option<Arc<RunResult>>,
    /// why it was not inspected the last time
    pub error: Option<String>,
}
#[derive(Clone, Default)]
pub struct InspectNow {
    pub jobs: Vec<InspectJob>,
    pub cycle: Option<InspectBoard>,
    pub last: Option<InspectBoard>,
    pub barcode: bool,
    /// a scan or Run starts a board taken one job at a time
    pub one_by_one: bool,
    pub running: bool,
    /// the jobs of the run under way without an answer
    pub left: Vec<String>,
    /// Settings > Results: OK labels on every check
    pub ok_tags: bool,
}

fn board(c: &BoardCycle) -> InspectBoard {
    InspectBoard {
        no: c.no, label: c.label().into(), index: c.index(), total: c.total(), taken: c.taken(), done: c.done(), can_undo: c.can_undo(),
        capturing: c.capturing.clone(), seconds: c.finished.map(|t| (t - c.started).as_secs_f64()),
        jobs: c.jobs.iter().map(|j| (j.pid.clone(), c.state_of(&j.pid), c.result(&j.pid).cloned())).collect(),
    }
}
impl Controller {
    pub fn inspect(&self) -> InspectNow {
        self.s.read(|c| InspectNow {
            jobs: c.st.jobs.iter().map(|j| InspectJob {
                pid: j.pid.clone(), name: j.name.clone(), spec: j.spec.clone(), reference: j.reference.clone(), last: j.last.clone(),
                error: c.errors.get(&j.pid).cloned(),
            }).collect(),
            cycle: c.cycle.as_ref().map(board), last: c.last_cycle.as_ref().map(board), barcode: c.st.barcode.enabled(),
            one_by_one: c.cycles_on() || c.sides_one_by_one(), running: c.st.running, left: c.st.unanswered().cloned().collect(),
            ok_tags: truthy(c.st.writer.cfg().get("ok_tags")),
        })
    }
}
