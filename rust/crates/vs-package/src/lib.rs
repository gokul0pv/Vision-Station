//! A whole job as one file (.vsp), running it without windows, and what this
//! PC has and lacks. Ports of `core/package.py`, `vsruntime.py`,
//! `preflight.py`.
pub mod package;
pub mod preflight;
pub mod runtime;

pub use package::{export_package, import_package, Export};
pub use runtime::{load, Application, RunResult};
