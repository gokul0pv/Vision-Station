//! Inspecting a picture: `Project` loads a job once and runs its checks on
//! every picture, with the verdict, messages and drawings of the Python app.
pub mod advanced;
pub mod annotate;
pub mod avif;
pub mod base;
pub mod calibration;
pub mod dataset;
pub mod diagnostics;
pub mod engine;
pub mod exposure;
pub mod imio;
pub mod infer;
pub mod light_tuning;
pub mod npz;
pub mod part_finder;
pub mod part_library;
pub mod paths;
pub mod picture_colour;
pub mod plots;
pub mod py;
pub mod reader;
pub mod result_writer;
pub mod scale;
pub mod side;
pub mod tools;
pub mod training;

pub use base::{Ctx, Graphic, Tool, ToolResult};
pub use engine::{Frames, Inspection, Options, Project, Store};
pub use py::{PyErr, PyResult};
pub use result_writer::ResultImageWriter;
