//! The checks. Each `run` answers one check on one picture.
use crate::base::{Ctx, Tool, ToolResult};
use crate::PyResult;
use vs_cv::Mat;

pub mod align;
pub mod analysis;
pub mod color;
pub mod construct;
pub mod count;
pub mod defect;
pub mod expr;
pub mod geometry;
pub mod images;
pub mod learned;
pub mod measure;
pub mod models;
pub mod more;
pub mod text;

/// Every check type a job may hold.
pub const TYPES: &[&str] = &[
    "align", "count_template", "count_blob", "presence", "color_classify", "led_glow", "defect_diff", "anomaly",
    "ocr", "ocv", "code_read", "measure_length", "calibrate_scale", "yolo_detect", "yolo_defect", "trained_surface",
    "find_line", "find_circle", "histogram", "distance", "caliper", "image_process", "results_analysis", "intersect",
    "fit_shape", "color_match", "find_ellipse", "sharpness", "color_segment", "classify", "affine_transform",
    "polar_unwrap", "image_combine", "fixture_npoint", "calibrate_npoint", "construct", "bead", "data_analysis",
    "ocr_auto", "text_detect",
];
pub fn run(t: &Tool, img: &Mat, c: &mut Ctx) -> PyResult<ToolResult> {
    match t.ty.as_str() {
        "align" => align::run(t, img, c),
        "count_template" => count::count_template(t, img, c),
        "count_blob" => count::count_blob(t, img, c),
        "presence" => count::presence(t, img, c.fx(), c),
        "color_classify" => color::color_classify(t, img, c),
        "led_glow" => color::led_glow(t, img, c),
        "defect_diff" => defect::defect_diff(t, img, c),
        "measure_length" => measure::measure_length(t, img, c),
        "calibrate_scale" => measure::calibrate_scale(t, img, c),
        "find_line" => geometry::find_line(t, img, c),
        "find_circle" => geometry::find_circle(t, img, c),
        "histogram" => geometry::histogram(t, img, c),
        "distance" => geometry::distance(t, c),
        "caliper" => geometry::caliper(t, img, c),
        "image_process" => images::image_process(t, img, c),
        "affine_transform" => images::affine_transform(t, img, c),
        "polar_unwrap" => images::polar_unwrap(t, img, c),
        "image_combine" => images::image_combine(t, img, c),
        "results_analysis" => analysis::results_analysis(t, c),
        "intersect" => analysis::intersect(t, c),
        "fit_shape" => analysis::fit_shape(t, c),
        "color_match" => analysis::color_match(t, img, c),
        "find_ellipse" => more::find_ellipse(t, img, c),
        "sharpness" => more::sharpness(t, img, c),
        "color_segment" => more::color_segment(t, img, c),
        "fixture_npoint" => construct::fixture_npoint(t, c),
        "calibrate_npoint" => construct::calibrate_npoint(t, c),
        "construct" => construct::construct(t, c),
        "bead" => construct::bead(t, img, c),
        "data_analysis" => construct::data_analysis(t, c),
        "ocr" | "ocr_auto" | "text_detect" => text::ocr(t, img, c),
        "ocv" => text::ocv(t, img, c),
        "code_read" => text::code_read(t, img, c),
        "yolo_detect" => models::yolo_detect(t, img, c),
        "yolo_defect" => models::yolo_defect(t, img, c),
        "anomaly" => models::anomaly(t, img, c),
        "classify" => models::classify(t, img, c),
        "trained_surface" => learned::trained_surface(t, img, c),
        // a check that did not run must never look like one that passed
        other => Ok(ToolResult::error(t, format!("the check type {other} is not known"))),
    }
}
