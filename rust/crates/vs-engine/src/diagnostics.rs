//! Is the picture good enough, and is the recipe robust?
//!
//! Most "it worked yesterday" failures are focus creeping, exposure clipping
//! or motion blur, not the recipe. And a check that passes at 0.71 against
//! 0.70 is not passing: it is about to start failing now and then.
use crate::exposure::part_of;
use crate::py::{float, r};
use crate::PyResult;
use serde_json::{json, Value};
use vs_core::py::sum;
use vs_cv::{np, ops, Mat};

/// Where a check keeps its pass mark, and whether the score must stay above.
fn pass_mark(ty: &str) -> Option<(&'static str, bool)> {
    Some(match ty {
        "align" | "presence" | "count_template" => ("min_score", true),
        "ocr" | "ocv" => ("min_confidence", true),
        "yolo_detect" | "yolo_defect" => ("confidence", true),
        "anomaly" => ("threshold", false),
        _ => return None,
    })
}
/// A margin under this share of the mark is fragile.
const THIN: f64 = 0.10;

/// Measurements of a picture and what they mean, in words.
pub fn picture(img: &Mat, roi: Option<[f64; 4]>) -> PyResult<Value> {
    if img.is_empty() {
        return Ok(json!({"ok": false, "findings": [["error", "No image to check."]], "metrics": {}}));
    }
    let gray = ops::gray(&part_of(img, roi))?;
    let all = gray.to_vec::<u8>();
    let g = gray.to_f32();
    let share = |f: fn(u8) -> bool| all.iter().filter(|v| f(**v)).count() as f64 / all.len() as f64 * 100.0;
    // Sharpness against contrast: a dark picture has weak edges too, and must
    // not send someone to refocus the lens.
    let edges = np::var(&ops::laplacian_f64(&gray)?.to_vec::<f64>(), 0);
    let spread = np::var(&all.iter().map(|v| *v as f64).collect::<Vec<_>>(), 0);
    let focus = if spread < 1e-6 { 0.0 } else { edges / spread };
    let flat = g.to_vec::<f32>();
    let (mean, std) = (np::mean(&flat) as f64, np::std(&flat, 0) as f64);
    let (white, black) = (share(|v| v >= 254), share(|v| v <= 1));
    // the middle 98 %: one hot pixel decides nothing
    let span = np::percentile_u8(&all, 99.0) - np::percentile_u8(&all, 1.0);
    // a smeared picture loses its edges along the way it moved
    let strength = |dx: i32, dy: i32| -> PyResult<f64> {
        Ok(np::mean(&ops::sobel(&g, dx, dy)?.to_vec::<f32>().iter().map(|v| v.abs()).collect::<Vec<_>>()) as f64)
    };
    let (ex, ey) = (strength(1, 0)?, strength(0, 1)?);
    let ratio = if ex.min(ey) > 0.0 { ex.max(ey) / ex.min(ey).max(1e-6) } else { 1.0 };

    let mut f: Vec<(&str, String)> = vec![];
    if span < 25.0 {
        f.push(("warn", "Contrast is too low to assess focus. Fix the lighting or exposure first, then re-check.".into()));
    } else if focus < 0.02 {
        f.push(("bad", format!("Image is out of focus ({focus:.3}). Nothing downstream will be reliable until this is fixed.")));
    } else if focus < 0.06 {
        f.push(("warn", format!("Focus is soft ({focus:.3}). Fine defects and small text will be unreliable.")));
    }
    if white > 2.0 {
        f.push(("bad", format!("{white:.1}% of pixels are pure white. Detail is being destroyed in the highlights - reduce exposure or lighting.")));
    } else if white > 0.5 {
        f.push(("warn", format!("{white:.1}% of pixels are clipped white.")));
    }
    if black > 5.0 {
        f.push(("warn", format!("{black:.1}% of pixels are pure black. Anything in shadow is invisible to the tools.")));
    }
    if mean < 40.0 {
        f.push(("warn", format!("Image is very dark (mean {mean:.0}). Raise exposure or add light rather than gain, which adds noise.")));
    } else if mean > 215.0 {
        f.push(("warn", format!("Image is very bright (mean {mean:.0}).")));
    }
    if span < 40.0 {
        f.push(("bad", format!("Very low contrast (range {span:.0} of 255). Thresholding and edge finding will both be unstable.")));
    } else if span < 80.0 {
        f.push(("warn", format!("Low contrast (range {span:.0} of 255).")));
    }
    if ratio > 2.5 {
        let way = if ex < ey { "horizontally" } else { "vertically" };
        f.push(("warn", format!("Detail is smeared {way} (anisotropy {ratio:.1}). This usually means motion blur - shorten exposure or trigger on a stationary part.")));
    }
    if f.is_empty() {
        f.push(("good", "Image quality looks fine for inspection.".into()));
    }
    Ok(json!({"ok": !f.iter().any(|f| f.0 == "bad"), "findings": f, "metrics": {
        "focus": r(edges, 1), "focus_normalised": r(focus, 4), "mean_brightness": r(mean, 1), "contrast_std": r(std, 1), "dynamic_range": r(span, 1),
        "clipped_highlights_pct": r(white, 2), "clipped_shadows_pct": r(black, 2), "gradient_anisotropy": r(ratio, 2)}}))
}

fn list<'a>(v: &'a Value, k: &str) -> impl Iterator<Item = &'a Value> {
    v.get(k).and_then(Value::as_array).into_iter().flatten()
}
fn number(v: &Value, k: &str) -> f64 {
    v.get(k).and_then(Value::as_f64).unwrap_or(0.0)
}
/// How close each check of a result was to its own pass mark, the closest
/// first.
pub fn margins(result: &Value, recipe: &Value) -> Vec<Value> {
    let mut rows: Vec<(f64, Value)> = list(result, "tools").filter_map(|t| {
        let spec = list(recipe, "tools").filter(|s| s["id"] == t["tool_id"]).last();
        let ty = spec.map_or(&t["type"], |s| &s["type"]).as_str()?;
        let (key, above) = pass_mark(ty)?;
        let mark = spec?.get("params")?.get(key).filter(|m| !m.is_null()).and_then(|m| float(m).ok())?;
        let score = number(t, "score");
        let margin = if above { score - mark } else { mark - score };
        let share = if mark != 0.0 { margin / mark } else { 0.0 };
        let verdict = if margin < 0.0 { "failing" } else if share < THIN { "fragile" } else { "healthy" };
        Some((vs_core::pyjson::round(share, 3), json!({"tool_id": t["tool_id"], "type": ty, "score": r(score, 4), "threshold": r(mark, 4), "margin": r(margin, 4),
                                "relative": r(share, 3), "verdict": verdict, "status": t["status"]})))
    }).collect();
    rows.sort_by(|a, b| a.0.total_cmp(&b.0));
    rows.into_iter().map(|r| r.1).collect()
}
/// Where the time went, the slowest check first.
pub fn timing(result: &Value) -> Value {
    let all: Vec<&Value> = list(result, "tools").collect();
    let given = number(result, "total_ms");
    let total = if given != 0.0 { given } else { sum(all.iter().map(|t| number(t, "ms"))) };
    let mut rows: Vec<Value> = all.iter().map(|t| {
        let ms = number(t, "ms");
        json!({"tool_id": t["tool_id"], "ms": r(ms, 2), "pct": if total != 0.0 { r(100.0 * ms / total, 1) } else { json!(0.0) }})
    }).collect();
    rows.sort_by(|a, b| number(b, "ms").total_cmp(&number(a, "ms")));
    json!({"total_ms": r(total, 2), "rows": rows})
}
/// Which scores wander over several good parts, the widest first: one that
/// swings will some day swing past its mark.
pub fn stability(results: &[Value]) -> Vec<Value> {
    let mut by: Vec<(&Value, Vec<f64>)> = vec![];
    for t in results.iter().flat_map(|q| list(q, "tools")) {
        match by.iter_mut().find(|b| *b.0 == t["tool_id"]) {
            Some(b) => b.1.push(number(t, "score")),
            None => by.push((&t["tool_id"], vec![number(t, "score")])),
        }
    }
    let mut rows: Vec<Value> = by.iter().filter(|b| b.1.len() > 1).map(|(id, v)| {
        let (low, high) = (v.iter().copied().fold(f64::INFINITY, f64::min), v.iter().copied().fold(f64::NEG_INFINITY, f64::max));
        json!({"tool_id": id, "n": v.len(), "mean": r(np::mean(v), 4), "min": r(low, 4), "max": r(high, 4), "spread": r(high - low, 4), "std": r(np::std(v, 0), 4)})
    }).collect();
    rows.sort_by(|a, b| number(b, "spread").total_cmp(&number(a, "spread")));
    rows
}
