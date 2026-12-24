//! LED colours, named by distance in Lab, and lit or not.
use crate::base::{verdict, Blob, Ctx, Graphic, Shared, Tool, ToolResult};
use crate::py::{self, r, truthy, Dict, Settings};
use crate::{PyErr, PyResult};
use serde_json::{json, Value};
use vs_cv::{np, ops, Mat};

/// Mean appearance of real LEDs, 8-bit Lab.
const SWATCHES: [(&str, [f32; 3]); 9] = [
    ("red", [115., 190., 172.]), ("green", [181., 67., 183.]), ("blue", [94., 168., 56.]),
    ("amber", [200., 145., 200.]), ("yellow", [218., 114., 204.]), ("white", [236., 128., 129.]),
    ("cyan", [210., 92., 118.]), ("magenta", [150., 200., 90.]), ("off", [30., 129., 128.]),
];
/// Drive current moves lightness a long way and hue barely.
const L_WEIGHT: f64 = 0.5;

fn distance(a: [f32; 3], b: [f32; 3], l: f64) -> f64 {
    let d = [(a[0] - b[0]) * l as f32, (a[1] - 128.0) - (b[1] - 128.0), (a[2] - 128.0) - (b[2] - 128.0)];
    np::norm(&d) as f64
}
fn median3(px: &[[u8; 3]]) -> [f32; 3] {
    std::array::from_fn(|k| np::median_u8(&px.iter().map(|p| p[k]).collect::<Vec<_>>()) as f32)
}
fn pixels(m: &Mat) -> Vec<[u8; 3]> {
    (0..m.rows()).flat_map(|y| m.row::<u8>(y).chunks_exact(3).map(|p| [p[0], p[1], p[2]])).collect()
}
/// One LED's colour. A lit LED is white at its centre whatever its colour:
/// the pixels that are not blown out are read, or the ring round them.
fn representative(img: &Mat, lab: &Mat, b: &Blob, clip: i64, halo: f64) -> [f32; 3] {
    let cut = |m: &Mat| pixels(&m.slice(b.y, b.y + b.h, b.x, b.x + b.w));
    let sub = cut(lab);
    if sub.is_empty() {
        return [0.0, 128.0, 128.0];
    }
    let top = |p: &[u8; 3]| *p.iter().max().expect("3 channels") as i64;
    let keep: Vec<[u8; 3]> = cut(img).iter().zip(&sub).filter(|(p, _)| top(p) < clip).map(|(_, l)| *l).collect();
    if keep.len() as f64 >= (0.05 * sub.len() as f64).max(12.0) {
        return median3(&keep);
    }
    let (cx, cy) = (b.x as f64 + b.w as f64 / 2.0, b.y as f64 + b.h as f64 / 2.0);
    let rad = b.w.max(b.h) as f64 * halo / 2.0;
    let (x0, x1) = ((cx - rad).max(0.0) as i64, (cx + rad).min(lab.cols() as f64) as i64);
    let (y0, y1) = ((cy - rad).max(0.0) as i64, (cy + rad).min(lab.rows() as f64) as i64);
    let ring: Vec<[u8; 3]> = pixels(&img.slice(y0, y1, x0, x1)).iter().zip(pixels(&lab.slice(y0, y1, x0, x1)))
        .filter(|(p, _)| top(p) < clip && top(p) > 40).map(|(_, l)| l).collect();
    median3(if ring.len() >= 12 { &ring } else { &sub })
}

fn blobs(t: &Tool, c: &Ctx) -> PyResult<Option<Vec<Blob>>> {
    match t.p.raw("source").map(py::str_of).and_then(|s| c.share.get(&s)) {
        None => Ok(None),
        Some(Shared::Blobs(b)) => Ok(Some(b.clone())),
        Some(_) => Err(PyErr::typ("string indices must be integers, not 'str'")),
    }
}
fn boxed(b: &Blob, st: &str, label: &str) -> Graphic {
    let (x, y) = (b.x as f64, b.y as f64);
    Graphic::new("rect", vec![[x, y], [x + b.w as f64, y + b.h as f64]], st, label)
}
fn list(p: &Dict, k: &str) -> Vec<Value> {
    p.raw(k).and_then(Value::as_array).cloned().unwrap_or_default()
}
fn share_failed(fails: usize, found: usize) -> f64 {
    1.0 - (fails as f64 / found.max(1) as f64).min(1.0)
}

pub fn color_classify(t: &Tool, img: &Mat, c: &mut Ctx) -> PyResult<ToolResult> {
    let Some(blobs) = blobs(t, c)? else {
        let s = t.p.raw("source").map_or("None".into(), py::str_of);
        return Ok(ToolResult::error(t, format!("no blobs from source '{s}' — run a count_blob first")));
    };
    let mut known: Vec<(String, [f32; 3])> = SWATCHES.iter().map(|(k, v)| (k.to_string(), *v)).collect();
    for (k, v) in t.p.raw("swatches").and_then(Value::as_object).into_iter().flatten() {
        let v: Vec<f32> = v.as_array().into_iter().flatten().map(|x| py::float(x).map(|x| x as f32)).collect::<PyResult<_>>()?;
        let v: [f32; 3] = v.try_into().map_err(|_| PyErr::value("a swatch needs three numbers"))?;
        match known.iter_mut().find(|(q, _)| q == k) {
            Some(q) => q.1 = v,
            None => known.push((k.clone(), v)),
        }
    }
    let expect = list(&t.p, "expect");
    let max_de = t.p.num("deltaE_max", 28.0)?;
    let lw = t.p.given("lightness_weight").map_or(Ok(L_WEIGHT), py::float)?;
    let lab = ops::cvt(img, ops::BGR2LAB)?;
    let (halo, clip) = (t.p.num("halo", 1.8)?, t.p.whole("clip_level", 250)?);
    let (mut found, mut g, mut fails) = (vec![], vec![], vec![]);
    for (i, b) in blobs.iter().enumerate() {
        if lab.slice(b.y, b.y + b.h, b.x, b.x + b.w).is_empty() {
            continue;
        }
        let med = representative(img, &lab, b, clip, halo);
        let (mut name, mut de) = (&known[0].0, distance(med, known[0].1, lw));
        for (k, v) in &known[1..] {
            let d = distance(med, *v, lw);
            if d < de {
                (name, de) = (k, d);
            }
        }
        let want = expect.get(i).cloned().unwrap_or(Value::Null);
        let ok = de <= max_de && (want.is_null() || want.as_str() == Some(name));
        if !ok {
            let w = if truthy(Some(&want)) { format!(" (want {})", py::str_of(&want)) } else { String::new() };
            fails.push(format!("#{} {name}{w} dE={de:.0}", i + 1));
        }
        found.push(json!({"index": i + 1, "color": name, "deltaE": r(de, 1), "expected": want, "ok": ok}));
        g.push(boxed(b, verdict(ok), name));
    }
    let mut st = verdict(fails.is_empty());
    if !expect.is_empty() && blobs.len() != expect.len() {
        st = "fail";
        fails.push(format!("{} LEDs vs {} expected", blobs.len(), expect.len()));
    }
    Ok(ToolResult::new(t, st, share_failed(fails.len(), found.len())).values(json!({"leds": found})).draw(g)
        .why(fails.join("; ")))
}

pub fn led_glow(t: &Tool, img: &Mat, c: &mut Ctx) -> PyResult<ToolResult> {
    let mut cut = None;
    let blobs = match blobs(t, c)? {
        Some(b) => b,
        None => {
            let k = t.crop(img, c.fx())?;
            let b = Blob { x: k.ox, y: k.oy, w: k.patch.cols() as i64, h: k.patch.rows() as i64, area: 0, cx: 0.0, cy: 0.0 };
            cut = k.m;
            vec![b]
        }
    };
    let hsv = ops::cvt(img, ops::BGR2HSV)?;
    let (v_on, s_on) = (t.p.num("v_on", 140.0)?, t.p.num("s_on", 60.0)?);
    let expect = list(&t.p, "expect_state");
    let (mut out, mut g, mut fails, mut lit_n) = (vec![], vec![], vec![], 0);
    let on = |b: bool| if b { "on" } else { "off" };
    for (i, b) in blobs.iter().enumerate() {
        let p = pixels(&hsv.slice(b.y, b.y + b.h, b.x, b.x + b.w));
        if p.is_empty() {
            continue;
        }
        let ch = |k: usize| p.iter().map(|q| q[k]).collect::<Vec<u8>>();
        let (v, s) = (np::percentile_u8(&ch(2), 90.0), np::percentile_u8(&ch(1), 60.0));
        let lit = v >= v_on && s >= s_on;
        let want = expect.get(i).is_none_or(|e| truthy(Some(e)));
        let ok = lit == want;
        lit_n += lit as usize;
        if !ok {
            fails.push(format!("#{} {}, want {}", i + 1, on(lit), on(want)));
        }
        out.push(json!({"index": i + 1, "lit": lit, "v": r(v, 1), "s": r(s, 1), "ok": ok}));
        g.push(boxed(b, verdict(ok), on(lit)));
    }
    let mut res = ToolResult::new(t, verdict(fails.is_empty()), share_failed(fails.len(), out.len()))
        .values(json!({"leds": out, "lit_count": lit_n})).draw(g).why(fails.join("; "));
    res.cut = cut;
    Ok(res)
}
