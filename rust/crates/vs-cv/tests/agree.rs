//! Every answer Python's OpenCV and numpy gave (tools/record_cv.py) again,
//! bit for bit, except the few listed in `close`: solutions of equations,
//! which numpy takes from a linear-algebra library of its own.
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use vs_cv::{np, ops::*, Depth, Mat};

fn crc(d: &[u8]) -> u32 {
    let mut c = !0u32;
    for b in d {
        c ^= *b as u32;
        for _ in 0..8 {
            c = if c & 1 == 1 { c >> 1 ^ 0xEDB8_8320 } else { c >> 1 };
        }
    }
    !c
}
fn bytes<T: vs_cv::Elem, const N: usize>(m: &Mat, f: impl Fn(T) -> [u8; N]) -> Vec<u8> {
    m.to_vec::<T>().into_iter().flat_map(f).collect()
}
fn sig(m: &Mat) -> Value {
    let (ty, b) = if m.depth_is(Depth::U8) {
        ("uint8", m.to_vec::<u8>())
    } else if m.depth_is(Depth::F32) {
        ("float32", bytes(m, f32::to_le_bytes))
    } else if m.depth_is(Depth::I32) {
        ("int32", bytes(m, i32::to_le_bytes))
    } else {
        ("float64", bytes(m, f64::to_le_bytes))
    };
    let mut shape = format!("{}x{}", m.rows(), m.cols());
    if m.is_colour() {
        shape += &format!("x{}", m.channels());
    }
    json!(format!("{shape} {ty} {:08x}", crc(&b)))
}
fn f(v: &Value) -> f64 {
    v.as_f64().unwrap()
}
fn fs(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(f).collect()
}
fn quad(v: &Value) -> [Pt; 4] {
    std::array::from_fn(|i| [f(&v[i][0]) as f32, f(&v[i][1]) as f32])
}
fn affine(v: &Value) -> Affine {
    std::array::from_fn(|r| std::array::from_fn(|c| f(&v[r][c])))
}
fn wide(v: &[f32]) -> Vec<f64> {
    v.iter().map(|x| *x as f64).collect()
}

fn answer(name: &str, a: &[Value], pics: &HashMap<String, Mat>) -> Value {
    let p = || &pics[a[0].as_str().unwrap()];
    let n = |i: usize| a[i].as_i64().unwrap() as i32;
    let g = || gray(p()).unwrap();
    let roi = || p().roi(n(1) as usize, n(2) as usize, n(3) as usize, n(4) as usize);
    match name {
        "decode" => sig(p()),
        "gray" => sig(&g()),
        "cvt" => sig(&cvt(p(), n(1)).unwrap()),
        "lab2bgr" => sig(&cvt(&cvt(p(), BGR2LAB).unwrap(), LAB2BGR).unwrap()),
        "gauss" => sig(&gaussian(p(), n(1), n(1)).unwrap()),
        "gauss_g" => sig(&gaussian(&g(), n(1), n(1)).unwrap()),
        "gauss_f" => sig(&gaussian(&g().to_f32(), n(1), n(1)).unwrap()),
        "median" => sig(&median_blur(p(), n(1)).unwrap()),
        "morph" => sig(&morph(p(), n(1), &element(SHAPE_ELLIPSE, n(2), n(2)).unwrap(), n(3)).unwrap()),
        "clahe" => sig(&clahe(&g(), f(&a[1])).unwrap()),
        "otsu" => {
            let (t, m) = threshold(&g(), 0.0, 255.0, THRESH_OTSU).unwrap();
            json!([t, sig(&m)])
        }
        "adaptive" => sig(&adaptive(&g(), n(1), f(&a[2])).unwrap()),
        "sobel" => {
            let g = g().to_f32();
            sig(&magnitude(&sobel(&g, 1, 0).unwrap(), &sobel(&g, 0, 1).unwrap()).unwrap())
        }
        "laplacian" => sig(&laplacian(&g().to_f32()).unwrap()),
        "divide" => sig(&divide(&g(), &gaussian(&g(), 51, 51).unwrap(), 128.0).unwrap()),
        "resize" => sig(&resize(p(), n(1), n(2), n(3)).unwrap()),
        "rescale" => sig(&rescale(&g(), f(&a[1]), n(2)).unwrap()),
        "warp" => sig(&warp_affine(p(), &affine(&a[1]), n(2), n(3), n(4), n(5)).unwrap()),
        "perspective" => {
            let (q, d) = (quad(&a[1]), quad(&a[2]));
            let m = perspective_from(&q, &d).unwrap();
            let w = warp_perspective(p(), &m, 131, 90, LINEAR, BORDER_CONSTANT).unwrap();
            json!([m.concat(), sig(&w), wide(&through(&q, &m).unwrap().concat())])
        }
        "roi_gauss" => sig(&gaussian(&roi(), 9, 9).unwrap()),
        "roi_median" => sig(&median_blur(&roi(), 5).unwrap()),
        "roi_morph" => sig(&morph(&roi(), OPEN, &ones(5), 1).unwrap()),
        "roi_sobel" => sig(&sobel(&gray(&roi()).unwrap().to_f32(), 1, 0).unwrap()),
        "match" => {
            let g = g();
            let r = match_template(&g, &g.roi(50, 40, 45, 35), n(1)).unwrap();
            let m = min_max(&r).unwrap();
            json!([sig(&r), m.min, m.max, m.min_at, m.max_at])
        }
        "components" => {
            let c = components(&threshold(&g(), 0.0, 255.0, THRESH_OTSU).unwrap().1).unwrap();
            json!([sig(&c.labels), c.stats.concat(), c.centres.concat()])
        }
        "contour" => {
            let cs = contours(&threshold(&g(), 0.0, 255.0, THRESH_OTSU).unwrap().1).unwrap();
            assert_eq!(cs.len() as i32, n(2));
            let c = &cs[n(1) as usize];
            let raw: Vec<u8> = c.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
            let pf: Vec<Pt> = c.iter().map(|q| [q[0] as f32, q[1] as f32]).collect();
            let e = (c.len() >= 6).then(|| wide(&fit_ellipse(&pf).unwrap()));
            json!([crc(&raw), contour_area(c).unwrap(), wide(&min_area_rect(c).unwrap()), bounding_rect(c).unwrap(), e])
        }
        "inrange" => sig(&in_range(&cvt(p(), BGR2HSV).unwrap(), [10., 60., 40.], [90., 255., 255.]).unwrap()),
        "eigen" => sig(&min_eigen(&g(), 5).unwrap()),
        "draw" => {
            let mut d = p().clone();
            rectangle(&mut d, [10, 12], [90, 70], [255., 111., 31.], 3, LINE_AA).unwrap();
            line(&mut d, [5, 5], [150, 99], [0., 200., 9.], 2, LINE_AA).unwrap();
            polylines(&mut d, &[[9, 80], [60, 90], [40, 130]], true, [4., 5., 250.], 2, LINE_AA).unwrap();
            circle(&mut d, [100, 80], 33, [1., 2., 3.], 2, LINE_AA).unwrap();
            marker(&mut d, [120, 40], [9., 99., 199.], 18, 2).unwrap();
            fill_poly(&mut d, &[[150, 20], [180, 30], [160, 60]], [77., 66., 55.]).unwrap();
            put_text(&mut d, "OK  12.5 mm", [12, 60], 0.73, [255.; 3], 2).unwrap();
            sig(&d)
        }
        "text_size" => json!(text_size(a[0].as_str().unwrap(), f(&a[1]), n(2)).unwrap()),
        "sift" => {
            let (k, d) = sift(&g(), n(1)).unwrap();
            json!([sig(&d), wide(&k[..k.len().min(50)].concat()), k.len()])
        }
        "pose" => {
            let g = g();
            let g2 = warp_affine(&g, &affine(&a[1]), g.cols() as i32, g.rows() as i32, LINEAR, BORDER_REPLICATE).unwrap();
            let ((k1, d1), (k2, d2)) = (sift(&g, 800).unwrap(), sift(&g2, 800).unwrap());
            let good: Vec<Match> = knn2(&d1, &d2).unwrap().into_iter()
                .filter(|m| m.second.is_some_and(|s| (m.distance as f64) < 0.75 * s as f64)).collect();
            let s: Vec<Pt> = good.iter().map(|m| k1[m.query]).collect();
            let d: Vec<Pt> = good.iter().map(|m| k2[m.train]).collect();
            let (m, inl) = affine_partial(&s, &d, RANSAC, 4.0).unwrap().unwrap();
            let (h, hin) = homography(&s, &d, 2.0).unwrap().unwrap();
            let w = ecc(&g, &g2, m.map(|r| r.map(|v| v as f32)), 30, 1e-5).unwrap();
            let count = |v: &[bool]| v.iter().filter(|x| **x).count();
            json!([good.len(), m.concat(), count(&inl), h.concat(), count(&hin), wide(&w.concat())])
        }
        "absdiff" => sig(&absdiff(p(), &pics["b"]).unwrap()),
        "weighted" => sig(&add_weighted(p(), 2.0, &pics["b"], -1.0, 0.0).unwrap()),
        "f32" => {
            let v: Vec<f32> = fs(&a[0]).iter().map(|x| *x as f32).collect();
            let idx: Vec<u8> = np::argsort(&v).iter().flat_map(|i| (*i as i64).to_le_bytes()).collect();
            let gr = (v.len() > 1 && v.len() < 40).then(|| wide(&np::gradient(&v)));
            json!([np::sum(&v) as f64, np::mean(&v) as f64, np::std(&v, 0) as f64, np::median_f32(&v) as f64,
                   np::percentile_f32(&v, 99.5) as f64, np::percentiles_f32(&v, &[10., 90.]), gr, crc(&idx)])
        }
        "f64" => {
            let v = fs(&a[0]);
            json!([np::sum(&v), np::mean(&v), np::std(&v, 0), (v.len() > 1).then(|| np::std(&v, 1)), np::median_f64(&v)])
        }
        "u8" => {
            let v: Vec<u8> = fs(&a[0]).iter().map(|x| *x as u8).collect();
            let m = Mat::from_slice(1, v.len(), 1, &v);
            json!([np::mean_u8(&m), np::std_u8(&m), np::median_u8(&v), np::percentile_u8(&v, 90.), np::percentile_u8(&v, 60.)])
        }
        "linspace" => json!(np::linspace(f(&a[0]), f(&a[1]), n(2) as usize)),
        "arange" => json!(np::arange(f(&a[0]), f(&a[1]), f(&a[2]))),
        "rng" => {
            let mut r = np::Rng::seed0();
            json!((0..400usize).map(|i| {
                let (n, k) = (3 + i % 40, 2 + i % 2);
                let c = r.choose(n, k);
                json!([n, k, c, (0..4).map(|j| r.below(1 + j)).collect::<Vec<_>>()])
            }).collect::<Vec<_>>())
        }
        "svd" => {
            let p: Vec<[f64; 2]> = a[0].as_array().unwrap().iter().map(|r| [f(&r[0]), f(&r[1])]).collect();
            json!(np::main_direction(&p))
        }
        _ => panic!("no answer for {name}"),
    }
}

/// Answers from numpy's own linear algebra: equal to 12 digits.
fn close(name: &str) -> f64 {
    if name == "svd" { 1e-9 } else { 0.0 }
}
fn same(a: &Value, b: &Value, tol: f64) -> bool {
    match (a, b) {
        (Value::Array(x), Value::Array(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| same(p, q, tol)),
        (Value::Number(x), Value::Number(y)) => (x.as_f64().unwrap() - y.as_f64().unwrap()).abs() <= tol,
        _ => a == b,
    }
}

#[test]
fn same_as_python() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/cases/");
    let pics: HashMap<String, Mat> = ["a", "b", "c"].iter()
        .map(|k| (k.to_string(), imdecode(&std::fs::read(format!("{dir}{k}.png")).unwrap(), IMREAD_COLOR).unwrap()))
        .collect();
    let text = std::fs::read_to_string(format!("{dir}cv.jsonl")).unwrap();
    let (mut total, mut bad): (usize, BTreeMap<String, (usize, String)>) = (0, BTreeMap::new());
    for l in text.lines() {
        let c: Value = serde_json::from_str(l).unwrap();
        let name = c["fn"].as_str().unwrap();
        let args = c["args"].as_array().unwrap();
        let got = answer(name, args, &pics);
        total += 1;
        if !same(&got, &c["out"], close(name)) {
            let e = bad.entry(name.to_string()).or_insert_with(|| {
                let cut = |v: &Value| v.to_string().chars().take(300).collect::<String>();
                (0, format!("{}\n   rust   {}\n   python {}", cut(&c["args"]), cut(&got), cut(&c["out"])))
            });
            e.0 += 1;
        }
    }
    for (k, (n, first)) in &bad {
        println!("{k}: {n} differ, first {first}");
    }
    println!("{total} answers compared, {} differ", bad.values().map(|v| v.0).sum::<usize>());
    assert!(bad.is_empty() && total > 500);
}
