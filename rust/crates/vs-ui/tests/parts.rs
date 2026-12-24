//! The helpers without a window: tree rows, chart lines, pictures, Qt's
//! filter texts, numbers as typed.
use std::collections::HashSet;
use vs_ui::{chart, exact, files, picture, rows, tree};

#[test]
fn tree_rows() {
    let n = |id: &str, children| tree::Node { id: id.into(), data: (), children };
    let nodes = [n("a", vec![n("b", vec![n("c", vec![])]), n("d", vec![])]), n("e", vec![])];
    let show = |open: &[&str]| {
        let open: HashSet<String> = open.iter().map(|s| s.to_string()).collect();
        tree::lines(&nodes, &open).iter().map(|l| format!("{}{}{}", l.node.id, l.depth, if l.open { "+" } else { "" })).collect::<Vec<_>>().join(" ")
    };
    assert_eq!(show(&[]), "a0 e0");
    assert_eq!(show(&["b"]), "a0 e0", "open under a closed one stays hidden");
    assert_eq!(show(&["a", "e"]), "a0+ b1 d1 e0", "one without children is never open");
    assert_eq!(show(&["a", "b"]), "a0+ b1+ c2 d1 e0");
}

#[test]
fn chart_lines() {
    assert_eq!(chart::line(&[0.0, 5.0, 10.0], 0.0, 10.0), "M0.0 1000.0L500.0 500.0L1000.0 0.0");
    assert_eq!(chart::line(&[1.0, f64::NAN, 30.0, -4.0], 0.0, 10.0), "M0.0 900.0M666.7 0.0L1000.0 1000.0", "a gap, and cut at the edges");
    assert_eq!(chart::line(&[2.0], 2.0, 2.0), "M0.0 1000.0");
    for (v, top) in [(0.0, 1.0), (0.03, 0.05), (1.0, 1.0), (1.01, 2.0), (4.9, 5.0), (5.0, 5.0), (70.0, 100.0), (f64::NAN, 1.0)] {
        assert!((chart::round_up(v) - top).abs() < 1e-12, "{v}: {}", chart::round_up(v));
    }
}

#[test]
fn pictures() {
    // two rows of two, one spare byte after each
    let p = picture::from_bgr(2, 2, 7, &[1, 2, 3, 4, 5, 6, 0, 7, 8, 9, 10, 11, 12]).to_rgb8().unwrap();
    assert_eq!(p.as_bytes(), [3, 2, 1, 6, 5, 4, 9, 8, 7, 12, 11, 10]);
    let g = picture::from_grey(2, 2, 3, &[1, 2, 0, 3, 4]).to_rgb8().unwrap();
    assert_eq!(g.as_bytes(), [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4]);
    let a = picture::from_rgba(1, 2, &[1, 2, 3, 4, 5, 6, 7, 8]).to_rgba8().unwrap();
    assert_eq!(a.as_bytes(), [1, 2, 3, 4, 5, 6, 7, 8]);
    for bad in [picture::from_bgr(2, 2, 7, &[0; 12]), picture::from_bgr(2, 2, 5, &[0; 99]), picture::from_grey(2, 2, 3, &[0; 4]), picture::from_rgba(1, 2, &[0; 7]), picture::from_bgr(0, 2, 7, &[0; 20])] {
        assert_eq!(bad.size().width, 0, "too few bytes give no picture");
    }
}

#[test]
fn filters() {
    let f = files::filters("Pictures (*.png *.jpg);;Setup (old) (*.vpkg);;All files (*)");
    let want = [("Pictures", vec!["png", "jpg"]), ("Setup (old)", vec!["vpkg"]), ("All files", vec!["*"])];
    assert_eq!(f.iter().map(|(n, e)| (n.as_str(), e.iter().map(String::as_str).collect::<Vec<_>>())).collect::<Vec<_>>(), want);
    assert!(files::filters("").is_empty());
}

#[test]
fn numbers_and_ranges() {
    assert_eq!([exact(0.7), exact(-12.34), exact(255.0)], [0.7, -12.34, 255.0]);
    // Shift upwards and downwards from the last one clicked; Ctrl takes one away again
    let m = slint::ModelRc::new(slint::VecModel::from(vec![false; 6]));
    let at = std::cell::Cell::new(0);
    let go = |i, c, s| { rows::select(&m, &at, i, c, s, |r| r); rows::selected(&m, |r| *r) };
    assert_eq!(go(3, false, false), [3]);
    assert_eq!(go(5, false, true), [3, 4, 5]);
    assert_eq!(go(1, false, true), [1, 2, 3], "from the same place as before");
    assert_eq!(go(2, true, false), [1, 3]);
    assert_eq!(go(4, false, true), [2, 3, 4]);
}
