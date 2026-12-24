//! By hand, on a nearly full disk: `full_disk <folder>`. What is there stays
//! whole, what does not fit is said.
use serde_json::json;
use std::{path::PathBuf, sync::Arc, time::Duration};
use vs_cv::{ops, Mat};
use vs_engine::{imio, ResultImageWriter};

fn picture(seed: u32, side: usize) -> Mat {
    let mut n = seed;
    let v: Vec<u8> = (0..side * side * 3).map(|_| { n = n.wrapping_mul(1_103_515_245).wrapping_add(12_345); (n >> 16) as u8 }).collect();
    Mat::from_slice(side, side, 3, &v)
}
fn main() {
    let d = PathBuf::from(std::env::args().nth(1).expect("a folder on a small disk"));
    let at = d.join("reference.png");
    println!("reference: {:?}", imio::save(&at, &picture(1, 400), &[], None));
    let first = imio::imread(&at, ops::IMREAD_COLOR).unwrap().to_vec::<u8>();
    let w = ResultImageWriter::default();
    w.on_failed(|why| println!("told: {why}"));
    w.configure(json!({"folder": d, "format": "png", "clean_good": false, "annotated": false, "original": true}).as_object().unwrap());
    for k in 0..12 {
        w.submit(Some(&picture(k, 600)), Arc::new(json!({"verdict": "PASS", "tools": []})), &format!("j{k}"), None);
        w.flush(Duration::from_secs(20));
    }
    println!("written {}", w.written());
    println!("a new reference: {:?}", imio::save(&at, &picture(2, 1200), &[], None));
    assert!(imio::imread(&at, ops::IMREAD_COLOR).unwrap().to_vec::<u8>() == first, "the old reference is damaged");
    println!("the old reference is whole");
}
