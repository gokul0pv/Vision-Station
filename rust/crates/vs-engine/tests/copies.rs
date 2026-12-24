//! One network asked by eight threads at once: each gets the answer to its own
//! question, the same as when it is asked alone (infer.rs `Copies`).
use std::path::Path;
use vs_engine::infer;

#[test]
fn threads_get_their_own_answers() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    std::env::set_var("VS_HOME", &root);
    std::env::set_var("VS_DEVICE", "CPU");
    let m = infer::load(&root.join("models/ocr/rec_small.onnx"), false).unwrap();
    // widths differ too, as those of printed lines do
    let of = |k: usize| {
        let w = 96 + 32 * (k % 4);
        let x: Vec<f32> = (0..3 * 48 * w).map(|i| ((i * (k + 3)) % 255) as f32 / 127.5 - 1.0).collect();
        let a = m.run([1, 3, 48, w], &x).unwrap().remove(0);
        (a.shape, a.data)
    };
    let alone: Vec<_> = (0..8).map(of).collect();
    assert!(alone[0] != alone[4], "the questions differ");
    std::thread::scope(|s| {
        for k in 0..8 {
            let (of, alone) = (&of, &alone);
            s.spawn(move || for n in 0..12 {
                let q = (k + n) % 8;
                assert!(of(q) == alone[q], "thread {k}, question {q}");
            });
        }
    });
}
