//! Compiles the bridge and links the static OpenCV in third_party/opencv
//! (tools/build_opencv.sh, on Windows tools/build_opencv.bat), or the one
//! VS_OPENCV_DIR names.
use std::path::{Path, PathBuf};

fn libs(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let n = e.file_name().into_string().ok()?;
            if let Some(s) = n.strip_suffix(".a") {
                return Some(s.strip_prefix("lib").unwrap_or(s).to_string());
            }
            n.strip_suffix(".lib").map(str::to_string)
        })
        .collect();
    v.sort();
    v
}

fn main() {
    let here = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let target = |what: &str| std::env::var(format!("CARGO_CFG_TARGET_{what}")).unwrap_or_default();
    println!("cargo:rerun-if-changed=src/bridge.cpp");
    println!("cargo:rerun-if-env-changed=VS_OPENCV_DIR");
    let root = std::env::var("VS_OPENCV_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| here.join("../../third_party/opencv"));
    let include = root.join("include/opencv5");
    assert!(
        include.exists(),
        "OpenCV not found in {}: run tools/build_opencv.sh (on Windows tools\\build_opencv.bat) first",
        root.display()
    );
    let mut bridge = cc::Build::new();
    if target("ENV") == "msvc" {
        // the bridge catches OpenCV's exceptions; without this nothing is unwound
        bridge.flag("/EHsc");
    }
    bridge
        .cpp(true)
        .std("c++17")
        .include(&include)
        .file("src/bridge.cpp")
        .opt_level(2)
        .warnings(false)
        .compile("vs_cv_bridge");
    let (lib, third) = (root.join("lib"), root.join("lib/opencv5/3rdparty"));
    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-search=native={}", third.display());
    // dependants before what they depend on
    let order = [
        "wechat_qrcode", "dnn_superres", "calib", "stereo", "objdetect", "video", "videoio",
        "features", "photo", "dnn", "imgcodecs", "imgproc", "geometry", "flann", "core",
    ];
    let have = libs(&lib);
    for m in order {
        if let Some(l) = have.iter().find(|l| {
            l.strip_prefix("opencv_").is_some_and(|r| r.trim_end_matches(char::is_numeric) == m)
        }) {
            println!("cargo:rustc-link-lib=static={l}");
        }
    }
    let mut rest = libs(&third);
    // the HAL glue before the kernels it calls
    rest.sort_by_key(|l| match l.as_str() {
        "tegra_hal" | "kleidicv_hal" => 0,
        "kleidicv_thread" => 1,
        "libtiff" => 2,
        "zlib" => 9,
        _ => 5,
    });
    for l in rest {
        println!("cargo:rustc-link-lib=static={l}");
    }
    if target("OS") == "windows" {
        // what OpenCV's own Windows build links, and what the DLL imports of the
        // Python app's cv2.pyd name (DirectShow cameras: ole32, oleaut32, uuid)
        for l in ["advapi32", "comctl32", "gdi32", "ole32", "oleaut32", "setupapi", "shell32", "user32",
                  "uuid", "ws2_32", "wsock32"] {
            println!("cargo:rustc-link-lib=dylib={l}");
        }
    }
    if target("OS") == "macos" {
        println!("cargo:rustc-link-lib=c++");
        for f in ["Accelerate", "AVFoundation", "Cocoa", "CoreGraphics", "CoreMedia", "CoreVideo",
                  "QuartzCore"] {
            println!("cargo:rustc-link-lib=framework={f}");
        }
    }
}
