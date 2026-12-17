# Vision Station in Rust: conversion roadmap

**Status:** proposal, 2026-12-17. Each phase gets its own implementation plan (writing-plans) when it starts.

**Goal:** Vision Station and Vision Result run as Rust programs with no Python runtime. They read the same project folders, recipes, `.vsp` packages and results, and every check gives the same verdict as today.

## What we already know (Vision Next and Vision Core, Nov 2026, removed 12-01)

| Finding | Number |
|---|---|
| Pure-Rust ports of the checks vs Python | 2,748 / 2,752 checks agreed on a line job (one OCR check differed) — not 100 % |
| Rust + official OpenCV DLL through a C bridge (`vsx_cv`) | 61,424 / 61,424 checks, 182 / 182 verdicts — 100 % |
| C++ port with numpy-exact maths (OpenBLAS, PCG64, argsort) | 61,424 / 61,424, all values and captions identical |
| Speed | Rust 0.65 s vs Python 2.8 s on a 172-check job, but the gain came from running checks **in parallel**. Python now does that too (1.12 s on the 28-thread line PC). Native single checks save about 0.2 s per picture. |
| Memory | Rust engine 210–240 MB vs Python engine 471 MB |
| Size | Rust exe 7.4 MB vs 582 MB zip today |
| Training | Already Rust (`vforge`, Vision on Rust); Ultralytics removed 12-07 |

**Lessons:** exactness needs the same OpenCV binary as Python (bridge, not a reimplementation). Speed is not the reason to convert: start-up, memory, one small exe, crash isolation and no Python runtime are. Your rule from 11-25 stands: **replace a part only where it agrees 100 %.**

## Target shape

```
VisionStation.exe (Rust, Slint UI)            VisionResult.exe (Rust)
   │  Run View, Build, History, Settings          │  same UI crate, results-only
   ├── vs-engine (crate)  recipes, 38 check types, Advanced apply, captions
   │      ├── vsx_cv.dll  (official OpenCV 4.10, C ABI, bit-identical to cv2)
   │      └── ort (onnxruntime-directml DLLs, as today)
   ├── vs-hw (crate)      Basler (PylonC), light COM7, scanner SR-1000, line TCP
   ├── vs-store (crate)   projects, recipes, .vsp, results.db (SQLite), pictures (AVIF/PNG)
   └── vforge.exe         training (exists)
```

UI: **Slint**, the same stack as Smart Screw Driver and Smart Torque Meter, with the Line console tokens from `design.py` as Slint globals. Vision Result's HTML could stay in a `wry` webview at first.

## Phases (each gated, each shippable, Python stays the fallback until the last phase)

### Phase 0: Contract and golden corpus (about 1 week)
- Write down the engine pipe protocol (`engine/host.py`: load, reload, inspect, release, stop → loaded, done, failed), the recipe JSON, the `.vsp` layout and the results.db schema.
- Golden corpus: saved pictures for every real job on the line plus the demo, with Python results cached per check (status, score, message, values, caption).
- Agreement harness (`agree`) from the earlier scratchpad scripts, moved into `tools/` and tests.
- **Gate:** Python vs Python on the corpus = 100 % (proves the harness).

### Phase 1: Rust engine behind the existing pipe (4–6 weeks)
- `vs-engine.exe` speaks the same protocol and shared memory as `engine/host.py`. The Python window doesn't change. `VS_ENGINE=rust|python`, with python as the default.
- Port in usage order: align, presence/count, OCR/OCV (PaddleOCR ONNX), colour, Advanced apply, then the rest. Unported check types are handed back to the Python host per check, so a job never fails over coverage.
- Reuse from git history (before 12-01): `vision_next/src/vsalign.rs`, `cvx.rs`, `cv/vsx_cv.cpp`, `src/sqlite.rs`; the C++ numpy-exact helpers as reference.
- **Gate:** 100 % status, score and message agreement on the corpus for every job. Then **shadow mode** on the line, where both engines run every board and differences are logged, for 2 weeks with zero verdict differences. Only then make Rust the default.

### Phase 2: Hardware and storage in Rust (2–3 weeks)
- `vs-hw`: PylonC by IP (GigE announce), light controller with hand-back and `on_close`, scanner, line TCP, firewall rule. Most of this existed in Vision Next station.rs.
- `vs-store`: results.db through rusqlite (bundled; GCC from winlibs or the portable MSVC are available now), AVIF writer, XML pickup/archive, dedupe of hard links.
- **Gate:** hardware tests with fakes, plus a supervised line session (camera, light open/close, scanner, XML).

### Phase 3: Vision Result in Rust (2 weeks)
- Smallest UI, operator-only. Rust shell (Slint, or the existing HTML in wry) over `vs-engine` + `vs-hw`; opens any `.vsp`.
- **Gate:** the same `.vsp` gives the same board verdicts as the Python Vision Result over a shift.

### Phase 4: Station UI in Slint (8–12 weeks, the largest)
- About 28,000 lines of Qt UI today (`main_window.py` 9.2 k, `canvas.py` 2.6 k, Settings 2 k, part finder 1.2 k). Order: Run View → Settings → History → Build (simple view) → editor canvas → Find parts → Advanced mode.
- Mockups first for every page (your rule), in the Line console design.
- **Gate:** each page reaches feature parity against a checklist built from today's tests (46 test files) before the Qt page is removed.

### Phase 5: Retire Python (1–2 weeks)
- Teaching orchestration (`advanced.py` Session → vforge), system profile, packaging (one installer, exe + vsx_cv + OpenCV + ort DLLs + models), update `README`/`MANUAL`.
- **Gate:** clean-PC install test; full line day on Rust only.

**Total:** roughly 5–7 months part-time, depending mostly on Phase 4. Phases 1–3 alone (about 2–3 months) deliver most of the operator-visible gain: start-up, memory and a small Vision Result.

## Risks and how each is handled

| Risk | Handling |
|---|---|
| OCR or align differ in the last pixel | OpenCV through the bridge (proven 100 %); never reimplement cv2 calls |
| numpy float32 order of sums, argsort stability | The numpy-exact helpers from Vision Core (OpenBLAS DLL, x86-simd-sort) |
| A check type is used by a job and not yet ported | Per-check fallback to the Python host in Phases 1–4 |
| GNU toolchain traps (MinGW `fmaf`, `--gc-sections`) | Documented in memory; use the portable MSVC for the bridge |
| Two UIs to maintain during Phase 4 | Page by page; a page is removed from Qt as soon as its Slint version passes the gate |
| The line has no downtime for testing | Shadow mode (both engines, log diffs) instead of switch-over days |

## Decisions needed from you

1. **UI toolkit:** Slint (recommended; your other Rust apps) or web UI in wry.
2. **Start with Phase 0 + 1** (engine behind the pipe, Python UI unchanged)? This is the lowest-risk first step and is reversible with one setting.
3. **Repository:** a `rust/` workspace inside this repo (one history, shared test corpus) or a separate repo like Vision on Rust.
