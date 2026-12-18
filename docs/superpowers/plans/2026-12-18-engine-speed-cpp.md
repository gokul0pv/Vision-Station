# Faster inspection (and where C++ fits) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Cut the time per picture on real jobs while every verdict stays the same, and use C++ only where measurements show Python is the bottleneck.

**Architecture:** Measure first (benchmark + agreement harness). Then attack the inference calls, which take most of the time: merge the many small ONNX calls into a few batched ones, run text checks side by side on the GPU, tune the CPU threads and offer OpenVINO for OCR. After that, a small C++ extension (`vs_native`, nanobind) takes over the OCR pre- and post-processing, but only if Python still costs more than 20% of the time and only with bit-identical output. The engine, recipes and UI stay as they are.

**Tech Stack:** Python 3.12, onnxruntime-directml 1.24.4, OpenVINO 2026.5.1, OpenCV 5.1, nanobind + scikit-build-core, portable MSVC (`%LOCALAPPDATA%\msvc-portable`) + CMake 4.5.1/Ninja (`%LOCALAPPDATA%\vc-tools`).

**Spec:** The user asked to make the code faster with C++ (18 December 2026). The evidence is the measurements below, plus `docs/superpowers/plans/2026-12-17-rust-conversion-roadmap.md` and memory `vision-core` / `parallel-checks-cpu`.

## Measured on 18 December (dev PC, uop job_1, 172 checks; the test suite was running in the background, so absolute numbers are high)

| What | Number |
|---|---|
| Time spent inside `onnxruntime.run` (sequential, 8 pictures) | **25.1 s of 28.3 s = 89%** |
| Check time split | OCV 60%, OCR 35%, presence 2.7%, align 1.9% |
| ONNX calls per picture | 42 det + 42 rec (one of each per text check), across 14 distinct input shapes |
| GPU (DirectML), text checks sequential | 2.09 s/picture; det 17.9 ms/call, rec 26.7 ms/call |
| CPU, 8 check threads | 1.26 s/picture; rec **135 ms/call** for a 4×3×48×160 input (oversubscribed: 8 threads × ORT's default of all cores) |
| Python + numpy outside ORT | ≈ 0.3–0.4 s/picture sequential |

**What this means:** most of the time is already spent in C++ inside onnxruntime. Rewriting Python in C++ can save at most about 10%. The real costs are the number of calls, call overhead on the GPU, and thread contention on the CPU. The earlier Rust and C++ rewrites (removed on 1 December) reached the same conclusion: their speed came from running checks in parallel, not from the language.

## Global Constraints

- The user's rule: **replace a part only where it agrees 100%.** Gate for every task: on the whole corpus, status, message and text are 100% identical to the cached baseline, and `|Δscore| ≤ 1e-3`. Tasks 5 and 6 need exact (bit-identical) agreement.
- Every speed-up has an environment switch that restores today's behaviour: `VS_OCR_BATCH=0`, `VS_ORT_THREADS=0`, `VS_OCR_BACKEND=onnxruntime`, `VS_NATIVE=0`.
- The corpus pictures are company files. They live in `local/speed-corpus/`, which is gitignored, and are never committed.
- Training, the UI and the recipe format are not touched.
- Python 3.12 and OpenCV 5.1.0.95 are fixed. The C++ code links no OpenCV, because the pip wheel ships no headers or libraries. `cv2` calls stay in Python.
- The user is the sole commit author. Ask before each commit.

## Review Focus

1. **A text check whose region contains no text:** det returns no boxes and must give the same "nothing read" result when its call is part of a batch.
2. **Two text checks in one batch, where one fails** (for example a bad crop): only that check gets an error. The others keep their results, and the batcher thread survives.
3. **The GPU start fails and OCR falls back to the CPU at runtime** (`_models()`): the batcher must follow the device that is actually in use, not the one it started with.
4. **Closing the window or stopping the engine during an inspection:** the batcher thread must not hold the process open (daemon thread, `stop()` in the engine host's release).
5. **A machine without `vs_native.pyd`, or with a stale one built for another Python:** the import fails quietly, Python is used, and `status()` says so.

---

### Task 1: Benchmark and agreement harness

**Files:**
- Create: `scripts/bench_engine.py`
- Create: `vision_station/core/agree.py`
- Test: `tests/test_engine_agreement.py`
- Modify: `.gitignore` (add `local/speed-corpus/`)

**Interfaces:**
- Produces: `agree.snapshot(project_folder: str, pictures: list[str]) -> dict[str, dict[str, dict]]` (picture → check id → `{status, score, message, text}`)
- Produces: `agree.compare(base: dict, new: dict, score_tol: float = 1e-3) -> list[str]` (differences as readable lines; an empty list means they agree)
- Produces: `python scripts/bench_engine.py <side> [--pics N] [--save base.json] [--against base.json]`. It prints wall time per picture, time per check type, ORT calls and time per model, and differences.

- [ ] Step 1: `test_compare_flags_a_status_flip`: two snapshots that differ in one status give exactly one line naming the picture and the check. `test_compare_ignores_score_within_tol`: a difference of 5e-4 gives `[]`, and 2e-3 gives one line.
- [ ] Step 2: Run `pytest tests/test_engine_agreement.py -q`. Expected: FAIL (module missing).
- [ ] Step 3: Implement `agree.py`. ORT call counting moves from scratchpad `ort_split.py` into `bench_engine.py`, which wraps `InferenceSession.run`.
- [ ] Step 4: `test_demo_agrees_with_itself`: two snapshots of `projects/demo_led_panel` (reference image) give `compare == []`. This proves the harness is deterministic. Run it. Expected: PASS.
- [ ] Step 5: Build the corpus. Copy 20 pictures each from uop, duvel_socket and superfuzz to `local/speed-corpus/<job>/`, and save `base.json` per job on the CPU and on the GPU. Record the baseline times in the plan's table.
- [ ] Step 6: Commit (ask first).

### Task 2: ORT micro-batcher (merges the text checks' calls)

**Files:**
- Create: `vision_station/core/infer_batch.py`
- Modify: `vision_station/tools/ocr_engine.py` (`_load`: wrap `m["det"]` and `m["rec"]`)
- Test: `tests/test_infer_batch.py`

**Interfaces:**
- Produces: `class Batcher(fn: Callable[[np.ndarray], list[np.ndarray]], max_batch: int = 32, wait_ms: float = 2.0)` with `__call__(blob) -> list[np.ndarray]`, which blocks the caller until its rows come back, and `stop()`.
- The rules: calls whose blobs have **identical** `shape[1:]` within `wait_ms` are concatenated on axis 0, run once and split back. Different shapes are never padded. A single waiting call runs alone. One thread owns the session, so the DirectML lock is no longer needed for wrapped sessions.
- Consumes: `inference.load(...)` callables as `ocr_engine._load` builds them today.

- [ ] Step 1: Tests:
  - `test_rows_come_back_to_their_callers`: 8 threads each submit a 1×3×192×192 blob to a fake fn that records batch sizes. Each caller gets its own rows, and the fake saw fewer than 8 calls.
  - `test_shapes_never_mixed`: 192×192 and 160×192 blobs give separate calls.
  - `test_one_failure_isolated`: the fake raises for a batch, every caller in that batch gets the exception, and the next call works.
  - `test_stop_releases_waiters`: `stop()` makes waiting calls raise `RuntimeError("batcher stopped")`.
- [ ] Step 2: Run the tests. Expected: FAIL.
- [ ] Step 3: Implement `infer_batch.py` with a queue and one daemon thread. Wrap det and rec in `ocr_engine._load` unless `VS_OCR_BATCH=0`.
- [ ] Step 4: Run the tests. Expected: PASS. Then `pytest tests/test_ocr*.py tests/test_cv_ai_1218.py -q`.
- [ ] Step 5: `bench_engine.py --against base.json` on the CPU for all 3 jobs. Expected: 0 differences, and fewer rec calls per picture. If any row differs, batching changed ORT's numbers. Then limit batching to rec only (same width) and measure again.
- [ ] Step 6: Commit (ask first).

### Task 3: Text checks side by side on the GPU

**Files:**
- Modify: `vision_station/core/engine.py` (`_text_on_cpu` → `_text_parallel_ok`)
- Test: `tests/test_infer_batch.py` (add)

**Interfaces:**
- Consumes: Task 2's `Batcher`. With it, DirectML sees one caller, so text checks may run in the check pool on the GPU too.
- Produces: `engine._text_parallel_ok() -> bool`, which is True on the CPU, or on the GPU while the batcher is on.

- [ ] Step 1: `test_gpu_text_checks_parallel_when_batched`: monkeypatch `ocr_engine._STATE["device"]="GPU"` and the batcher on, so `_parallel_ok` is True for an ocr tool. With `VS_OCR_BATCH=0` it is False.
- [ ] Step 2: Run the test. Expected: FAIL. Implement. Run it. Expected: PASS.
- [ ] Step 3: Bench on the GPU against the GPU `base.json`. Expected: 0 differences. Target: under 1.0 s/picture on uop (2.09 s today); record the real number.
- [ ] Step 4: Commit (ask first).

### Task 4: CPU threads that do not fight each other

**Files:**
- Modify: `vision_station/core/inference.py` (`load`: `SessionOptions.intra_op_num_threads` from `VS_ORT_THREADS`; 0 = ORT default as today)
- Modify: `vision_station/core/system_profile.py` (choose check threads × ORT threads ≈ logical cores)
- Test: `tests/test_engine_agreement.py` (add `test_ort_threads_option_applied`)

- [ ] Step 1: Test that `VS_ORT_THREADS=2` sets `intra_op_num_threads == 2` on a session from `models/textnet.onnx`.
- [ ] Step 2: Implement. Run the test. Expected: PASS.
- [ ] Step 3: Sweep with `bench_engine.py` on uop, CPU: check threads {4, 8, 14, 28} × ORT threads {1, 2, 4, 0}. Keep the fastest setting that agrees with the gate. The 1 December finding was that a score changed in the 4th decimal; that is within 1e-3, but report any status or text difference.
- [ ] Step 4: Put the winning pair in `system_profile.plan` for machines with ≥ 16 threads. Commit (ask first).

### Task 5: OpenVINO for OCR on Intel CPUs (opt-in)

**Files:**
- Modify: `vision_station/tools/ocr_engine.py` (`_load`: backend from `VS_OCR_BACKEND`, default `onnxruntime`)
- Test: `tests/test_ocr_backend_1218.py`

- [ ] Step 1: `test_openvino_reads_the_demo_like_onnxruntime`: the demo's text checks give the same text and status on both backends. Skip if `openvino` is missing.
- [ ] Step 2: Implement with `inference.load(path, "openvino", "accuracy", "CPU")`. The model's dynamic shapes must be reshaped per call; the batcher from Task 2 keeps the number of shapes small.
- [ ] Step 3: Bench all 3 jobs against the CPU `base.json`. The default is switched only if the gate holds on all 3 and it is ≥ 25% faster. Otherwise it stays opt-in, and the numbers are recorded in MANUAL.
- [ ] Step 4: Commit (ask first).

### Task 6 (conditional): `vs_native` C++ extension

**Condition:** after Tasks 2–5, `bench_engine.py` must show Python time outside ORT and cv2 above 20% of the wall time per picture. If it does not, skip this task and write down why in CLAUDE.md.

**Files:**
- Create: `native/CMakeLists.txt`, `native/vs_native.cpp`, `native/build.bat` (portable MSVC, C++17, `/O2 /arch:AVX2 /fp:precise`)
- Create: `vision_station/core/native.py` (import with fallback and `status()`)
- Modify: `vision_station/tools/ocr_engine.py` (`_det_blob`, `_rec_blob`, `_decode` call native when available)
- Modify: `packaging/vision_station.spec`, `packaging/build.py` (build and ship the `.pyd`)
- Test: `tests/test_native_1218.py`

**Interfaces:**
- Produces: `native.det_blob(img: uint8[H,W,3]) -> float32[1,3,H',W']`, `native.rec_blob(crops: list[uint8 arrays], width: int) -> float32[N,3,48,W]` (resize stays in cv2 in Python, so native only normalises and packs), `native.ctc_decode(probs: float32[T,C]) -> (list[int], list[float])`
- Each function releases the GIL, so threads in the check pool overlap.
- Exactness rules from Vision Core: float32 arithmetic in the same order as numpy (NEP 50: float32 op Python float = float32), and argmax ties go to the first index.

- [ ] Step 1: Tests: for 200 random crops plus the corpus crops, `native.det_blob(x)` is `np.array_equal` to `ocr_engine._det_blob_py(x)`. The same holds for `rec_blob` and `ctc_decode` (indices equal, confidences bit-equal). `test_missing_native_falls_back`: `VS_NATIVE=0` makes `native.available()` False, and OCR still reads the demo.
- [ ] Step 2: Rename the Python versions to `_*_py`. Run the tests. Expected: FAIL (no native).
- [ ] Step 3: Implement and build with `native/build.bat`. Run the tests. Expected: PASS.
- [ ] Step 4: Bench against `base.json`. Expected: bit-identical, and record the gain. If the gain is under 5%, do not ship it: leave it off by default and say so.
- [ ] Step 5: `python packaging/build.py` and check that `build/packed-smoke.log` shows the native status. Commit (ask first).

### Task 7: Line PC verification and documentation

**Files:**
- Modify: `CLAUDE.md` (dated section), `docs/MANUAL.md` (the switches and measured numbers)

- [ ] Step 1: On the line PC (i7-14700, RTX 5060), run `bench_engine.py` before and after on its own jobs, with both programs closed and no inspection running.
- [ ] Step 2: Shadow check: one shift with `VS_OCR_BATCH=1` logging alongside, and compare verdicts from the results.db of a copy. Zero verdict differences before the defaults stay on.
- [ ] Step 3: Write the numbers and the switches into CLAUDE.md and MANUAL. Commit (ask first).

## Expected payoff (to be replaced with measured numbers)

| Step | Expected effect on uop |
|---|---|
| Batching (2) and GPU parallel (3) | 84 ORT calls become about 8–12; the GPU goes from 2.1 s to under 1 s |
| Thread tuning (4) | rec drops from 135 ms/call towards about 10–20 ms on the CPU; the CPU goes from 1.26 s towards about 0.6 s |
| OpenVINO (5) | possibly another 1.3–2× on Intel CPUs, if it passes the gate |
| C++ (6) | ≤ 0.1–0.3 s per picture; mainly lets threads overlap by releasing the GIL |
