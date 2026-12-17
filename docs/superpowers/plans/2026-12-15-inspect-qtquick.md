# Inspect on Qt Quick + Engine Process Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rebuild the operator Inspect screen to the approved design on Qt Quick (GPU, render thread) and run inspections in a separate process, so the UI stays smooth while the models run.

**Architecture:** The window process keeps the hardware (camera, light, scanner), the widgets for Build, History and Settings, and teaching previews. An `EngineHost` child process (the same exe, `--engine`) loads projects and runs `Project.inspect`. Pictures cross through shared memory and commands/results through a pipe. Inspect is a `QQuickView` in a window container. It is fed by `StationModel` and list models, with images served by an async image provider over a shared off-thread `PreviewCache`.

**Tech Stack:** Python 3.12, PySide6 6.12 (QtQuick/QtQml, Direct3D11 RHI), `multiprocessing` (spawn) + `multiprocessing.shared_memory`, numpy, OpenCV, pytest.

**Spec:** `docs/superpowers/specs/2026-12-15-inspect-qtquick-design.md`

## Global Constraints

- Targets: view switch < 50 ms; < 16 ms window-thread work per result shown; resize within one frame; 0 repaints/s at rest; idle CPU < 2% (20 MP pictures, `benchmarks/bench_ui.py`).
- The engine process never opens a camera, light or scanner. Hardware stays in the window process.
- Board behaviour is unchanged: one side per Capture/F5, Undo, Cancel, verdict, XML; no XML for boards without a barcode.
- Colour means state only: pass `#1FA35B`, fail `#E5484D`, act-now `#F0A33A`, action/busy `#3D8BFD`; surfaces `#111316 #181B1F #1E2227`, line `#2B3037`.
- Layout: app bar 48 px; board track 68 px; decision column 500 px at window width ≥ 1600 px, else 380 px; shift strip 40 px; track segment min width 64 px; > 12 sides scroll.
- Type: verdict 68 px (48 px compact), primary button 18 px / 58 px high (16 px / 50 px compact), data 14 px tabular figures, font "Segoe UI Variable".
- Motion: only on state change; Animators (render thread); verdict 180 ms, side change 200 ms, fault zoom 250 ms; nothing loops at rest.
- A `QQuickView` is deleted before `QApplication` exits (otherwise segfault, exit 139). Tests check the process exit code as well as the pass count.
- The Quick view is created lazily on first show. Vision Result's hidden QuickBuild never creates it.
- Company images and names are never committed. Tests use `projects/demo_led_panel` only.
- Commits: the user is the sole author (no Co-Authored-By trailer), and commits are made only when the user asks. "Commit" steps below mean: stage those paths and propose the message.
- Run tests with `QT_QPA_PLATFORM=offscreen` and a temp project + INI (existing `qb` fixture pattern in `tests/test_board_cycle.py`).

## Review Focus

1. The engine process dies mid-board → that side stays current, the strip says "Engine restarted", and the next Capture inspects in a fresh engine (Task 9).
2. A check edited in Build and run without saving → the engine inspects with the edited recipe (spec snapshot travels with each inspect) (Task 10).
3. The window closes during an inspection → the process exits 0 and no `python`/`VisionStation` engine child is left running (Tasks 9, 21).
4. A grey 8-bit camera picture or an odd-width picture through shared memory → same verdict as in-process (Task 7).
5. 200% display scaling → stage previews are rendered at device-pixel size, not blurred (Task 14).

---

## Phase 0 — quick wins (Build/History stay widgets)

### Task 1: UI benchmark in the repo

**Files:**
- Create: `benchmarks/bench_ui.py` (from `scratchpad/idle_cpu.py`; temp project + INI, 2 jobs, optional `--image` 20 MP, `--glass`)
- Test: `tests/test_bench_ui.py`

**Interfaces:**
- Produces: `bench_ui.measure(image=None, glass=False, rounds=3) -> dict` with keys `idle_cpu_pct`, `board_open_paints_per_s`, `switch_ms`, `resize_ms`, `board_ms` (medians).

- [ ] **Step 1: Write the failing test** `test_measure_reports_every_metric`: `m = bench_ui.measure(rounds=1)` and assert the five keys exist and are floats ≥ 0.
- [ ] **Step 2: Run** `python -m pytest tests/test_bench_ui.py -q` → FAIL (module missing).
- [ ] **Step 3: Implement** `measure`; `__main__` prints JSON and appends to `build/bench-ui.jsonl` (ignored).
- [ ] **Step 4: Run** the test → PASS. Run `python benchmarks/bench_ui.py --image <20MP png>` and record the baseline in the commit message.
- [ ] **Step 5: Commit** `benchmarks/bench_ui.py tests/test_bench_ui.py` — "UI benchmark: switch, resize, board, idle repaint".

### Task 2: Nothing redraws at rest

**Files:**
- Modify: `vision_station/ui/barcode_panel.py` (`Spinner`)
- Test: `tests/test_lag_1215.py`

- [ ] **Step 1: Failing test** `test_a_hidden_or_idle_spinner_does_not_tick`: with a board open, `qb.boardPanel.hide()`, then count `Spinner._tick` calls over 0.5 s of `processEvents` → `== 0`; and `spin(False)` → timer inactive.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement**: `Spinner.hideEvent` stops the timer and `showEvent` resumes it when spinning. Interval 40 → 33 ms is fine; the rule is no ticks while hidden.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** — "Spinner stops when hidden".

### Task 3: PreviewCache — scaled pictures off the window thread

**Files:**
- Create: `vision_station/ui/previews.py`
- Modify: `vision_station/ui/canvas.py` (`ImageCanvas.set_image`)
- Test: `tests/test_previews.py`

**Interfaces:**
- Produces: `class PreviewCache(QObject)`; signal `ready(str key, QImage image)`; `request(key: str, img: np.ndarray, size: QSize, dpr: float) -> QImage | None` (returns a cached image at once if present, else None and emits `ready` later); `request_file(key: str, path: str, size: QSize, dpr: float) -> QImage | None`; `crop(key: str, img: np.ndarray, box: tuple[int,int,int,int], size: QSize, pad: float = 0.35) -> QImage | None`; `forget(prefix: str) -> None`. A single process-wide instance via `previews.cache()`. The thread pool has `max(1, cores // 4)` threads and an LRU of 64 entries keyed by `(key, w, h)`.

- [ ] **Step 1: Failing tests**
  - `test_a_20mp_picture_is_scaled_off_the_window_thread`: a 5472×3648×3 array; `request("a", img, QSize(800,533), 1.0)` returns None in < 5 ms; within 2 s `ready` gives a QImage of 800×533; the scaling ran on a thread other than the main thread (spy via a monkeypatched `cv2.resize` recording `threading.current_thread()`).
  - `test_the_second_request_is_served_from_cache`: same key and size → QImage returned synchronously.
  - `test_grey_and_odd_width_pictures`: an (3647, 5471) uint8 array → `ready` image size matches the aspect ratio ±1 px; format Grayscale8 or RGB888.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** with `cv2.resize(INTER_AREA)` in the worker. `ImageCanvas.set_image` keeps its contract (full-res array kept for readout) but draws the cached/preview image and swaps to the sharp one on `ready`. Its existing quality rule (one pixmap pixel per physical screen pixel) stays, computed off-thread.
- [ ] **Step 4: Run** `tests/test_previews.py` and `tests/test_quickbuild.py` → PASS.
- [ ] **Step 5: Commit** — "Pictures scaled off the window thread (PreviewCache)".

### Task 4: Queue pictures decoded off-thread

**Files:**
- Modify: `vision_station/ui/main_window.py` (`_show_queue_entry`, ~line 6950)
- Test: `tests/test_lag_1215.py`

- [ ] **Step 1: Failing test** `test_a_queue_entry_is_decoded_off_the_window_thread`: spy `cv2.imdecode` thread names while showing a saved result → none on the main thread.
- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** via `previews.cache().request_file(...)`; the canvas shows the preview on `ready`.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** — "Saved pictures decoded off the window thread".

### Task 5: View switch under 50 ms

**Files:**
- Modify: `vision_station/ui/main_window.py` (`_maximize` ~4458, `show_run_view` ~5613, `show_history` ~8100, `build_current`)
- Test: `tests/test_lag_1215.py`

- [ ] **Step 1: Failing test** `test_switching_views_is_quick`: 2 jobs with 20 MP file sources, warm once, then median of 5 × (`_mode_chosen("build")`, `("history")`, `("run")`, `processEvents`) per switch `< 50` ms; and `showMaximized` is called 0 times after the warm-up round (spy).
- [ ] **Step 2: Run** → FAIL (≈150 ms/switch now).
- [ ] **Step 3: Implement**: documents keep their maximised state; hidden documents are not re-maximised; the shown document is raised, not laid out again. The profile before this said 0.95 s over 12 `showMaximized` calls. If the MDI area still costs > 50 ms, put the three views in a `QStackedWidget` inside the workspace.
- [ ] **Step 4: Run** the test plus `tests/test_glass_and_layout.py` → PASS.
- [ ] **Step 5: Commit** — "View switch without re-laying out every document".

### Task 6: Glass off by default on line PCs

**Files:**
- Modify: `vision_station/core/system_profile.py`, `vision_station/ui/glass.py` (default only)
- Test: `tests/test_system_profile.py`

- [ ] **Step 1: Failing test** `test_glass_defaults_off_without_a_discrete_gpu_or_under_8_threads`: profile with `{"threads": 4, "gpu": "Intel UHD"}` → `glass_default() is False`; `{"threads": 28, "gpu": "NVIDIA ..."}` → True. A saved user choice always wins.
- [ ] **Step 2: Run** → FAIL. **Step 3:** implement `system_profile.glass_default() -> bool` and use it where the glass setting has no saved value. **Step 4:** PASS. **Step 5: Commit** — "Glass off by default on line PCs".

## Phase 1 — inspection in its own process

### Task 7: Shared-memory arrays and result packing

**Files:**
- Create: `vision_station/engine/__init__.py`, `vision_station/engine/shm.py`
- Test: `tests/test_engine_shm.py`

**Interfaces:**
- Produces: `ArrayRef = NamedTuple(name: str, shape: tuple, dtype: str)`; `put(arr: np.ndarray) -> ArrayRef`; `take(ref: ArrayRef) -> np.ndarray` (copies and unlinks); `pack(res: dict) -> dict` (every `np.ndarray` value at any depth replaced by `{"__shm__": ArrayRef}`); `unpack(packed: dict) -> dict`.

- [ ] **Step 1: Failing tests**
  - `test_round_trip_20mp_colour`: 3648×5472×3 uint8 equal after `take(put(a))`; after `take` the block is unlinked (`SharedMemory(name)` raises `FileNotFoundError`).
  - `test_grey_odd_width_and_float`: (3647,5471) uint8 and (10,7) float32 round-trip equal.
  - `test_pack_nested_result`: `{"input_image": a, "tools": [{"overlay": b, "score": 0.5}], "verdict": "PASS"}` → `unpack(pack(r))` equal by value and `pickle.dumps(pack(r))` < 4 KB.
- [ ] **Step 2: Run** → FAIL. **Step 3:** implement with `multiprocessing.shared_memory.SharedMemory` (track=False on Py3.13+; on 3.12 unregister from resource_tracker after attach). **Step 4:** PASS. **Step 5: Commit** — "Shared-memory pictures for the engine process".

### Task 8: EngineHost process

**Files:**
- Create: `vision_station/engine/host.py`
- Test: `tests/test_engine_host.py`

**Interfaces:**
- Consumes: `shm.put/take/pack/unpack` (Task 7).
- Produces: `serve(conn) -> None` (child main loop). Messages in (tuples): `("load", root: str, jobs: list[tuple[pid, folder]])`, `("reload", pid)`, `("inspect", seq: int, pid: str, ref: ArrayRef, spec: dict, code: str|None, rule: dict|None)`, `("stop",)`. Messages out: `("loaded", n_jobs, seconds)`, `("reloaded", pid)`, `("done", seq, pid, packed_result)`, `("failed", seq, pid, text)`, `("warmed", seconds)`. `spawn(workers: int) -> (Process, Connection)`. The host builds tools from the `spec` snapshot per inspect (`project.build_tools(spec)`) and calls `project.inspect(image, source="quickbuild", keep_images=True, tools=..., barcode=code, code_rule=rule)`. Jobs inside one run use the same thread-pool rule as `_Worker.run`.

- [ ] **Step 1: Failing tests** (spawned for real):
  - `test_the_engine_inspects_like_the_window_did`: load `demo_led_panel`, then inspect `good.png` and `bad.png` → verdicts equal to in-process `Project(folder).inspect(img, ...)["verdict"]`, and the tool statuses are equal.
  - `test_a_spec_snapshot_is_used_as_sent`: send a spec with the first tool's threshold set impossible → FAIL for `good.png`.
  - `test_reload_rereads_the_reference`: overwrite the reference, send `reload`, then inspect → the result uses the new reference (inspect `reference.png` itself → PASS).
  - `test_stop_ends_the_process`: `stop` → `proc.join(10)` and `exitcode == 0`.
- [ ] **Step 2: Run** → FAIL. **Step 3:** implement; it imports nothing from `vision_station.ui` or `vision_station.hardware` (assert in a test via `sys.modules` sent back with a `("modules",)` debug message). **Step 4:** PASS. **Step 5: Commit** — "Engine host: inspections in their own process".

### Task 9: EngineClient with restart and fallback

**Files:**
- Create: `vision_station/engine/client.py`
- Test: `tests/test_engine_client.py`

**Interfaces:**
- Consumes: `host.spawn`, `shm` (Tasks 7–8).
- Produces: `class EngineClient(QObject)` with the same signals as `_Worker`: `done(int, str, object)`, `failed(int, str, str)`, `finished(int)`, `warmed(float)`, plus `restarted(str reason)`. Slots: `run(seq: int, jobs: list)` where a job is `(pid, project, image, spec_snapshot, code, rule)`; `load(root, jobs)`; `reload(pid)`; `warm_up()`; `close(timeout_s=10)`. A reader thread turns pipe messages into queued signals. `finished(seq)` comes after all of that run's `done`/`failed`. If the child dies during a run, every outstanding job gets `failed(seq, pid, "engine stopped")` and `finished(seq)` is emitted. The client respawns once, re-sends `load`, and emits `restarted`. If spawning fails twice, `alive` is False and the Station falls back.

- [ ] **Step 1: Failing tests**
  - `test_results_arrive_as_signals_in_order` (done ×2 then finished).
  - `test_a_killed_engine_fails_the_run_and_comes_back`: kill the child mid-run → `failed(..., "engine stopped")` + `finished`; the next `run` gives `done`; `restarted` emitted once.
  - `test_close_leaves_no_child`: `close()` → child `exitcode == 0`; `psutil`-free check: `multiprocessing.active_children() == []`.
- [ ] **Step 2: Run** → FAIL. **Step 3:** implement. **Step 4:** PASS. **Step 5: Commit** — "Engine client: signals, restart, clean close".

### Task 10: Station runs on the engine

**Files:**
- Modify: `vision_station/ui/main_window.py` (`Station.__init__` ~720, `_grab_work` ~1156, `_begin`, `shutdown` ~1371, `save_job` ~8019, project load ~957, advanced-training finish)
- Modify: `tests/conftest.py` (engine mode option)
- Test: `tests/test_engine_station.py`

**Interfaces:**
- Consumes: `EngineClient` (Task 9).
- Produces: `Station.engine_mode: str` in `{"process", "thread"}`, default `"process"`, from env `VS_ENGINE` or Settings > General "Run inspections in their own process" (on). `_grab_work` puts `snapshot` in place of built tools when `engine_mode == "process"`. `Station.engine_note: str` ("" or "Engine restarted"). conftest: `--engine={thread,process}` option, default `thread` for speed. CI/plan verification runs the board-cycle, quickbuild and results-app suites under both.

- [ ] **Step 1: Failing tests**
  - `test_a_two_side_board_runs_through_the_engine` (process mode): the scan → Front → Capture → Back flow from `test_a_scan_takes_one_job_then_waits_for_the_next` passes with `qb.station.engine_mode == "process"`, and `Project.inspect` is never called in the window process (spy).
  - `test_an_unsaved_edit_is_inspected` (Review Focus 2): change a tool threshold in `p.spec` without saving, then run → the result reflects it.
  - `test_saving_a_job_reloads_it_in_the_engine`: `save_job(pid)` → client got `reload(pid)` before the next `inspect`.
  - `test_engine_crash_keeps_the_board_on_the_same_side` (Review Focus 1): kill during Back → `cycle.current()` is still Back, `station.engine_note == "Engine restarted"`, and the next `capture_next()` finishes the board.
  - `test_no_engine_falls_back_to_the_thread`: `host.spawn` monkeypatched to raise → `engine_mode == "thread"`, `engine_note == "Engine in window process"`, and a board still finishes.
- [ ] **Step 2: Run** → FAIL. **Step 3:** implement; `shutdown` closes the client before the QThread joins. **Step 4:** run `python -m pytest -q tests/test_engine_station.py tests/test_board_cycle.py tests/test_results_app.py --engine=process` and `--engine=thread` → all PASS. **Step 5: Commit** — "Station inspects in the engine process".

### Task 11: Window process loads models lazily

**Files:**
- Modify: `vision_station/core/engine.py` (`Project.__init__`/`load`: `lazy: bool = False`), `vision_station/ui/main_window.py` (Station project load; JobEditor open/close)
- Test: `tests/test_engine_station.py`

**Interfaces:**
- Produces: `Project(folder, lazy=False)`; with `lazy=True`, `load()` reads `spec`, `reference` and calibration only, and `ensure_models() -> Project` builds `tools` and `advanced`. `release_models()` drops them. Station uses `lazy=True` in process mode. `JobEditor` calls `ensure_models()` on open and `release_models()` on close.

- [ ] **Step 1: Failing test** `test_the_window_process_holds_no_models_until_build`: in process mode after opening the application, `p.tools == []` and `p.advanced is None` for every job; after opening its editor `p.tools` is non-empty; after closing it is empty again. Teaching preview still returns a result.
- [ ] **Step 2: Run** → FAIL. **Step 3:** implement. **Step 4:** PASS + `tests/test_advanced.py` PASS. **Step 5: Commit** — "Models load once: engine for runs, window only while teaching".

### Task 12: Engine start inside the exe

**Files:**
- Modify: `vision_station/__main__.py` (`main`: `multiprocessing.freeze_support()` first; `--engine` never reaches the UI)
- Test: `tests/test_engine_host.py`

- [ ] **Step 1: Failing test** `test_main_with_engine_flag_does_not_import_the_ui`: run `python -m vision_station --engine-selftest` in a subprocess → exit 0, prints `engine ok`, and the output lists no `vision_station.ui` module.
- [ ] **Step 2: Run** → FAIL. **Step 3:** implement the `--engine-selftest` flag: spawn, inspect `demo_led_panel/good.png`, print. **Step 4:** PASS. **Step 5: Commit** — "Engine starts from the same exe".

## Phase 2 — models and pictures for Qt Quick

### Task 13: StationModel, SidesModel, FailuresModel

**Files:**
- Create: `vision_station/ui/inspect/__init__.py`, `vision_station/ui/inspect/models.py`
- Test: `tests/test_inspect_models.py`

**Interfaces:**
- Consumes: `BoardCycle` (`label`, `state_of`, `current`, `taken`, `total`), `simple_view.reason_rows`, `QuickBuild` hooks.
- Produces:
  - `StationModel(QObject)` with notifying Properties: `state: str` in `{"ready","inspecting","turn","accept","reject","error"}`, `boardCode: str`, `activeIndex: int`, `activeName: str`, `title: str`, `subtitle: str`, `nextText: str`, `buttonText: str`, `buttonKey: str`, `buttonEnabled: bool`, `progress: float` (0–1), `okCount: int`, `ngCount: int`, `yieldPct: float`, `avgCycleS: float`, `lastBoards: list[bool]` (≤ 36, newest last), `devices: list[dict(name, ok, detail)]`, `engineNote: str`, `compact: bool`. Slots: `primary()`, `undo()`, `cancel()`, `jumpToFault(i: int)`.
  - `SidesModel(QAbstractListModel)` roles `name, state ("pass","fail","now","turn","wait"), sub, timeText, progress`.
  - `FailuresModel(QAbstractListModel)` roles `name, where, value, limit, margin (0–1), cropUrl, box (QRectF in image px)`, lowest margin first.
  - `bind(qb) -> StationModel` connects to `QuickBuild._show_cycle`, `_refresh_banner`, `_job_result`, `_refresh_counts` (wrap or signal; no polling timer).
- Copy (exact): ready → title "Scan the board", sub "Hold the label under the reader. {first} is taken first.", button "Scan now" key "F6". Inspecting → title = side name, sub "{n} of {m} checks · {s} s", button "Inspecting…" disabled. Turn → title "Turn the board", sub "{side} side up, then Capture.", button "Capture {side}" key "F5". Accept → title "ACCEPT", sub "Every side passed · {k} checks", button "Scan next board" key "F6" (no barcode: "Run next board" key "F5"). Reject → title "REJECT", sub "{side} failed {f} of {k} checks", next "Put the board on the reject rack, then scan the next one. Placed wrong? Undo and capture {side} again."

- [ ] **Step 1: Failing tests** (the `qb` fixture and `_three_jobs` from `test_board_cycle.py`, moved into `tests/helpers_board.py`):
  - `test_states_follow_the_board`: ready → scan → inspecting → turn (after side 1 PASS) → … → accept, with copy as above.
  - `test_a_rejected_side_lists_failures_lowest_margin_first` (uses `BAD`).
  - `test_sides_model_states_for_two_and_twelve_jobs`.
  - `test_no_barcode_board_says_run_next_board`.
  - `test_primary_slot_captures_the_current_side` (calls `qb.capture_next` once).
- [ ] **Step 2: Run** → FAIL. **Step 3:** implement. **Step 4:** PASS. **Step 5: Commit** — "Inspect models for Qt Quick".

### Task 14: Async image provider

**Files:**
- Create: `vision_station/ui/inspect/images.py`
- Test: `tests/test_inspect_models.py`

**Interfaces:**
- Consumes: `previews.cache()` (Task 3), `station.last[pid]["input_image"]` / annotated image.
- Produces: `StationImages(QQuickAsyncImageProvider)` registered as `"station"`. URLs: `image://station/<pid>/<version>/stage`, `.../crop/<i>`, `.../live`, `.../outline`. `requestedSize` is honoured in device pixels. `version` increments per result so QML reloads.

- [ ] **Step 1: Failing tests** `test_stage_image_is_device_pixel_sized` (requested 800×600 at dpr 2 → 1600×1200 image, Review Focus 5) and `test_crop_contains_the_fault_box_with_padding`.
- [ ] **Step 2: Run** → FAIL. **Step 3:** implement. **Step 4:** PASS. **Step 5: Commit** — "Async picture provider for Inspect".

## Phase 3 — the Qt Quick Inspect view

All QML lives in `vision_station/ui/inspect/qml/`. A shared harness `tests/qml_harness.py` provides `show(state_setup, size) -> (QQuickView, QImage)` (offscreen, `grabWindow`) and asserts `view.errors() == []`. It deletes the view before returning control. Screenshots are written to `build/inspect-shots/` (ignored) for manual review against `scratchpad/mock/st_*.png`.

### Task 15: Shell, tokens, app bar, shift strip

**Files:**
- Create: `qml/InspectView.qml`, `qml/Tokens.qml` (singleton; light and dark; values from Global Constraints), `qml/AppBar.qml`, `qml/ShiftStrip.qml`, `qml/qmldir`, `tests/qml_harness.py`
- Test: `tests/test_inspect_qml.py`

- [ ] **Step 1: Failing test** `test_shell_loads_at_every_size`: sizes 980×620, 1366×768, 1440×860, 1920×1080, in both light and dark → no QML errors; the app bar is 48 px high and the strip 40 px (find by `objectName`); compact is True below 1600 px width; device labels are hidden below 1500 px (dots only).
- [ ] **Step 2: Run** → FAIL. **Step 3:** implement. Tokens are read from `design.py` palettes through a context property, so there is one source of colour. **Step 4:** PASS. **Step 5: Commit** — "Inspect shell in Qt Quick".

### Task 16: Board track

**Files:**
- Create: `qml/BoardTrack.qml`, `qml/SideSegment.qml`
- Test: `tests/test_inspect_qml.py`

- [ ] **Step 1: Failing tests** `test_two_sides_share_the_width`, `test_twelve_sides_fit_at_1366` (each segment ≥ 64 px, none clipped), `test_more_than_twelve_scrolls_to_current` (16 sides, current index 14 visible).
- [ ] **Step 2–4:** implement and PASS. **Step 5: Commit** — "Board track".

### Task 17: Stage

**Files:**
- Create: `qml/Stage.qml`, `qml/FaultBox.qml`
- Test: `tests/test_inspect_qml.py`

- [ ] **Step 1: Failing tests** `test_reject_marks_every_failure_on_the_picture` (FaultBox count == failures count, positions map image px → item px within 2 px), `test_turn_state_shows_live_and_outline`, `test_jump_to_fault_zooms_to_its_box` (after 300 ms the box is centred ±8 px).
- [ ] **Step 2–4:** implement and PASS. **Step 5: Commit** — "Stage with faults, live view and outline".

### Task 18: Decision column and failed checks

**Files:**
- Create: `qml/DecisionColumn.qml`, `qml/FailedCheck.qml`, `qml/PrimaryButton.qml`
- Test: `tests/test_inspect_qml.py`

- [ ] **Step 1: Failing tests** `test_each_state_shows_its_copy_and_button` (six states, copy from Task 13), `test_column_width_500_or_380`, `test_failed_check_shows_value_limit_and_margin`.
- [ ] **Step 2–4:** implement and PASS. **Step 5: Commit** — "Decision column".

### Task 19: Motion that never loops at rest

**Files:**
- Modify: QML from Tasks 15–18
- Test: `tests/test_inspect_qml.py`

- [ ] **Step 1: Failing tests** `test_no_frames_at_rest` (count `frameSwapped` over 1.5 s in the accept state → 0 after the 180 ms reveal), `test_sweep_runs_only_while_inspecting`.
- [ ] **Step 2–4:** implement with `OpacityAnimator`/`ScaleAnimator`/`XAnimator` only; durations from Global Constraints. PASS. **Step 5: Commit** — "Inspect motion".

### Task 20: Keys inside the Quick view

**Files:**
- Modify: `qml/InspectView.qml`, `vision_station/ui/main_window.py` (forward unhandled keys from the container to the window's `QAction`s)
- Test: `tests/test_inspect_qml.py`

- [ ] **Step 1: Failing test** `test_f5_f6_ctrlz_esc_work_with_focus_in_quick`: focus the Quick view, send F5 → `capture_next` called; Ctrl+Z → `undo_last_job`; Esc → `cancel_board`; F6 → `scan_now`; Ctrl+2 → Build.
- [ ] **Step 2–4:** implement and PASS. **Step 5: Commit** — "Shortcuts inside Inspect".

## Phase 4 — switch the operator view

### Task 21: Embed lazily, tear down safely

**Files:**
- Modify: `vision_station/ui/main_window.py` (`_build_workspace` ~5062, `show_run_view`, `QuickBuild.closeEvent`, `Station.shutdown`, `main`)
- Test: `tests/test_inspect_embed.py`

- [ ] **Step 1: Failing tests**
  - `test_quick_view_is_made_on_first_show_only`: a hidden QuickBuild (as Vision Result builds it) → `qb._inspect_view is None` after a full board.
  - `test_closing_during_an_inspection_exits_cleanly` (Review Focus 3): subprocess runs a window, starts a run and closes → exit code 0 and no child process left.
  - `test_software_backend_when_d3d11_fails`: with `vision_station.ui.inspect.backend.probe` monkeypatched to return False → `QQuickWindow.graphicsApi()` is Software and the view still loads with no errors.
- [ ] **Step 2–4:** implement with `QWidget.createWindowContainer(QQuickView)` in the run page; the view is deleted in `closeEvent` before Station shutdown. Add `vision_station/ui/inspect/backend.py`: `probe() -> bool` (a 1×1 offscreen D3D11 Quick render in a subprocess at first start, result cached in QSettings `inspect/rhi`). On False, set `QQuickWindow.setGraphicsApi(QSGRendererInterface.Software)` before the first view. PASS. **Step 5: Commit** — "Inspect on Qt Quick in the window".

### Task 22: Retire the widget run view

**Files:**
- Modify: `vision_station/ui/main_window.py` (operator path stops building `JobGrid`, `VerdictBanner`, `BoardPanel`, `FailedChecks`, `DeviceChips`), `vision_station/ui/simple_view.py`, `vision_station/ui/barcode_panel.py` (keep `BarcodeBar` logic, drop its operator widgets), tests that read their labels: `tests/test_board_cycle.py`, `tests/test_banner_a.py`, `tests/test_glass_and_layout.py`, `tests/test_quickbuild.py`
- Test: those files

- [ ] **Step 1:** change the assertions on widget text (e.g. `boardPanel.next.text()` "Job 2 of 3") to the model (`qb.inspect_model.title`, `SidesModel` states). Run → FAIL where the widgets are still read.
- [ ] **Step 2:** remove the widgets from the operator path and keep their logic where Vision Result uses it (`results_app/app.py` reads `qb.cycle`, `qb.last_cycle`, `scan_loop()`, not widgets; verify).
- [ ] **Step 3:** run the full suite `python -m pytest -q` (both engine modes for the board, quickbuild and results-app files) → all PASS, process exit code 0.
- [ ] **Step 4: Commit** — "Operator view is Qt Quick only".

## Phase 5 — package and verify

### Task 23: Exe with Qt Quick and the engine

**Files:**
- Modify: `packaging/vision_station.spec` (stop excluding `PySide6.QtQuick`, `PySide6.QtQml` for VisionStation; add `vision_station/ui/inspect/qml` as data; QtQuick plugins and `qml/QtQuick` imports), `packaging/build.py` (smoke: `VisionStation.exe --engine-selftest` → "engine ok")
- Test: `build/packed-smoke.log`

- [ ] **Step 1:** `python packaging/build.py` → staged build succeeds; ZIP integrity check passes; installed `projects/` names, sizes and mtimes unchanged (existing build checks).
- [ ] **Step 2:** `dist/VisionStation/VisionStation.exe --engine-selftest` → exit 0, "engine ok".
- [ ] **Step 3:** launch the exe; run a 2-side demo board; Task Manager shows one engine child; closing leaves none.
- [ ] **Step 4: Commit** — "Exe ships Qt Quick and the engine".

### Task 24: Targets met, then the line

- [ ] **Step 1:** `python benchmarks/bench_ui.py --image <20MP>` (plain and `--glass`) → switch < 50 ms, board window-thread < 16 ms per result, resize ≤ 16 ms, 0 paints/s at rest, idle CPU < 2%. Record the before and after in `build/bench-ui.jsonl`.
- [ ] **Step 2:** on the line PC with an authorized test board: real scanner (COM8), camera (192.168.3.6), light; Front → Back → verdict → XML; Undo; Cancel; engine kill test via Task Manager → "Engine restarted" and the board continues.
- [ ] **Step 3:** report the results to the user. Update memory (`vision-result-app`, new `inspect-qtquick` memory).
