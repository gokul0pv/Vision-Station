# Inspect redesign on Qt Quick, with inspection in its own process

Date: 2026-12-15 · Branch `vision-next` · Approved by the user ("GO FOR A").
Visual reference: `scratchpad/mock/brief.html` and the six `st_*.png` state mockups
(ready, inspecting, turn the board, reject, accept, 6 sides at 1366 × 768). These
are company-image mockups and stay local. They are not committed.

## Intent

The operator view of Vision Station feels sluggish in both the source and the exe.
The user wants a professional, smooth front end where animations and the models
both run smoothly. The Inspect screen is rebuilt to the approved design and drawn
by Qt Quick on the GPU. Inspections move to a separate process, so the models
never hold the window up.

## Measured problem (20 MP pictures, this PC, before)

| What | Now | Cause |
|---|---|---|
| Inspect → Build → History → Inspect | ~450 ms, up to 1 s | `QuickBuild._maximize` → `showMaximized` of every MDI document on each switch (0.95 s / 12 calls) |
| Result shown | ~370 ms per board | `ImageCanvas.set_image` downsizes 20 MP with `cv2.resize` on the window thread (1.1 s / 41 calls); `_show_queue_entry` `imdecode` on the window thread |
| Resize | 80–150 ms | every canvas refits its full picture |
| Board open, idle | 85 repaints/s | `Spinner` in `BoardPanel`, 40 ms timer |
| Frosted glass on | ~2× all of the above | whole-window recomposition |

Profiler: `scratchpad/idle_cpu.py` (+ `prof_run.py`). It is kept as the benchmark for the targets below.

## Goals

1. Inspect looks like the approved mockups: app bar, board track, stage, decision column and shift strip.
2. Animations hold 60 fps while an inspection runs. At rest nothing redraws.
3. The window thread never decodes, scales or inspects a full-resolution picture.
4. Targets: view switch < 50 ms; result on screen < 16 ms of window-thread work after it arrives; resize within one frame; idle 0 repaints/s; idle CPU < 2%.
5. Board behaviour is unchanged: scan → one side per Capture/F5 → Undo/Cancel → verdict → XML. This includes the no-barcode one-side-per-Run fix from 2026-12-15.
6. The design scales from 1 to 12 sides and from 1366 × 768 to 4K at 200%.

## Non-goals

- Build (JobEditor, GuidePanel, tool editors) and History keep their widgets in this project. They are restyled to the same tokens later.
- No change to inspection algorithms, recipes (.vsp/.json), results files, XML or hardware drivers.
- Vision Result's web UI is not redesigned. It must keep working.

## Anti-goals (a failure even if it "works")

- Any job's picture lands on the wrong side, or a side is captured twice or together with another.
- A second camera, light or scanner connection is opened (the engine process must not touch hardware).
- Teaching edits are not seen by the next inspection.
- The exe loses projects on build, or the process exits non-zero after tests.
- Colour is used decoratively (colour means state only).

## Constraints

- PySide6 6.12, Python 3.12, Windows 11. Qt Quick renders with Direct3D11 here, confirmed by probe.
- A `QQuickView` must be destroyed before `QApplication` exits, or the process segfaults (probe exit 139). The Station's `shutdown` path must handle it, like the QThread joins already in `Station.shutdown`.
- `packaging/vision_station.spec` excludes `PySide6.QtQuick` / `QtQml` for VisionStation.exe. They must be included, plus the `.qml` files as data.
- Vision Result drives a hidden QuickBuild. The Quick view is created lazily, only when the Inspect view is first shown on screen.
- Line PCs: i3 with an iGPU, low-DPI 1366 × 768. A software Quick backend must still work. Set via `QSG_RHI_BACKEND` fallback, decided by a startup probe.
- Company images and names are never committed. Tests use `projects/demo_led_panel`.

## Approaches considered

| | Approach | Trade-off | Decision |
|---|---|---|---|
| A | **Qt Quick Inspect + inspection process** | Smooth animations even under load (Quick render thread, Animators); models isolated from the window by a process boundary. Biggest change: IPC for pictures and results, plus new QML. | **Chosen** |
| B | Lean Qt Widgets | Fixes the measured stalls cheaply, but animations stay on the window thread and stutter while Python holds the GIL during inspection. | Rejected. Its quick wins are still taken in phase 0 for Build/History. |
| C | Web front (WebEngine) | GPU compositing, but every 20 MP result must be JPEG-encoded into the browser, with ~150 MB more RAM. | Rejected for the station. |

## Design

### Process layout

```
VisionStation.exe (window process)                 engine process (spawned, same exe)
  QuickBuild (widgets: Build, History, Settings)     EngineHost
  Station  ── hardware: camera, light, scanner       loads projects read-only from disk
          ── EngineClient ─── pipe (commands/results) ──►  project.inspect(...)
                          ─── shared memory (pictures) ─►  per job, workers as today
  Inspect (Qt Quick, QQuickView in a window container)
          ◄── StationModel (QObject properties + list models)
          ◄── PreviewCache (image provider, screen-size QImages, built off-thread)
```

- **Hardware stays in the window process.** The camera grab already runs on its own thread (`_grab_thread`). The picture is written once into a shared-memory block and the engine reads it there. Only a handle crosses the pipe.
- **EngineHost** (`vision_station/engine/host.py`, new) is a `multiprocessing` spawn child. On start it receives the application's job list and project folders and loads the projects, models and OCR, then warms up. Commands: `load(app)`, `reload(pid)`, `inspect(seq, pid, shm_name, shape, dtype, code, rule)`, `stop()`. Replies: `done(seq, pid, result)` and `failed(seq, pid, text)`. Result arrays (annotated/input images) come back in shared memory, the rest as a picklable dict.
- **EngineClient** replaces `_Worker` behind the same Station signals (`jobResult`, `runFinished`, `runError`, `warmedUp`). `Station.run_once`, the board cycle and Vision Result therefore keep their callers and tests.
- **Teaching stays in-process.** `_PreviewWorker` keeps using the window process's projects. When a job is saved, Station sends `reload(pid)` so the next inspection uses the edit. A run started while a reload is pending waits for its acknowledgement.
- **Models load once per role.** The window process stops loading inspection models at application open. It loads a job's models only when that job is opened in Build (teach preview), and frees them when the editor closes. Otherwise every OCR, part-finder and advanced model would sit in RAM and DirectML twice on the line PC. Advanced training already writes model files, and finishing it sends `reload(pid)`.
- **Fallback.** If the engine process fails to start or dies, Station falls back to today's in-process `_Worker`, logs it and shows "Engine restarted" in the shift strip. One respawn is tried on the next run.
- **Packaging.** The engine is the same exe started with `--engine`, through `multiprocessing.freeze_support()`. There is no second binary.

### Inspect view (Qt Quick)

- `vision_station/ui/inspect/` (new): `InspectView.qml`, components `AppBar`, `BoardTrack`, `SideSegment`, `Stage`, `DecisionColumn`, `FailedCheck`, `ShiftStrip`, plus `tokens.js`, which mirrors `design.py` colours (light and dark).
- Python side: `StationModel(QObject)` with properties `state` (ready / inspecting / turn / accept / reject / error), `boardCode`, `activeSide`, `nextAction{text, button, key}`, `progress`, `counts`, `lastBoards`, `devices`. List models: `SidesModel` (name, state, sub-status, time) and `FailuresModel` (crop URL, name, where, value, limit, margin). Updated only from existing hooks: `_show_cycle`, `_refresh_banner`, `_job_result` and `_refresh_counts`.
- Pictures: `PreviewCache` builds, per result and off the window thread, a stage preview at the stage's device-pixel size, the fault crops and a reference outline. It serves them through a `QQuickAsyncImageProvider` (`image://station/<pid>/<version>/<kind>`). Zoom requests tiles of the full image, made on demand on the cache thread.
- Embedding: `QWidget.createWindowContainer(QQuickView)` replaces the run-view MDI frame in `_build_workspace`. The window container keeps Quick's threaded render loop; a QQuickWidget would render on the window thread and is ruled out for that reason.
- Motion: Animators (`OpacityAnimator`, `ScaleAnimator`, `XAnimator`) for the verdict reveal, side change and fault zoom, so they run on the render thread. A sweep runs while inspecting, driven by real progress. Nothing loops at rest.
- Input: F5 Capture, F6 Scan, Ctrl+Z Undo, Esc Cancel, Ctrl+1/2/3 views. These are the existing `QAction` shortcuts, kept working when focus is inside the Quick view.
- Responsive rules: column 500 px at ≥ 1600 px width and 380 px below. Track segments share width with a minimum of 64 px (number and icon only). Above 12 sides the track scrolls with the current side kept in view. Device labels fold to dots below 1500 px.

### Phase 0 quick wins (Build/History, kept widgets)

- `_maximize` stops re-maximising every MDI document on a view switch. Views become pages of a `QStackedWidget`.
- `ImageCanvas.set_image` takes a pre-scaled pyramid built on a worker thread. `_show_queue_entry` decodes off-thread.
- The `Spinner` stops when not visible. Glass is off by default on line PCs (profile-based).

## Phases (each shippable, tests green)

0. Quick wins above, with benchmark numbers before and after.
1. EngineHost + EngineClient behind the existing Station API. The full suite runs both in-process and out-of-process (parametrised fixture).
2. PreviewCache + image provider; StationModel / SidesModel / FailuresModel, unit-tested without QML.
3. QML Inspect view to mockup parity in all six states at 980 × 620, 1366 × 768, 1440 × 860 and 1920 × 1080, light and dark. Screenshot tests from offscreen `QQuickView.grabWindow()`.
4. Switch the Run view to Quick. Retire `JobGrid`, `VerdictBanner`, `BoardPanel` and `FailedChecks` from the operator path. Move the tests that read their labels to the models.
5. Packaging: spec includes QtQuick/QML and the qml files; the engine is started via `--engine`. Verify the exe on this PC, then on a line PC with the real camera, scanner and light.

## What is left to the builder

- Exact IPC framing (`multiprocessing.connection` vs Qt local socket), as long as no picture is pickled.
- QML file split and naming within `ui/inspect/`.
- Whether the margin bar is drawn in QML Shapes or Canvas.
- How many engine workers to use: today's `_Worker.workers` rule applies inside the engine.

## Calls made without asking (check these)

- Build and History stay on widgets in this project and are restyled later.
- The engine process loads projects read-only; teaching stays in the window process with `reload(pid)`.
- Glass is off by default on line PCs.
- No XML for boards started without a barcode (already shipped).
