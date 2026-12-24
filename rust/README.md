# Vision Station in Rust

A desktop program for checking parts by camera on a production line. An engineer teaches an inspection once, on the picture of a good part: where the part is, and what has to be right on it (parts present, colours, printed text, codes, sizes, scratches, trained networks). The line then gets Accept or Reject for every part, with the failed checks marked, a results database, pictures, XML reports and a TCP connection for the line.

This is a port of the whole Python application [`..`](..), made to give the same answers: the same project files, the same settings, the same words. No Python is left in it.

**State: every part is ported and gives Python's answers, but it has not run on a line yet.** Use the Python application there until it has. What is ported and how it was compared: [PORT.md](PORT.md).

## Build and run on a Mac (for development)

Needs Rust, a C++ compiler, cmake, and the Python application beside this folder.

```sh
tools/build_opencv.sh <opencv_contrib_python-5.1.0.95 source folder>    # once, about 10 minutes
python3.12 -m venv .check/venv && .check/venv/bin/pip install onnxruntime==1.32.0
.check/venv/bin/python tools/get_models.py ..            # once: networks and ONNX Runtime
VS_HOME=$PWD cargo run --release -p vs-app
```

`VS_HOME` is the folder with `models/`, `runtime/`, `projects/` and `logs/`; without it the program looks beside itself. `vision-station --help` lists the options: `--check` (what this PC has and what is missing).

`cargo run --release -p vs-package --bin vision-run -- package.vsp picture.png` runs an exported job on one picture, without windows.

## Build for Windows

On a Mac or Linux, with MinGW (`brew install mingw-w64`, `rustup target add x86_64-pc-windows-gnu`):

```sh
tools/build_opencv_mingw.sh <opencv_contrib_python-5.1.0.95 source folder>    # once
packaging/build_on_mac.sh          # dist/program and a zip with everything a PC needs
```

The script names the DLLs it needs beside the program (ONNX Runtime with DirectML, Microsoft's C++ runtime). This build has no Intel IPP: pictures are computed as on the Mac where the program was compared with Python.

On Windows, with Visual Studio 2022 or later with C++, rustup and Inno Setup 6 - **these two have never been run**:

| Command | Makes |
|---|---|
| `packaging\build.bat` | OpenCV (the first time), `VisionStation.exe`, `vision-run.exe`, and in `dist\program` everything a PC needs |
| `packaging\package.bat` | the same, then `dist\VisionStation-<version>-Setup.exe` |

The networks are taken from `models/` (or the folder `VS_MODELS` names). What is not there is listed in `dist/missing.txt`: the part finder's and the surface check's networks and the trainer `vforge.exe` are not public and have to be copied from the PC that has them.

Basler cameras need the pylon software from Basler on the PC, the trainer's window needs Microsoft Edge WebView2 (part of Windows 11). Neither is in the package.

## Test

`tools/check.sh` compares this program with the Python one: scripts in `tools/record_*.py` run Python on generated cases, the Rust tests have to give the same answers. It makes what it needs in `.check/`. One crate alone: `cargo test --release -p vs-engine`. The numbers are in [PORT.md](PORT.md).

## What was tested only with stand-ins

Nothing here has met the real thing yet:

| Part | Tested with |
|---|---|
| Windows | not at all; some crates were type-checked for it |
| Basler camera | a made-up camera, and a small library in place of Basler's |
| Light and barcode scanner | made-up serial ports |
| The line | conversations over TCP on one computer |
| Graphics card | not at all; the networks ran on the processor |
| Find parts, deep surface check | small networks made for the test, not the real ones |
| Teaching a job's own network | a script in place of the trainer `vforge` |
| DataMatrix and Code 128 | not compared: Python's readers for them were not on the Mac |

## What is not ported

- The classic window (`--classic`), Vision Glass (the web page view, `--glass`) and the separate results program (`VisionResult.exe`).
- OpenVINO: networks run in ONNX Runtime, on the processor or through DirectML or CUDA. On a PC without a graphics card this may be slower than Python.
- The Python runtime inside exported packages: `.vsp` files are run with `vision-run`.

Differences made on purpose, and faults of the Python program that were kept, are listed in [PORT.md](PORT.md).

## Where things are

| | |
|---|---|
| `crates/` | the program: `vs-engine` (checks, networks, training), `vs-cv` (OpenCV), `vs-core`, `vs-store`, `vs-package` (results, files, packages), `vs-camera`, `vs-light`, `vs-line` (hardware), `vs-station` (everything together, without windows), `vs-ui`, `vs-canvas`, `vs-win-*` (windows), `vs-app` (the program itself) |
| `tools/` | recordings of Python, the comparison, OpenCV, networks, licences |
| `packaging/` | the Windows package |

## Licence

MIT, © 2026 Gokul PV ([packaging/LICENSE.txt](packaging/LICENSE.txt)). What it uses from others is in [packaging/THIRD-PARTY.txt](packaging/THIRD-PARTY.txt), made with `tools/licences.py`.
