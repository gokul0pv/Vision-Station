# What is ported, and how it was compared

Every part of the Python application is ported except those named in the [README](README.md). A script runs Python on generated cases from a fixed seed; the Rust tests have to give the same answers. All of this ran on a Mac (Apple M2), on the processor.

| Crate in `crates/` | What it holds | Compared with Python |
|---|---|---|
| `vs-core` | settings table, barcode rules, terminals, XML report, board cycle, history | 20,280 cases, 0 differ |
| `vs-store` | results database, result pictures' names, picture search, job files, drafts | 13,029 cases, 0 differ (drafts not compared) |
| `vs-cv` | OpenCV 5.1.0 through a small C++ bridge, and numpy's exact arithmetic and random numbers | 682 answers, 0 differ |
| `vs-engine` | all 40 check types (`ocr_auto` and `text_detect` of earlier recipes were missing until 23 December; 91 checks, 0 differ), the job runner, result drawings, text reader, code reader, trained surface and its training | 8,744 classic and 674 network checks, 0 differ |
| | the job's own network, which confirms part and text checks (`advanced.rs`) | 150 inspections, 0 differ |
| | training that network, from camera pictures to the finished job (`training.rs`) | 17 sessions, 914 tiles, 0 differ |
| | exposure, picture colour, a check's teaching table: test, tune, train (`exposure.rs`, `picture_colour.rs`, `side.rs`) | 1,110 cases, 0 differ |
| | Find parts and the parts library (`part_finder/`, `part_library.rs`) | 661 cases, 0 differ |
| | light tuning, diagnostics, labelled dataset and its export (`light_tuning.rs`, `diagnostics.rs`, `dataset.rs`) | 967 cases, 0 differ |
| `vs-line` | the TCP server the line talks to | 40 conversations, 0 differ |
| `vs-camera` | camera, settings, white balance, thread; Pylon through its C library | 4,546 cases, 0 differ, with a made-up camera |
| `vs-light` | light, scanner, firewall | 69,107 comparisons, 0 differ, with made-up ports |
| `vs-package` | job packages, installation check, AVIF, writing result pictures | 59 + 400 + 296 + 116 + 137 and more, 0 differ |
| `vs-os` | what the PC has, free disk space, stopping leftover trainers | own tests only; type-checks for Windows |

The rows of the engine, line and small crates were compared on 23 December 2026 with `tools/check.sh`: nothing differed. After it, 160 cases were added for light tuning and diagnostics, and that test was run again alone: nothing differed. The case counts of the first three crates are from 22 December; their tests passed again.

Find parts was compared with small networks made in `tools/record_parts.py`: the real part model and backbone are not on this Mac, so **how well it finds real parts was not tested**, only that Rust and Python do the same with the same network.

Training was compared with a stand-in for the trainer (`tools/fake_vforge.sh`), so the learning itself was not run. The real trainer, `vforge`, comes from the `Vision-on-Rust` project and is started as a separate program, as Python does. Teaching with it has never been tried from the Rust app.

## Speed

Whole jobs on that Mac, the checks alone, Python against Rust, medians, the same answers:

| Job | Python | Rust |
|---|---|---|
| board with many parts | 839 ms | 639 ms |
| trained networks | 584 ms | 556 ms |
| much printed text | 1904 ms | 1636 ms |

## Differences allowed on purpose

- Drawn places may differ by 0.001 px, and the angle of a picture's edges (`edge_angle`) by 0.001 degrees.
- Codes are read by other decoders (`rxing`), so Rust may read a code Python missed, if it is really printed there. Which decoder read it, and the order of several, are not compared.
- An invalid pattern is worded differently. If Python read no code, it never noticed the bad pattern and said "fail"; Rust read the code and says "error". This was added on 22 December for one recorded check.

## Faults of the Python application repaired here

Each has a test of its own that failed before the repair.

| Python | Rust | Test |
|---|---|---|
| a picture is written into the file that is there; equal pictures of copied jobs are one file, so a new reference in one job changes the other's | written beside it, then put in its place | vs-engine `tests/files.rs` |
| a result picture the disk refuses counts as written | not counted, no cut-off file stays, the status line says "Result picture not saved: ..." for 15 s. Dropped because the disk is too slow: said too, and a picture to delete (Undo) is never dropped | `tests/files.rs`; vs-station `tests/threads.rs` |
| an unplugged webcam stays "alive" and is never opened again | without a picture for 5 s it ends, the next part opens it again. Windows numbers cameras anew when one is pulled out: another camera under the same number is refused until the program is started again | vs-camera `tests/threads.rs`; no real webcam |
| PLCs switched off keep their place among the 8 | the system asks silent ones after 30 s, then 4 times every 5 s, and drops the dead | vs-line `src/lib.rs`: that it is asked for; no dead PLC tried |
| with broadcast on, an error without any result makes the next good run INCOMPLETE | forgotten with its run, and once the same job has a result after it | vs-line `tests/agree.rs` |
| two programs unpack a new package into one folder at once | one at a time (`<folder>.lock` beside the unpacked copy) | vs-package `tests/agree.rs` |
| a failed import leaves half a job in projects | nothing stays | vs-package `tests/agree.rs` |
| a new job is listed first, where its pictures come from is written after; when that fails (disk full) it inspects its own teach picture and always passes | recipe and picture source are one write, before the job is listed; a job or application that cannot be finished leaves no folder | vs-store `tests/new_job.rs`; vs-station `tests/threads.rs` |

## What the comparisons do not prove

- **Planted bugs missed.** Engine: 3 of 13 missed; two are nearly the same as the original, the third needs a recorded case with exactly 7 points for `find_ellipse`. Network checks: 3 of 10 missed: the text height rule in `reader.rs` (`thick(l) >= 0.5 * tall`), and in `tools/text.rs` the stray-mark cut (`STRAY_CUT`) and the 0.6 floor on a single line's confidence. **Those rules have no case that tests them yet.**
- Find parts: 16 of 16 planted bugs noticed, after cases were added for two that were missed. Tuning, diagnostics and dataset: 13 of 14 noticed, after cases were added for three; the last, a tie between two equal light levels, cannot happen.
- **Never run:** Windows, graphics card, camera, light, scanner, a real line.
- DataMatrix and Code 128 style codes were not compared: Python's readers for them are not installed on this Mac.
- OpenVINO is not ported. On Windows, ship the DirectML build of `onnxruntime.dll`.

## Problems found in the Python app and kept

- It crashes with `KeyError: 'find_picture'` when `qtawesome` is not installed.
- On the processor, a text check that compares with the part's barcode can run before the code is read, and then silently skips the comparison. Rust compares correctly.
- With a network that turns its boxes, or in a turned area, Find parts fails on a grey picture. Rust searches it.
- The teaching table keeps small pictures without their size, so the second size asked for gets the first one's picture.
- Light tuning stops with "max() iterable argument is empty" when every picture is burnt out or black. Rust says the same; the window should put it in better words.
- The barcode "symbology" value is the text of a point array, not the kind of code. Rust gives the real kind.
- `calibrate_scale` under Align's board map loses the scale for later checks.
- `fixture_npoint` remembers its reference points by reference only, so another job can get them.
- With pictures kept for the editor, a check can draw another's blobs through the previous picture's turn, and the region plot of many-sided `find_circle` and `find_ellipse` is masked from the wrong place. Neither is ported.
