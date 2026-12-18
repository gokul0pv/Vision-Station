r"""Make models/parts/parts_general.onnx, the network behind Find parts: our
own one-class "part" detector, trained with Vision on Rust (vforge.exe) --
no Ultralytics code or weights (the YOLOE model it replaced was AGPL-3.0).

The recipe (scripts/part_model/):

  1. FICS-PCB boards, DSLR pictures and their component boxes:
         python scripts/part_model/get_fics.py D:\findparts\fics
     (only s*/DSLR/{img,annotation} pulled out of the zips; ~10 GB)
  2. Tiles of 640 px at five scales, only inside each board's labelled area;
     boards s29-s31 are the test set:
         python scripts/part_model/build_parts_ds.py D:\findparts\fics D:\findparts\parts_fics
  3. The line's own boards: each job's teaching-run tiles (a Model teaching
     run's data folder), checked parts only, marked `partial` -- their other
     parts are not labelled, so Vision on Rust does not count them as
     background:
         python scripts/part_model/build_mix.py D:\findparts\parts_fics D:\findparts\parts_mix <job data>...
  4. Train and export (this script):
         python scripts/make_part_model.py D:\findparts\parts_mix [--start earlier.vfm]

Trained 2026-12-07 in three rounds, each started from the one before: FICS
(30 boards) + two line jobs, n at 640, 16 passes from scratch; + two more line
jobs and stronger colour changes, 15 passes; + a fifth line job (129 checked
parts, pale board), 12 passes. Round two was measured on that fifth job
before it was taught: 38 of 129 found (YOLOE 27); after round three, 88.

The FICS dataset's licence is not stated (its paper is CC BY): fine for use
in-house; ask its authors before shipping a product with this model.
"""
import argparse
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "models", "parts", "parts_general.onnx")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", help="the dataset folder (images/, labels/, data.yaml)")
    ap.add_argument("--runs", default=None, help="where the training goes (default <data>_runs)")
    ap.add_argument("--start", help="a .vfm to start from")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    from vision_station.core import advanced
    exe = advanced.forge_cmd()
    if exe is None:
        raise SystemExit("Vision on Rust (models/forge/vforge.exe) is not installed")
    runs = a.runs or os.path.abspath(a.data).rstrip("\\/") + "_runs"
    cmd = exe + ["train", "--data", a.data, "--out", runs, "--size", "n", "--imgsz", "640",
                 "--epochs", str(a.epochs), "--batch", str(a.batch), "--patience", "6",
                 "--hsv_s", "0.7", "--hsv_v", "0.4"]
    if a.start:
        cmd += ["--start", a.start]
    print(" ".join(cmd), flush=True)
    if subprocess.call(cmd) != 0:
        raise SystemExit("training failed")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    shutil.copyfile(os.path.join(runs, "best.onnx"), OUT)
    print("model: %s" % OUT)


if __name__ == "__main__":
    main()
