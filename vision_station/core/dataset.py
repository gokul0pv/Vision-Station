"""Labelled dataset for a model.

Labels live in `projects/<model>/dataset/labels.json` alongside the test images,
so the labelling you do in the app is the same data you train from — nothing gets
retyped or re-drawn.

Export writes a standard YOLO-format folder (images, labels, data.yaml) and a
train.bat that trains it with Vision on Rust (models/forge/vforge.exe), this
application's own detector: no Python and no Ultralytics on the training PC.
"""

import json
import os
import random
import shutil

IMG_EXT = (".png", ".jpg", ".jpeg", ".avif", ".bmp", ".tif", ".tiff")

CLASS_COLORS = ["#00A8FF", "#FF3B9A", "#18C25A", "#FFA000", "#B36BFF",
                "#FF6B4A", "#00D4C8", "#FFE14A", "#7A8CFF", "#FF5C8A"]


class Dataset:
    def __init__(self, project_folder):
        self.folder = project_folder
        self.dir = os.path.join(project_folder, "dataset")
        os.makedirs(self.dir, exist_ok=True)
        self.path = os.path.join(self.dir, "labels.json")
        self.classes = []
        self.boxes = {}          # image filename -> [ {cls, x, y, w, h} ]
        self.load()

    # -- persistence -----------------------------------------------------
    def load(self):
        if os.path.exists(self.path):
            with open(self.path, "r", encoding="utf-8") as f:
                d = json.load(f)
            self.classes = d.get("classes", [])
            self.boxes = d.get("boxes", {})
        return self

    def save(self):
        from vision_station.core import atomic
        atomic.write_json(self.path, {"classes": self.classes, "boxes": self.boxes}, indent=1)

    # -- classes ---------------------------------------------------------
    def add_class(self, name):
        name = name.strip()
        if name and name not in self.classes:
            self.classes.append(name)
            self.save()
        return self.classes.index(name) if name in self.classes else -1

    def remove_class(self, name):
        if name not in self.classes:
            return
        idx = self.classes.index(name)
        self.classes.remove(name)
        for img, bs in self.boxes.items():
            kept = []
            for b in bs:
                if b["cls"] == idx:
                    continue
                if b["cls"] > idx:
                    b["cls"] -= 1
                kept.append(b)
            self.boxes[img] = kept
        self.save()

    def color(self, cls_idx):
        return CLASS_COLORS[cls_idx % len(CLASS_COLORS)]

    def name(self, cls_idx):
        return self.classes[cls_idx] if 0 <= cls_idx < len(self.classes) else "?"

    # -- boxes -----------------------------------------------------------
    def get(self, image_name):
        return self.boxes.get(image_name, [])

    def set(self, image_name, boxes):
        self.boxes[image_name] = boxes
        self.save()

    def stats(self):
        per_class = {c: 0 for c in self.classes}
        labelled = 0
        for bs in self.boxes.values():
            if bs:
                labelled += 1
            for b in bs:
                n = self.name(b["cls"])
                per_class[n] = per_class.get(n, 0) + 1
        return {"images_labelled": labelled,
                "total_boxes": sum(len(b) for b in self.boxes.values()),
                "per_class": per_class}

    def warnings(self):
        """The things that actually ruin a model. Surfacing them before training
        is far cheaper than discovering them after a four-hour run."""
        w = []
        s = self.stats()
        if not self.classes:
            w.append("No classes defined yet.")
        if s["images_labelled"] < 50:
            w.append(f"Only {s['images_labelled']} labelled images. Aim for 100 or more "
                     "per class, shot across the lighting and part variation you "
                     "actually see on the line.")
        for name, n in s["per_class"].items():
            if n == 0:
                w.append(f"Class '{name}' has no examples — it cannot be learned.")
            elif n < 40:
                w.append(f"Class '{name}' has only {n} examples. Under about 40 the "
                         "model will miss it often.")
        counts = [n for n in s["per_class"].values() if n]
        if len(counts) > 1 and max(counts) > 8 * min(counts):
            w.append("Classes are badly imbalanced. The rare class will be "
                     "under-detected; add more examples of it.")
        return w

    # -- export ----------------------------------------------------------
    def export(self, out_dir, val_split=0.2, seed=0):
        images_dir = os.path.join(self.folder, "images")
        names = [n for n in sorted(self.boxes)
                 if self.boxes[n] and os.path.exists(os.path.join(images_dir, n))]
        if not names or not self.classes:
            raise ValueError("Nothing to export — label some images first.")

        random.Random(seed).shuffle(names)
        cut = max(1, int(len(names) * (1 - val_split))) if len(names) > 1 else 1
        split = {"train": names[:cut], "val": names[cut:] or names[:1]}

        for sub in ("train", "val"):
            os.makedirs(os.path.join(out_dir, "images", sub), exist_ok=True)
            os.makedirs(os.path.join(out_dir, "labels", sub), exist_ok=True)

        import cv2
        from vision_station.core import imio
        for sub, items in split.items():
            for n in items:
                src = os.path.join(images_dir, n)
                shutil.copy(src, os.path.join(out_dir, "images", sub, n))
                img = imio.imread(src)
                if img is None:
                    continue
                H, W = img.shape[:2]
                lines = []
                for b in self.boxes[n]:
                    x, y, w, h = b["x"], b["y"], b["w"], b["h"]
                    x, y = max(0, x), max(0, y)
                    w, h = min(w, W - x), min(h, H - y)
                    if w <= 1 or h <= 1:
                        continue
                    lines.append(f"{b['cls']} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} "
                                 f"{w / W:.6f} {h / H:.6f}")
                stem = os.path.splitext(n)[0]
                with open(os.path.join(out_dir, "labels", sub, stem + ".txt"),
                          "w", encoding="utf-8") as f:
                    f.write("\n".join(lines))

        yaml = ["path: " + os.path.abspath(out_dir).replace("\\", "/"),
                "train: images/train", "val: images/val", "", "names:"]
        yaml += [f"  {i}: {c}" for i, c in enumerate(self.classes)]
        with open(os.path.join(out_dir, "data.yaml"), "w", encoding="utf-8") as f:
            f.write("\n".join(yaml) + "\n")

        # newline: cmd.exe wants Windows line ends
        with open(os.path.join(out_dir, "train.bat"), "w", encoding="utf-8",
                  newline="\r\n") as f:
            f.write(TRAIN_SCRIPT)
        with open(os.path.join(out_dir, "README.txt"), "w", encoding="utf-8") as f:
            f.write(TRAIN_README.format(train=len(split["train"]), val=len(split["val"]),
                                        classes=", ".join(self.classes)))
        return {"train": len(split["train"]), "val": len(split["val"]),
                "classes": len(self.classes), "path": os.path.abspath(out_dir)}


TRAIN_SCRIPT = r"""@echo off
rem Train this dataset with Vision on Rust, then export it to ONNX for the line.
rem vforge.exe: beside this file, on PATH, or set VFORGE to its full path
rem (an installed Vision Station has it in models\forge\).
setlocal
cd /d "%~dp0"
if "%VFORGE%"=="" (
  if exist "%~dp0vforge.exe" (set "VFORGE=%~dp0vforge.exe") else (set "VFORGE=vforge.exe")
)
rem size n (fastest) .. l; 640 px; mirror off: a mirrored board is a different part
"%VFORGE%" train --data data.yaml --out runs --size n --imgsz 640 --epochs 150 ^
  --batch 16 --patience 40 --degrees 8 --translate 0.08 --scale 0.25 --fliplr 0
if errorlevel 1 (echo Training failed. & pause & exit /b 1)
echo.
echo Copy runs\best.onnx to projects\^<model^>\models\
pause
"""

TRAIN_README = """Detector dataset exported from Vision Station

  train images : {train}
  val images   : {val}
  classes      : {classes}

On a PC with a graphics card (any make, 4 GB or more), with Vision on
Rust's vforge.exe beside this file, on PATH, or named by VFORGE:

    train.bat

Training prints mAP50 ("map50") after every pass. Read the best like this:

    above 0.95   ready for the line
    0.85 - 0.95  usable, expect occasional misses
    below 0.85   more labelled images, not more epochs

The model is runs\\best.onnx. Copy that file into
    projects\\<your model>\\models\\
then in Vision Station add a "Detect with YOLO" tool and point its
Model file setting at it. No GPU is needed to run it.
"""
