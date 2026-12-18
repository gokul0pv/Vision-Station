"""FICS-PCB DSLR boards -> one-class "part" tiles for Vision on Rust.
python build_parts_ds.py <fics dir> <out dir>
Tiles of 640 px at several scales, only inside each board side's labelled
area (outside it parts exist but carry no labels). Boards s29-s31 = val."""
import csv, glob, json, os, sys
import cv2
import numpy as np

T = 640
SCALES = (0.22, 0.32, 0.45, 0.65, 0.9)
VAL = {"s29", "s30", "s31"}
MIN_VIS = 0.6

src, out = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(0)
for sp in ("train", "val"):
    for sub in ("images", "labels"):
        os.makedirs(os.path.join(out, sub, sp), exist_ok=True)
n = {"train": 0, "val": 0}
boxes_n = {"train": 0, "val": 0}
for ann in sorted(glob.glob(os.path.join(src, "s*", "DSLR", "annotation", "*.csv"))):
    board = ann.split(os.sep)[-4] if os.sep in ann else ann.replace("\\", "/").split("/")[-4]
    stem = os.path.splitext(os.path.basename(ann))[0]
    img_p = os.path.join(os.path.dirname(os.path.dirname(ann)), "img", stem + ".tif")
    if not os.path.isfile(img_p):
        print("no image", img_p); continue
    rows = list(csv.DictReader(open(ann, encoding="utf-8", errors="replace")))
    B = []
    for r in rows:
        try:
            b = json.loads(r["component_location"])
            if b.get("name") != "rect": continue
            B.append([b["x"], b["y"], b["x"] + b["width"], b["y"] + b["height"]])
        except Exception:
            pass
    if not B:
        continue
    img = cv2.imread(img_p, cv2.IMREAD_COLOR)
    B = np.float32(B)
    H, W = img.shape[:2]
    ex0, ey0 = max(0, B[:, 0].min() - 60), max(0, B[:, 1].min() - 60)
    ex1, ey1 = min(W, B[:, 2].max() + 60), min(H, B[:, 3].max() + 60)
    sp = "val" if board in VAL else "train"
    for s in SCALES:
        im = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        bs = B * s
        x0, y0, x1, y1 = int(ex0 * s), int(ey0 * s), int(ex1 * s), int(ey1 * s)
        if min(x1 - x0, y1 - y0) < T * 0.5:
            continue
        ox, oy = rng.integers(0, T // 2, 2)
        xs = list(range(x0 - int(ox), max(x0 + 1, x1 - T // 2), T * 3 // 4))
        ys = list(range(y0 - int(oy), max(y0 + 1, y1 - T // 2), T * 3 // 4))
        for ty in ys:
            for tx in xs:
                tx0, ty0 = max(x0, tx), max(y0, ty)
                tile = np.full((T, T, 3), 114, np.uint8)
                crop = im[ty0:min(y1, ty0 + T), tx0:min(x1, tx0 + T)]
                tile[:crop.shape[0], :crop.shape[1]] = crop
                cw, ch = crop.shape[1], crop.shape[0]
                c = bs - np.float32([tx0, ty0, tx0, ty0])
                cl = np.clip(c, 0, [cw, ch, cw, ch])
                area = (c[:, 2] - c[:, 0]) * (c[:, 3] - c[:, 1])
                vis = np.maximum(0, cl[:, 2] - cl[:, 0]) * np.maximum(0, cl[:, 3] - cl[:, 1])
                keep = (vis >= MIN_VIS * area) & (np.minimum(cl[:, 2] - cl[:, 0], cl[:, 3] - cl[:, 1]) >= 6) \
                    & (np.maximum(cl[:, 2] - cl[:, 0], cl[:, 3] - cl[:, 1]) <= 0.9 * T)
                if not keep.any():
                    continue
                name = "%s_%s_%03d_%d_%d" % (board, stem, int(s * 100), tx0, ty0)
                cv2.imwrite(os.path.join(out, "images", sp, name + ".png"), tile)
                with open(os.path.join(out, "labels", sp, name + ".txt"), "w") as f:
                    for b in cl[keep]:
                        f.write("0 %.6f %.6f %.6f %.6f\n" % ((b[0] + b[2]) / 2 / T, (b[1] + b[3]) / 2 / T,
                                                           (b[2] - b[0]) / T, (b[3] - b[1]) / T))
                n[sp] += 1
                boxes_n[sp] += int(keep.sum())
    print(board, stem, len(B), "boxes", n, flush=True)
with open(os.path.join(out, "data.yaml"), "w") as f:
    f.write("path: %s\ntrain: images/train\nval: images/val\nnames:\n  0: part\n" % out.replace("\\", "/"))
print("tiles", n, "boxes", boxes_n)
