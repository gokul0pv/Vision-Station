"""FICS tiles + our own jobs' tiles (checked parts only, marked `partial`).
python build_mix.py <fics ds> <out> <own ds>...   (own ds = a teaching-run data folder,
classes part=0, text=1; only part boxes kept)"""
import glob, os, shutil, sys

fics, out = sys.argv[1], sys.argv[2]
own = sys.argv[3:]
for sp in ("train", "val"):
    for sub in ("images", "labels"):
        os.makedirs(os.path.join(out, sub, sp), exist_ok=True)


def link(a, b):
    if os.path.exists(b):
        return
    try:
        os.link(a, b)
    except OSError:
        shutil.copyfile(a, b)


n = {"fics": 0, "own": 0, "own_boxes": 0}
for sp in ("train", "val"):
    for img in glob.glob(os.path.join(fics, "images", sp, "*.png")):
        name = os.path.basename(img)
        link(img, os.path.join(out, "images", sp, name))
        link(os.path.join(fics, "labels", sp, name[:-4] + ".txt"),
             os.path.join(out, "labels", sp, name[:-4] + ".txt"))
        n["fics"] += 1
for k, d in enumerate(own):
    for img in glob.glob(os.path.join(d, "images", "train", "*.png")):
        name = "own%d_%s" % (k, os.path.basename(img))
        lab = os.path.join(d, "labels", "train", os.path.basename(img)[:-4] + ".txt")
        lines = [l for l in open(lab).read().splitlines() if l.split() and l.split()[0] == "0"] \
            if os.path.isfile(lab) else []
        if not lines:
            continue
        link(img, os.path.join(out, "images", "train", name))
        with open(os.path.join(out, "labels", "train", name[:-4] + ".txt"), "w") as f:
            f.write("partial\n" + "\n".join(lines) + "\n")
        n["own"] += 1
        n["own_boxes"] += len(lines)
with open(os.path.join(out, "data.yaml"), "w") as f:
    f.write("train: images/train\nval: images/val\nnames:\n  0: part\n")
print(n)
