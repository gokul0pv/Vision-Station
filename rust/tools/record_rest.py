"""Records the smaller parts of the engine, for crates/vs-engine/tests/rest.rs.

    PYTHONPATH=tools python tools/record_rest.py <Python app's folder> <out folder> small|teach|learn

Exposure (measured, told in words, searched for with a camera made here), the
picture colour, and a side's teaching table: examples, test, tune, train,
small pictures."""
import json
import os
import random
import shutil
import sys

import record_advanced as B          # its boards
import cv2
import numpy as np
from vision_station.core import exposure as E, job as J, picture_colour as P

OUT, PART = B.OUT, sys.argv[3]          # three parts, to be made side by side
R = random.Random(5)
rows = []


def put(kind, **k):
    rows.append(dict(kind=kind, **k))


def scene(n):
    """A small picture: dull, wide or washed out, with a few bright spots."""
    g = np.random.default_rng(n)
    lo, hi = sorted(int(v) for v in g.integers(0, 256, 2))
    a = g.integers(lo, hi + 1, (90, 120, 3))
    a = cv2.GaussianBlur(a.astype(np.uint8), (0, 0), [0.6, 2, 5][n % 3])
    for _ in range(int(g.integers(0, 6))):
        c = tuple(int(v) for v in g.integers(60, 256, 3))
        cv2.circle(a, (int(g.integers(0, 120)), int(g.integers(0, 90))), int(g.integers(1, 14)), c if n % 4 else (255, 255, 255), -1)
    return a


def save(name, img):
    cv2.imwrite(os.path.join(OUT, name + ".png"), img)
    return name


def small_ones():
    BIG = np.clip(cv2.resize(scene(3), (1904, 1210)).astype(int) + np.random.default_rng(1).integers(-9, 9, (1210, 1904, 3)), 0, 255).astype(np.uint8)
    pics = [save("s%02d" % n, scene(n)) for n in range(40)]
    grey = [save("g%d" % n, scene(n)[:, :, 0]) for n in range(3)]
    dark = [save("d%d" % n, np.full((40, 50, 3), v, np.uint8)) for n, v in enumerate((0, 30, 59, 60, 89, 90, 200, 245, 253, 254, 255))]
    save("big", BIG)
    load = lambda n: cv2.imread(os.path.join(OUT, n + ".png"), cv2.IMREAD_UNCHANGED)
    ROIS = [None, None, [10, 10, 40, 30], [-20, -5, 60, 40], [100, 80, 90, 90], [500, 500, 10, 10], [5.9, 7.2, 1.5, 0.4], [30, 30, 0, -4]]
    for n in pics + grey + dark + ["big"]:
        for roi in R.sample(ROIS, 4):
            for why in ("colour", "presence", "count"):
                put("advise", picture=n, roi=roi, purpose=why, out=E.advise(load(n), roi, why))
    # a camera made here: the scene's light times the exposure
    for i in range(70):
        n, gain = R.choice(pics + dark), 10 ** R.uniform(-3, 2.5)
        roi, lo, hi = R.choice(ROIS), R.choice([0.02, 0.05, 1.0]), R.choice([10.0, 33.3, 100.0])
        target, steps, last = R.choice([0.05, 0.05, 1.0, 5.0]), R.choice([12, 12, 3]), R.choice([None] * 6 + [0, 1, 2, 5])
        at = {"ms": 0, "n": 0}
        light = load(n).astype(np.float64) * gain

        def set_exposure(ms):
            at["ms"] = ms
            at["n"] += 1

        def grab():
            return None if last is not None and at["n"] > last else np.minimum(light * at["ms"], 255).astype(np.uint8)
        put("find", picture=n, gain=gain, roi=roi, lo=lo, hi=hi, target=target, steps=steps, last=last,
            out=E.find_exposure(grab, set_exposure, roi, lo, hi, target, steps))
    for n in pics + grey + dark + ["big"]:
        m = P.measure(load(n), R.choice([1.35, 1.0, 1.23456]))
        put("measure", picture=n, out=P.measure(load(n)), matrix=None if m is None else P.matrix(P.measure(load(n))).tolist())
    for i in range(60):
        n = R.choice(pics + grey[:1])
        p = {"black": R.choice([0, 0, 12, 40, 200]), "white": R.choice([255, 255, 170, 201, 90]), "saturation": R.choice([1.0, 1.0004, 1.35, 1.5, 0.0, 2.5])}
        cv2.imwrite(os.path.join(OUT, "t%02d.png" % i), P.apply(load(n), p))
        put("apply", picture=n, params=p, out="t%02d" % i)
    VAL = [None, 0, 1, 12, 255, 254.9, "12", "x", " 7 ", "1.5", True, False, [], {}, 1.35, 1.0, 1.0009]
    for i in range(150):
        p = {k: R.choice(VAL) for k in ("black", "white", "saturation", "other") if R.random() < .7}
        put("clean", params=p, out=P.clean(p))
    for p in (None, 3, [], "a", {}):
        put("clean", params=p, out=P.clean(p))
    for i in range(90):
        said = []
        for _ in P.OPTIONS:
            one = {k: R.choice([None, 0, 0.0, R.randint(1, 240), R.uniform(150, 240), 200, 201]) for k in ("parts", "parts_found", "text") if R.random() < .9}
            said.append(R.choice([one] * 8 + [None, "broken"]))
        left, stop = list(said), R.choice([99] * 8 + [2])
        n = R.choice(pics[:6] + grey[:1])

        def judge(img):
            v = left.pop(0)
            if v == "broken":
                raise RuntimeError("no answer")
            return v
        best, got = P.choose(load(n), judge, stop=lambda: len(said) - len(left) >= stop)
        put("choose", picture=n, said=said, stop=stop, best=best, rows=got)



# the teaching table
W, H = B.W, B.H
ALIGN = {"id": "fix", "type": "align", "params": {"roi": [30, 30, 90, 80], "min_score": 0.5, "search": 120}}
CASES = {
    "presence": {"id": "chip", "type": "presence", "params": {"roi": [110, 120, 110, 110], "min_score": 0.6, "fixture": "fix"}},
    "turned": {"id": "chip", "type": "presence", "params": {"roi": [110, 120, 110, 110], "angle": 12, "min_score": 0.95, "fixture": "fix"}},
    "learned": {"id": "face", "type": "trained_surface", "params": {"roi": [340, 120, 130, 110], "fixture": "fix"}},
    "wrongkind": {"id": "face", "type": "anomaly", "params": {"roi": [340, 120, 130, 110], "fixture": "fix"}},
    "aligned": {"id": "fix", "type": "align", "params": {"roi": [30, 30, 90, 80], "min_score": 0.5, "search": 120}},
    "blob": {"id": "n", "type": "count_blob", "params": {"roi": [110, 120, 110, 110]}},
}


def scratched(img, n):
    img = img.copy()
    cv2.line(img, (360, 140 + 7 * n), (430, 190 - 6 * n), (210, 210, 210), 3 + n)
    return img


def table(name, tool, good, bad, steps):
    root = os.path.join(OUT, "job-" + name)
    shutil.rmtree(root, ignore_errors=True)
    job = J.create_job(root, name)
    side = job.add_side("top", "Top", B.board(1), ([] if tool["id"] == "fix" else [ALIGN]) + [json.loads(json.dumps(tool))])
    for lab, some in (("ok", good), ("ng", bad)):
        d = side.training_dir(tool["id"], lab)
        os.makedirs(d, exist_ok=True)
        for i, img in enumerate(some):
            cv2.imwrite(os.path.join(d, "%s_%02d.png" % (lab, i)), img)
    open(os.path.join(side.training_dir(tool["id"], "ok"), "notes.txt"), "w").close()
    open(os.path.join(side.training_dir(tool["id"], "ok"), "ok_99.png"), "w").close()   # not a picture
    shutil.rmtree(root + "-start", ignore_errors=True)
    shutil.copytree(root, root + "-start")
    base = os.path.join(side.folder, "")
    plain = lambda v: json.loads(json.dumps(v).replace(json.dumps(base)[1:-1], ""))
    done = []
    for step in steps:
        try:
            if step == "test":
                out = side.evaluate_tool(tool["id"])
                out = dict(out, said=list(J.evaluation_summary(out)))
            elif step == "tune":
                out = side.tune_threshold(tool["id"])
            elif step == "train":
                out = side.train_tool(tool["id"])
            else:
                out = []
                # the app keeps small pictures by file and region but not by size: the
                # second size asked for got the first one's. Forgotten, so each is made.
                side.__dict__.pop("_thumbs", None)
                for k, (path, _l) in enumerate(side.training_images(tool["id"])):
                    t = side.region_thumb(next(t for t in side.spec["tools"] if t["id"] == tool["id"]), path, *step)
                    f = "%s-%d-%d.png" % (name, step[0], k)
                    if t is not None:
                        cv2.imwrite(os.path.join(OUT, f), t)
                    out.append(None if t is None else f)
        except Exception as e:
            out = {"error": [type(e).__name__, str(e)]}
        done.append({"step": step, "out": plain(out), "tools": plain(side.spec["tools"])})
    put("side", job="job-%s-start" % name, tool=tool["id"], steps=done)
    shutil.rmtree(root)


b = B.board
good = [B.moved(b(20 + i), 5 * i - 8, 9 - 4 * i, 0.3 * i) for i in range(5)]
gone = [B.moved(b(40 + i, missing=(0,)), 6 - 5 * i, 3 * i) for i in range(3)]
pale = [b(50 + i, pale=(0,)) for i in range(2)]
lost = cv2.rectangle(b(60), (20, 20), (130, 130), (150, 175, 150), -1)
small = [120, 90]
if PART == "small":
    small_ones()
    for good_n, bad_n, rej, esc in [(3, 2, 0, 0), (3, 2, 1, 0), (3, 2, 2, 0), (3, 2, 0, 1), (3, 2, 1, 2), (3, 0, 0, 0), (0, 2, 0, 0), (3, 0, 1, 0)]:
        ev = {"rows": [0], "ok_total": good_n, "ng_total": bad_n, "false_rejects": rej, "escapes": esc}
        put("summary", ev=ev, out=list(J.evaluation_summary(ev)))
elif PART == "teach":
    table("clear", CASES["presence"], good, gone, ["test", small, [60, 20], "tune", "test"])
    table("overlap", CASES["presence"], good + gone[:1], gone[1:] + good[:1], ["test", "tune"])
    table("strict", CASES["turned"], good, pale + gone[:1], ["test", small, "tune", "test"])
    table("lost", CASES["presence"], good[:2] + [lost], [lost], ["test", small, "tune", "train"])
    table("onlygood", CASES["presence"], good[:2], [], ["test", "tune"])
    table("empty", CASES["presence"], [], [], ["test", small, "tune"])
    table("fixture", CASES["aligned"], good[:3], [lost], ["test", "tune", "test"])
    table("blob", CASES["blob"], good[:2], gone[:1], ["test", "tune"])
else:
    table("learned", CASES["learned"], good + [b(70 + i) for i in range(3)], [scratched(b(80 + i), i) for i in range(3)], ["test", "train", "test", small, "tune"])
    table("mixed", CASES["learned"], [b(70 + i) for i in range(4)], [scratched(b(80), 1), b(90), scratched(b(81), 2), b(91)], ["train", "test"])
    table("wrongkind", CASES["wrongkind"], good[:2], [scratched(b(80), 1)], ["test", "train", "test"])
    table("nogood", CASES["learned"], [], [scratched(b(80), 1)], ["train"])
with open(os.path.join(OUT, "rest-%s.jsonl" % PART), "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(len(rows), "recorded")
