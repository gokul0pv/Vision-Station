"""Records light tuning, diagnostics and the labelled dataset, for
crates/vs-engine/tests/tuning.rs.

    python tools/record_tuning.py <Python app's folder> <out folder> <recorded parts folder>

The camera is made here: a scene's light times the level and the exposure. The
part finder's network is the one tools/record_parts.py made (its set "pieces")."""
import copy
import json
import os
import random
import shutil
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO, OUT, HOME = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), os.path.join(os.path.abspath(sys.argv[3]), "pieces", "home")
os.environ.update(VS_PART_MODEL=os.path.join(HOME, "models", "parts", "parts_general.onnx"), VS_BACKBONE=os.path.join(HOME, "backbone.onnx"),
                  VS_OCR_MODELS=os.path.join(HERE, "models", "ocr"), VS_DEVICE="CPU")
sys.path.insert(0, REPO)
import cv2
import numpy as np
from vision_station import paths
paths.MODELS = os.path.join(HOME, "models")
from vision_station.core import dataset as D, diagnostics as G, light_tuning as L

shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(OUT)
R = random.Random(8)
rows = []


def put(kind, **k):
    rows.append(dict(kind=kind, **k))


def scene(n, w=120, hh=90):
    g = np.random.default_rng(n)
    lo, hi = sorted(int(v) for v in g.integers(5, 256, 2))
    a = cv2.GaussianBlur(g.integers(lo, hi + 1, (hh, w, 3)).astype(np.uint8), (0, 0), [.6, 1.5, 4][n % 3])
    for _ in range(int(g.integers(0, 9))):
        cv2.circle(a, (int(g.integers(0, w)), int(g.integers(0, hh))), int(g.integers(2, 16)), tuple(int(v) for v in g.integers(0, 256, 3)), -1)
    if n % 5 == 4:                         # moved while it was taken
        a = cv2.blur(a, (15, 1) if n % 2 else (1, 15))
    return a


def save(name, img):
    cv2.imwrite(os.path.join(OUT, name + ".png"), img)
    return name


PICS = {save("s%02d" % n, scene(n)): scene(n) for n in range(30)}
PICS.update({save("f%d" % n, np.full((40, 50, 3), v, np.uint8)): np.full((40, 50, 3), v, np.uint8) for n, v in enumerate((0, 1, 30, 120, 220, 254, 255))})
PICS.update({save("g%d" % n, scene(n)[:, :, 1]): scene(n)[:, :, 1] for n in range(4)})
big = np.clip(cv2.resize(scene(3), (1904, 1210)).astype(int) + np.random.default_rng(1).integers(-9, 9, (1210, 1904, 3)), 0, 255).astype(np.uint8)
PICS[save("big", big)] = big
for n in range(2):                         # boards with parts and print
    src = cv2.imread(os.path.join(os.path.dirname(HOME), "b%d_640_0.png" % n))
    PICS[save("board%d" % n, src)] = src


# ---------------------------------------------------------------- the light
KEYS = ("level", "exposure_ms", "mean", "clip", "dark", "detail", "parts", "parts_found", "text", "score")
row = lambda r: {k: r.get(k) for k in KEYS}


def said(r):
    return {"level": r["level"], "exposure_ms": r.get("exposure_ms"), "ai": r["ai"], "best": row(r["best"]), "rows": [row(x) for x in r["rows"]], "exposures": len(r.get("exposure_rows") or []),
            "words": [L.describe(dict(r, seconds=12.4)), L.describe(dict(r, seconds=.5, chosen_by="person"))], "top": [[row(x) for x in L.top_settings(r, n)] for n in (5, 2)]}


REAL = L.ai_stats
for name, img in PICS.items():
    put("measure", picture=name, out={k: v for k, v in L.picture_stats(img).items()})
    for c in ("B", "G", "R", "", "X")[:4]:
        put("mono", picture=name, channel=c, out=save("m_%s_%s" % (name, c), L.to_mono(img, c)))
small = [n for n in PICS if n[0] in "sg"]
for i in range(150):
    real = i >= 144                        # judged by the networks themselves
    name = "board%d" % (i % 2) if real else R.choice(small)
    light = PICS[name].astype(np.float64)
    gain, base = R.choice([.006, .0105, .02, .05]) if not real else .008, R.choice([5.0, 12.5, 33.333, 80.0, .1])
    levels = R.choice([list(L.LEVELS)] * 3 + [[10, 250], [128], [240, 255], [255, 32, 96]]) if not real else [64, 128, 255]
    use_ai, fine = real or R.random() < .7, not real and R.random() < .8
    stop, last = R.choice([999] * 6 + [0, 1, 4, 9]), R.choice([999] * 9 + [3, 14])
    if real:
        stop = last = 999
    script = [R.choice([{"parts": R.choice([0.0, R.uniform(0, 60)]), "parts_found": R.randint(0, 70), "text": R.choice([0.0, R.uniform(0, 300)])}] * 6 +
                       [{"parts": None, "parts_found": 0, "text": R.uniform(0, 9)}, {"parts": None, "parts_found": 0, "text": None}]) for _ in range(20)]
    if R.random() < .2:
        script = [{"parts": None, "parts_found": 0, "text": None}] * 20
    at, sets, told = {"level": 0, "ms": base, "n": 0, "ai": 0}, [], []

    def set_level(v):
        at["level"] = v
        sets.append(v)

    def set_ms(v):
        at["ms"] = v
        sets.append(v)

    def grab():
        at["n"] += 1
        return None if at["n"] > last else np.minimum(light * gain * at["level"] * at["ms"] / base, 255).astype(np.uint8)

    def scripted(_img):
        at["ai"] += 1
        return dict(script[at["ai"] - 1])
    L.ai_stats = REAL if real else scripted
    tell = lambda i, n, r: told.append([i, n, r["level"]])
    halt = lambda: at["n"] >= stop
    out = {}
    try:
        r = L.find_best_level(set_level, grab, levels, use_ai, tell, halt, fine)
        out["level"] = said(r)
        out["exposure"] = said(L.find_best_exposure(r, set_ms, grab, base, use_ai=use_ai, progress=tell, stop=halt, done=len(r["rows"]), total=R.choice([None])))
    except (RuntimeError, ValueError) as e:     # ValueError: no picture scored above nothing
        out["error"] = [type(e).__name__, str(e)]
    put("tune", picture=name, gain=gain, base=base, levels=levels, use_ai=use_ai, real=real, fine=fine, stop=stop, last=last, script=script, out=out, sets=sets, told=told)

# ---------------------------------------------------------------- diagnostics
ROIS = [None, [10, 10, 40, 30], [-20, -5, 60, 40], [100, 80, 90, 90], [500, 500, 10, 10], [5.9, 7.2, 1.5, .4], [30, 30, 0, -4]]
for name, img in PICS.items():
    for roi in ROIS if name[0] != "b" else ROIS[:2]:
        put("quality", picture=name, roi=roi, out=G.image_quality(img, roi))
TYPES = list(G.THRESHOLDS) + ["measure", "color_ratio"]
KEY = {"min_score", "min_confidence", "confidence", "threshold", "deltaE_max"}
for i in range(120):
    tools = [{"id": "t%d" % k, "type": R.choice(TYPES), "params": {q: R.choice([.7, .5, 0, 0.0, None, "", "0.6", " .5 ", "x", True, 30, R.random()]) for q in KEY if R.random() < .8}} for k in range(R.randint(0, 7))]
    if tools and R.random() < .3:
        tools[0].pop("params")

    def result():
        got = [{"tool_id": t["id"], "type": t["type"], "status": R.choice(["pass", "fail", "error"]), "score": R.choice([.7, .71, .55, 0.0, 1.0, R.random()]), "ms": R.choice([0.0, 0, 3.14159, R.uniform(0, 90)])} for t in tools if R.random() < .9]
        got += [{"tool_id": "gone", "type": "ocr", "status": "pass", "score": .5}] if R.random() < .2 else []
        return dict({"tools": got}, **({"total_ms": R.choice([0.0, 120.456, 55])} if R.random() < .7 else {}))
    some = [result() for _ in range(R.randint(0, 5))]
    one = result()
    put("robust", result=one, results=some, recipe={"tools": tools}, margins=G.margin_report(one, {"tools": tools}), timing=G.timing_report(one), stability=G.stability_report(some))


# ---------------------------------------------------------------- the dataset
def files(root):
    out = {}
    for d, _s, fs in os.walk(root):
        for f in fs:
            p = os.path.join(d, f)
            b = open(p, "rb").read()
            out[os.path.relpath(p, root).replace(os.sep, "/")] = len(b) if f.endswith((".png", ".jpg")) else b.decode("utf-8")
    return dict(sorted(out.items()))


for i in range(24):
    job = os.path.join(OUT, "data%02d" % i)
    os.makedirs(os.path.join(job, "images"))
    n = R.choice([0, 1, 2, 3, 5, 11, 60 if i < 3 else 7])
    names = ["p%02d%s" % (k, R.choice([".png", ".b.png", " x.png", "ö.png", ".jpg"])) for k in range(n)]
    for f in names:
        cv2.imwrite(os.path.join(job, "images", f), cv2.resize(PICS[R.choice(small)], (R.choice([40, 64]), 48)))
    if n > 2:
        open(os.path.join(job, "images", "broken.png"), "w").close()
        names += ["broken.png", "missing.png"]
    shutil.copytree(job, job + "-start")
    d, steps = D.Dataset(job), []

    def step(what, *a):
        given = copy.deepcopy(a)           # removing a class changes the boxes in place
        try:
            got = getattr(d, what)(*a)
            if what == "export":
                got["path"] = os.path.relpath(got["path"], job)
        except Exception as e:
            got = {"error": [type(e).__name__, str(e)]}
        p = d.path
        steps.append({"do": what, "with": [x if x != out_dir else "out" for x in given], "got": got, "saved": open(p, encoding="utf-8").read() if os.path.exists(p) else None, "stats": d.stats(), "warnings": d.warnings()})
    out_dir = os.path.join(job, "out")
    for c in R.sample(["scratch", " dent ", "", "Größe", "scratch", "ic", "it's"], R.randint(0, 6)):
        step("add_class", c)
    for f in R.sample(names, len(names)):
        m = R.choice([0, 1, 2, 3, 12])
        step("set", f, [{"cls": R.randrange(max(1, len(d.classes))) if R.random() < .97 else 9, "x": R.choice([-3, 5, R.uniform(-5, 50)]), "y": R.choice([0, 7, R.uniform(-5, 40)]), "w": R.choice([1, 0, 20, R.uniform(0, 80)]), "h": R.choice([1.5, 12, 99])} for _ in range(m)])
    if d.classes and R.random() < .7:
        step("remove_class", R.choice(d.classes))
    step("remove_class", "nothing")
    step("export", out_dir)
    got = {k: v.replace(job.replace("\\", "/"), "<job>") if isinstance(v, str) else v for k, v in files(out_dir).items()} if os.path.isdir(out_dir) else None
    shutil.rmtree(job)
    put("dataset", job=os.path.basename(job) + "-start", steps=steps, files=got)

# scores alone: white that is there at every level, and a little burnt out
for i in range(120):
    base = R.choice([0.0, .003, .05, .07, .09, .2])
    tries = [{"level": lv, "mean": R.random(), "clip": base + R.choice([0.0, .004, .006, .009, R.uniform(0, .12)]), "dark": R.choice([0.0, .019, .03, R.uniform(0, .1)]), "detail": R.uniform(1, 40),
              "parts": R.choice([None, 0.0, R.uniform(0, 60)]), "parts_found": R.randint(0, 60), "text": R.uniform(0, 200)} for lv in sorted(R.sample(range(1, 256), R.randint(1, 9)))]
    given = copy.deepcopy(tries)
    L.score(tries)
    try:
        best = L.choose(tries)
        out = {"scores": [t["score"] for t in tries], "level": best["level"], "words": L.describe({"best": best, "level": best["level"], "ai": True, "rows": tries, "seconds": 3.0})}
    except ValueError as e:
        out = {"scores": [t["score"] for t in tries], "error": str(e)}
    put("score", tries=given, out=out)
# a picture going out of focus
for k in range(40):
    name = "blur%02d" % k
    img = cv2.GaussianBlur(scene(3 if k % 2 else 6, 200, 160), (0, 0), .3 + .06 * k)
    save(name, img)
    put("quality", picture=name, roi=None, out=G.image_quality(img))

with open(os.path.join(OUT, "tuning.jsonl"), "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(len(rows), "recorded;", sum("error" in r["out"] for r in rows if r["kind"] == "tune"), "searches of the light stopped with an error;",
      sum(r["out"].get("exposure", {}).get("exposure_ms", r["base"]) != r["base"] for r in rows if r["kind"] == "tune"), "changed the exposure")
