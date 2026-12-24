"""Records whole inspections by the Python app, for crates/vs-engine/tests/agree.rs.

    python tools/record_engine.py <Python app's folder> <out folder> [jobs] [seed]

Random jobs over generated boards: every check type this version runs, its
settings drawn from the app's own settings table, its region upright, turned,
round, many-sided, or partly outside the picture. The answer kept is the whole
result, apart from its id and times."""
import json
import math
import os
import random
import sys
import zlib

REPO, OUT = os.path.abspath(sys.argv[1]), sys.argv[2]
JOBS, SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 150, int(sys.argv[4]) if len(sys.argv) > 4 else 1222
sys.path.insert(0, REPO)
import cv2
import numpy as np
from vision_station.core import annotate, calibration, scale
from vision_station.core.engine import Project
from vision_station.tools import construct_tools

SCHEMA = json.load(open(os.path.join(os.path.dirname(__file__), "../crates/vs-core/data/schema.json")))["schema"]
os.makedirs(OUT, exist_ok=True)
R = random.Random(SEED)
rows = []
W, H = 900, 640
SCREWS = [(70, 70), (830, 70), (70, 570), (830, 570)]
LEDS = [(300 + 60 * i, 150) for i in range(5)]
PADS = [(200 + 40 * i, 500) for i in range(8)]
PARTS = [(150 + 110 * i, 260, 56, 34) for i in range(6)] + [(150 + 110 * i, 330, 56, 34) for i in range(6)]
RING, OVAL, BAR = (700, 440, 46), (520, 430, 70, 40), (120, 400, 300, 26)


def sig(a):
    a = np.ascontiguousarray(a)
    return "%s %08x" % ("x".join(map(str, a.shape)), zlib.crc32(a.tobytes()))


def board(seed, off=(), missing=(), odd=(), bead_gap=False):
    r = np.random.default_rng(seed)
    img = np.full((H, W, 3), (60, 105, 45), np.uint8)
    cv2.rectangle(img, (20, 20), (W - 20, H - 20), (72, 122, 56), -1)
    for k in range(70):                                    # tracks, the same on every board
        q = np.random.default_rng(900 + k)
        a = (int(q.integers(30, W - 30)), int(q.integers(30, H - 30)))
        b = (a[0] + int(q.integers(-90, 90)), a[1]) if k % 2 else (a[0], a[1] + int(q.integers(-90, 90)))
        cv2.line(img, a, b, (85, 150, 75), 2, cv2.LINE_AA)
    for (x, y) in SCREWS:
        cv2.circle(img, (x, y), 17, (170, 175, 180), -1, cv2.LINE_AA)
        cv2.circle(img, (x, y), 17, (90, 90, 95), 2, cv2.LINE_AA)
        cv2.line(img, (x - 9, y - 5), (x + 9, y + 5), (60, 60, 60), 3, cv2.LINE_AA)
    for i, (x, y) in enumerate(LEDS):
        c = [(40, 40, 230), (60, 220, 60), (230, 90, 40), (60, 220, 230), (240, 240, 240)][i]
        cv2.circle(img, (x, y), 13, tuple(v // 5 for v in c) if i in off else c, -1, cv2.LINE_AA)
    for i, (x, y) in enumerate(PADS):
        cv2.rectangle(img, (x, y), (x + 18, y + 44), (185, 200, 205), -1)
    for i, (x, y, w, h) in enumerate(PARTS):
        if i in missing:
            continue
        dx, dy = (7, 4) if i in odd else (0, 0)
        cv2.rectangle(img, (x + dx, y + dy), (x + w + dx, y + h + dy), (35, 35, 38), -1)
        cv2.rectangle(img, (x + dx + 4, y + dy + 4), (x + dx + 12, y + dy + h - 4), (200, 200, 205), -1)
        cv2.putText(img, str(100 + i * 7), (x + dx + 16, y + dy + 23), 0, .45, (210, 210, 210), 1, cv2.LINE_AA)
    x, y, q = RING
    cv2.circle(img, (x, y), q, (205, 205, 210), -1, cv2.LINE_AA)
    cv2.circle(img, (x, y), 18, (30, 30, 32), -1, cv2.LINE_AA)
    x, y, a, b = OVAL
    cv2.ellipse(img, (x, y), (a, b), 12, 0, 360, (25, 30, 120), -1, cv2.LINE_AA)
    x, y, w, h = BAR
    cv2.rectangle(img, (x, y), (x + w, y + h), (225, 225, 230), -1)
    for i in range(9):
        cv2.rectangle(img, (x + 14 + 31 * i, y + 4), (x + 26 + 31 * i, y + h - 4), (30, 30, 30), -1)
    path = np.array([[560, 540], [640, 560], [740, 535], [790, 480]], np.int32)
    cv2.polylines(img, [path], False, (30, 30, 30), 12, cv2.LINE_AA)
    if bead_gap:
        cv2.circle(img, (690, 548), 13, (72, 122, 56), -1)
    return np.clip(img + r.normal(0, 3, img.shape), 0, 255).astype(np.uint8)


def moved(img, dx=0., dy=0., turn=0., zoom=1., gain=1., add=0., blur=0, tilt=0.):
    M = np.vstack([cv2.getRotationMatrix2D((W / 2, H / 2), turn, zoom), [0, 0, 1]])
    M[0, 2] += dx
    M[1, 2] += dy
    M[2, 0] = tilt
    out = cv2.warpPerspective(img, M, (W, H), borderValue=(20, 20, 22)).astype(np.float32) * gain + add
    out = np.clip(out, 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(out, (blur, blur), 0) if blur else out


PICS = {
    "ref": board(1), "same": board(2), "shift": moved(board(3), 6.4, -4.7),
    "turn": moved(board(4), 11, 8, 2.3), "far": moved(board(5, odd=(7,)), -38, 24, -7.5),
    "bad": moved(board(6, off=(1, 3), missing=(2, 9), odd=(5,), bead_gap=True), 2, 1),
    "dark": moved(board(7, off=(0,)), 3, 3, 0.6, gain=.6, add=5), "soft": moved(board(8), 0, 0, blur=9),
    "tilt": moved(board(9, missing=(4,)), 4, -6, 1.1, tilt=2.4e-5), "zoom": moved(board(10), 0, 0, 0, 1.03),
    "blank": np.full((H, W, 3), 127, np.uint8), "small": cv2.resize(board(11), (450, 320), interpolation=cv2.INTER_AREA),
}
for k, v in PICS.items():
    cv2.imwrite(os.path.join(OUT, k + ".png"), v)
FOLDERS = ["plain", "taught", "lens"]
for i, label, names in ((0, "ok", ["same", "shift"]), (3, "ok", ["dark"]), (3, "ng", ["bad"]), (2, "ng", ["bad"]), (5, "ng", ["bad", "far"])):
    d = os.path.join(OUT, "taught", "training", "part%d" % i, label)
    os.makedirs(d, exist_ok=True)
    for n in names:
        cv2.imwrite(os.path.join(d, n + ".png"), PICS[n])
for d in FOLDERS:
    os.makedirs(os.path.join(OUT, d), exist_ok=True)
    open(os.path.join(OUT, d, ".keep"), "w").close()
json.dump({"camera_matrix": [[980.0, 0, 452.5], [0, 978.0, 318.2], [0, 0, 1]], "dist_coeffs": [-.11, .04, .0008, -.0005, 0.0],
           "image_size": [W, H], "mm_per_px": .0513, "rms_px": .2}, open(os.path.join(OUT, "lens", "calibration.json"), "w"))


# ---------------------------------------------------------------- random jobs
AROUND = {
    "align": [(30, 30, 90, 90), (640, 380, 120, 120), (110, 230, 330, 150), (100, 390, 340, 50)],
    "presence": [(x - 4, y - 4, w + 8, h + 8) for x, y, w, h in PARTS] + [(x - 20, y - 20, 40, 40) for x, y in SCREWS],
    "count_template": [(20, 20, W - 40, H - 40), (120, 230, 680, 160)],
    "count_blob": [(270, 120, 300, 60), (190, 480, 350, 80)], "led_glow": [(285, 135, 30, 30)], "color_classify": [(345, 135, 30, 30)],
    "find_line": [(120, 385, 300, 30), (100, 412, 330, 30), (560, 10, 200, 24)],
    "find_circle": [(645, 385, 110, 110), (675, 415, 50, 50), (48, 48, 44, 44), (280, 130, 40, 40)],
    "find_ellipse": [(435, 375, 170, 110), (640, 380, 120, 120)],
    "caliper": [(115, 402, 310, 20), (190, 505, 340, 30)], "measure_length": [(100, 402, 340, 20), (190, 505, 60, 30), (640, 430, 120, 20)],
    "calibrate_scale": [(100, 390, 340, 40), (640, 430, 120, 20)], "bead": [(540, 520, 260, 60)],
    "polar_unwrap": [(645, 385, 110, 110)], "color_segment": [(270, 120, 300, 60), (440, 370, 170, 120)],
}
ANY = [(150, 240, 200, 120), (270, 110, 320, 90), (640, 380, 130, 120), (180, 470, 380, 100), (40, 40, 300, 200)]
COLOURS = ["red", "green", "blue", "yellow", "white", "amber", "off"]
MADE = [k for k in SCHEMA if k not in ("anomaly", "ocr", "ocv", "code_read", "yolo_detect", "yolo_defect", "trained_surface",
                                       "classify", "text_detect", "ocr_auto", "align")]


def drawn(kind, dflt, more):
    if kind == "choice":
        return R.choice(more)
    if kind == "bool":
        return R.random() < .5
    if kind in ("int", "float") and more:
        lo, hi, step = more
        base = dflt or R.choice([0, 1, 5, 20, step * 10])
        v = min(hi, max(lo, base * R.choice([.25, .5, .8, 1, 1, 1.3, 2, 3])))
        return int(round(v)) if kind == "int" else round(v, 3)
    return dflt


def region(ty, p):
    b = R.choice(AROUND.get(ty, ANY)) if R.random() < .93 else (R.randint(-30, W), R.randint(-30, H), R.randint(2, 300), R.randint(2, 300))
    j = R.choice([0, 0, 3, 8])
    p["roi"] = [b[0] + R.randint(-j, j), b[1] + R.randint(-j, j), max(2, b[2] + R.randint(-j, j)), max(2, b[3] + R.randint(-j, j))]
    if R.random() < .1:
        p["roi"] = [v + .37 for v in p["roi"]]
    if R.random() < .22:
        p["angle"] = R.choice([1.5, -4, 12.5, 37, 90, -90, 180])
    u = R.random()
    if ty == "bead" and u < .7:
        p["shape"], p["points"] = "polygon", [[560, 540], [640, 560], [740, 535], [790, 480]]
    elif u < .1:
        p["shape"] = "ellipse"
    elif u < .2:
        x, y, w, h = p["roi"]
        p["shape"] = "polygon"
        p["points"] = [[x + w * a, y + h * b] for a, b in ((.1, .0), (.9, .12), (1., .8), (.45, 1.), (.0, .55))[:R.choice([3, 4, 5, 5])]]


def check(ty, n, before):
    p = {}
    for row in SCHEMA[ty]:
        if R.random() < .3:
            p[row[0]] = drawn(row[1], row[3], row[4] if row[1] != "choice" else row[4])
    cid = "%s%d" % (ty, n)
    if ty not in ("distance", "intersect", "fit_shape", "results_analysis", "data_analysis", "construct", "fixture_npoint",
                  "calibrate_npoint"):
        region(ty, p)
    of = lambda *t: [q["id"] for q in before if q["type"] in t]
    one = lambda *t: R.choice(of(*t) or ["nothing"])
    feats = ("find_line", "find_circle", "find_ellipse", "intersect", "construct", "fit_shape")
    if ty == "align":
        cid = "locate"
        p.update(min_score=R.choice([.3, .5, .6]), method=R.choice(["auto", "auto", "features", "template"]))
        p["angle_range"] = R.choice([[0, 0], [-3, 3], [-8, 8], [2, 2]])
        p.setdefault("angle_step", R.choice([.5, 1, 2]))
        if R.random() < .3:
            p["min_uniqueness"] = R.choice([0, .02, .3])
        for k in ("refine", "pyramid", "board_fit"):
            if R.random() < .2:
                p[k] = False
        if R.random() < .5:
            p.pop("angle", None), p.pop("shape", None)
    elif ty == "count_template":
        p["template_roi"] = R.choice([[50, 50, 40, 40], [146, 256, 64, 42], [288, 138, 24, 24], [198, 498, 22, 48]])
        p["expect_count"] = R.choice([4, 12, 5, 8, None])
    elif ty == "count_blob":
        p["threshold"] = R.choice(["otsu", 120, 150, "90"])
        p["expect_count"] = R.choice([5, 8, None])
    elif ty in ("color_classify", "led_glow"):
        if R.random() < .6 and of("count_blob"):
            p["source"] = one("count_blob")
        n = R.choice([1, 5, 5, 0])
        if ty == "led_glow":
            p["expect_state"] = [R.random() < .8 for _ in range(n)]
        else:
            p["expect"] = (["red", "green", "blue", "yellow", "white"] if n == 5 else [R.choice(COLOURS) for _ in range(n)])
    elif ty in ("distance", "intersect", "construct"):
        p.update({k: one(*feats) for k in ("first", "second", "third") if ty == "construct" or k != "third"})
        if ty == "distance" and R.random() < .25:
            p["second"] = ""
    elif ty == "fit_shape":
        p["source"] = one("count_blob", "count_template")
    elif ty == "fixture_npoint":
        q = of("find_circle", "find_ellipse", "find_line", "intersect")
        p["points"] = R.choice([", ".join(q[:3]), q[:2]]) if q else "a,b"
        p["max_scale_change"] = R.choice([.05, .3])
    elif ty == "calibrate_npoint":
        k = R.choice([.0513, .1037])       # .05 * .05 * a half area is an exact tie: decided by the last digit of numpy's solver
        p["pairs"] = "; ".join("%g,%g = %g,%g" % (x, y, x * k + R.choice([0, .01]), y * k) for x, y in SCREWS[:R.choice([2, 3, 4, 4])])
    elif ty == "bead":
        p["min_contrast"] = R.choice([15, 40, 8])
    elif ty in ("results_analysis", "data_analysis"):
        vals = ["%s.score" % q["id"] for q in before] + ["%s.%s" % (q["id"], k) for q in before for k in {
            "find_circle": ("radius_px", "cx"), "histogram": ("mean", "std"), "count_blob": ("count",), "presence": ("match", "mode"),
            "caliper": ("pitch", "unit"), "align": ("angle_deg", "shift_x_px")}.get(q["type"], ())]
        a, b = R.choice(vals or ["x.y"]), R.choice(vals or ["x.y"])
        if ty == "data_analysis":
            p["source"] = a
            for k in ("lower_limit", "upper_limit"):
                p[k] = R.choice(["", "0.2", 3, None, 250.5])
        else:
            i = R.choice(before)["id"] if before else "x"
            p["expression"] = R.choice([
                "%s > 0.5" % a, "%s > 1 and %s < 40" % (a, b), "not %s.passed" % i, "%s.status == 'pass' or %s >= 2" % (i, b),
                "abs(%s - %s) <= 3" % (a, b), "round(%s, 1) + max(%s, 2, 1.5) * 2 ** 3 %% 5" % (a, b), "0 < %s < 1" % a, "%s / 0" % a,
                "%s >" % a, "__import__('os')", "min(%s, %s) / 4 - -1" % (a, b), "%s < 'a'" % a, "%s if 1 else 2" % a, "x.y + 1", "", "-(%s)" % a,
                "%s == %s" % (a, a), "1 <= 2 <= %s" % a, "%s %% 2 == 1" % a, "[1, 2]", "1 // 2", "min(%s)" % a])
    if ty == "image_process" and "kernel" in p:
        p["kernel"] = R.choice([1, 3, 4, 5, 9, 31])
    if R.random() < .12:
        p["enabled"] = False
    if R.random() < .2:
        p["critical"] = False
    if before and R.random() < .06:
        p["fixture"] = R.choice(["none", "locate", "nothing"] + of("fixture_npoint"))
    made = of("image_process", "affine_transform", "polar_unwrap", "image_combine")
    if made and R.random() < .3 and ty != "align":
        p["capture"] = R.choice(made)
        if "roi" in p and R.random() < .6:
            p["roi"] = [5, 5, R.choice([60, 100]), R.choice([20, 40])]
            p.pop("points", None), p.pop("shape", None)
    if before and R.random() < .05:
        nums = [r[0] for r in SCHEMA[ty] if r[1] in ("int", "float")]
        if nums:
            p["links"] = {R.choice(nums): R.choice(before)["id"] + "." + R.choice(["score", "count", "mean", "status"])}
    if R.random() < .05:
        p["graphics"] = {k: R.random() < .5 for k in ("region", "results", "labels", "search")}
    return {"id": cid, "type": ty, "params": p}


def job():
    tools = []
    if R.random() < .75:
        tools.append(check("align", 0, tools))
    kinds = [R.choice(MADE) for _ in range(R.randint(3, 9))]
    if R.random() < .5:
        kinds = ["find_line", "find_circle", "count_blob"] + kinds
    for n, ty in enumerate(kinds):
        tools.append(check(ty, n, tools))
    if R.random() < .4:                                       # a board's worth of parts, some taught
        same = {k: v for k, v in dict(check_seated=R.random() < .7, search_pad=R.choice([8, 15, 25]), max_shift=R.choice([2, 3, 6]),
                                      max_change=R.choice([4, 0, 12])).items() if R.random() < .8}
        for i, (x, y, w, h) in enumerate(PARTS):
            if R.random() < .85:
                p = dict(same, roi=[x - 4, y - 4, w + 8, h + 8])
                if R.random() < .15:
                    p["angle"] = R.choice([90, 7.5])
                tools.append({"id": "part%d" % i, "type": "presence", "params": p})
    spec = {"name": "job", "tools": tools}
    if R.random() < .3:
        spec["mm_per_px"] = .05
        if R.random() < .5:
            spec["scale"] = {"image_size": [R.choice([W, 1800]), H]}
    return spec


def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        v = v.item()
    return None if isinstance(v, float) and not math.isfinite(v) else v


for n in range(JOBS):
    folder = R.choices(FOLDERS, [6, 3, 1])[0]
    spec = job()
    pics = [R.choice([k for k in PICS if k not in ("blank", "small")]) for _ in range(2)] + ([R.choice(["blank", "small", "ref"])] if n % 6 == 0 else [])
    many = R.random() < .1
    keep = R.random() < .4
    construct_tools.reset_series()
    construct_tools._REF_POINTS.clear()      # kept by reference alone: another job's answer would come back
    p = Project.__new__(Project)
    p.folder, p.id, p.spec, p.reference, p.advanced = os.path.join(os.path.abspath(OUT), folder), folder, spec, PICS["ref"], None
    p.calibration = calibration.load(p.folder)
    if p.calibration is not None:
        p.reference = calibration.undistort(p.reference, p.calibration)
    p.tools = p.build_tools()
    for k in pics:
        frames = {"default": PICS[k], "second": PICS["dark"]} if many else PICS[k]
        # Fresh checks for each picture: with keep_images a check keeps the last
        # crop's turn, and one that reads another's blobs draws them through it.
        p.tools = p.build_tools()
        q = p.inspect(frames, keep_images=keep)
        images = {a: sig(b) for a, b in q["images"].items()}
        records = {a: {c: sig(d) for c, d in b.items()} for a, b in q["records"].items()}
        for u in ("id", "timestamp", "total_ms", "images", "records", "input_image"):
            q.pop(u)
        for t in q["tools"]:
            t.pop("ms")
        q = clean(q)
        o = dict(banner=R.random() < .7, title=R.choice(["", "Job A"]), labels=R.choice([True, True, "failed", False]),
                 only_failures=R.random() < .2, search=R.random() < .2)
        rows.append({"n": n, "folder": folder, "spec": spec, "picture": k, "many": many, "keep": keep, "out": q, "images": images,
                     "records": records, "draw": o, "drawn": sig(annotate.draw(PICS[k], q, **o))})

for k in range(40):
    a, b = (R.randint(0, W), R.randint(0, H)), (R.randint(0, W), R.randint(0, H))
    if k % 2:
        a, b = (112 + R.randint(-6, 6), 412), (426 + R.randint(-6, 6), 412 + R.randint(-3, 3))
    args = [a, b, k % 5 != 0, R.choice(["any", "dark_to_light", "light_to_dark"]), R.choice([4., 1., 20.])]
    rows.append({"scale": args, "out": clean(scale.measure_line(PICS["same"], *args)), "region": clean(scale.check_region(a, b))})

with open(os.path.join(OUT, "engine.jsonl"), "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print(len(rows), "answers,", sum(len(r["out"]["tools"]) for r in rows if "n" in r), "checks")
