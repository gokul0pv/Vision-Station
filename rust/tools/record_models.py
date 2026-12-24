"""Records the checks that run a network, for crates/vs-engine/tests/models.rs.

    python tools/record_models.py <Python app's folder> <out folder> [jobs] [seed] [earlier]

Text is read with the networks in models/ of this folder. The detector, the
classifier, the anomaly map and the surface check's backbone are small networks
made here, whose answers depend on the picture. With "earlier" only text is recorded,
read by the two check types of earlier recipes. Jobs are inspected whole, as
the application does it; training is recorded with its report."""
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO, OUT = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
JOBS, SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 60, int(sys.argv[4]) if len(sys.argv) > 4 else 1222
EARLIER = "earlier" in sys.argv[5:]
os.environ["VS_OCR_MODELS"] = os.path.join(HERE, "models", "ocr")
os.environ["VS_BACKBONE"] = os.path.join(OUT, "job", "models", "backbone.onnx")
# One check at a time, as on a graphics card. On the processor Python reads text
# checks ahead together, and one that compares with the part's code can then run
# before the code is read, and compares with nothing.
os.environ["VS_CHECK_THREADS"] = "1"
sys.path.insert(0, REPO)
import cv2
import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh
from PIL import Image, ImageDraw, ImageFont
from vision_station import paths
paths.MODELS = os.path.join(HERE, "models")
from vision_station.core import calibration
from vision_station.core.engine import Context, Project
from vision_station.tools import learned, make_tool

R, N = random.Random(SEED), np.random.default_rng(SEED)
NETS = np.random.default_rng(77)                     # the same networks whatever the seed
os.makedirs(os.path.join(OUT, "job", "models"), exist_ok=True)
at = lambda *p: os.path.join(OUT, "job", "models", *p)
FONTS = [f for f in ("/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                     "/System/Library/Fonts/Supplemental/Courier New Bold.ttf") if os.path.exists(f)]


# ---------------------------------------------------------------- networks
def save(name, nodes, weights, out, shape=("n", 3, "h", "w"), meta=None):
    g = h.make_graph(nodes, "g", [h.make_tensor_value_info("x", T.FLOAT, shape)],
                     [h.make_tensor_value_info(o, T.FLOAT, None) for o in out],
                     [nh.from_array(np.asarray(v), k) for k, v in weights.items()])
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
    if meta:
        h.set_model_props(m, meta)
    onnx.save(m, at(name))


def conv(n, i, o, k, stride, src, dst, act="Relu"):
    w = {n + "w": NETS.normal(0, 1.0 / np.sqrt(i * k * k), (o, i, k, k)).astype(np.float32), n + "b": NETS.normal(0, .3, o).astype(np.float32)}
    p = (k - 1) // 2
    return [h.make_node("Conv", ["%s" % src, n + "w", n + "b"], [n + "c"], kernel_shape=[k, k], strides=[stride] * 2, pads=[p] * 4),
            h.make_node(act, [n + "c"], [dst])], w


def networks():
    a, w1 = conv("a", 3, 12, 5, 4, "x", "a")
    b, w2 = conv("b", 12, 16, 3, 2, "a", "b")
    c, w3 = conv("c", 16, 24, 3, 2, "b", "c")
    save("backbone.onnx", a + b + c, {**w1, **w2, **w3}, ["b", "c"])
    d, w4 = conv("d", 16, 1, 3, 1, "b", "map", "Sigmoid")
    save("heat.onnx", a + b + d, {**w1, **w2, **w4}, ["map"])
    f = [h.make_node("GlobalMaxPool", ["b"], ["p"]), h.make_node("Flatten", ["p"], ["q"]), h.make_node("Gemm", ["q", "gw", "gb"], ["y"])]
    wf = {"gw": NETS.normal(0, 1.6, (16, 3)).astype(np.float32), "gb": np.zeros(3, np.float32)}
    save("classes.onnx", a + b + f, {**w1, **w2, **wf}, ["y"], (1, 3, 64, 96), {"classes": json.dumps(["good", "scratch", "dent"])})
    save("plain.onnx", a + b + f, {**w1, **w2, **wf}, ["y"])
    # a detector: a grid of 16 x 16 places, its box round the place, scores from the picture
    size, nc = 128, 3
    yy, xx = np.mgrid[0:16, 0:16].astype(np.float32) * 8 + 4
    base = np.stack([xx.ravel(), yy.ravel(), np.full(256, 26, np.float32), np.full(256, 20, np.float32)])[None]
    e, w5 = conv("e", 16, 4 + nc, 3, 1, "b", "raw", "Sigmoid")
    mix = {"base": base, "span": np.float32([12, 12, 22, 18]).reshape(1, 4, 1), "to": np.int64([1, 4 + nc, 256]), "axis": np.int64([1]),
           "b0": np.int64([0]), "b1": np.int64([4]), "b2": np.int64([4 + nc]), "half": np.float32([.5])}
    n = [h.make_node("Reshape", ["raw", "to"], ["r"]), h.make_node("Slice", ["r", "b0", "b1", "axis"], ["bx"]),
         h.make_node("Slice", ["r", "b1", "b2", "axis"], ["sc"]), h.make_node("Sub", ["bx", "half"], ["b5"]),
         h.make_node("Mul", ["b5", "span"], ["bs"]), h.make_node("Add", ["bs", "base"], ["box"]), h.make_node("Concat", ["box", "sc"], ["y"], axis=1)]
    names = {"names": "{0: 'screw', 1: \"led's\", 2: 'label'}"}
    ws = {**w1, **w2, **w5, **mix}
    save("yolo.onnx", a + b + e + n, ws, ["y"], (1, 3, size, size), names)
    save("turned.onnx", a + b + e + n + [h.make_node("Transpose", ["y"], ["z"], perm=[0, 2, 1])], ws, ["z"], (1, 3, size, size))
    # one that ends in boxes: corners, score, class
    q = [h.make_node("Slice", ["box", "b0", "two", "axis"], ["ctr"]), h.make_node("Slice", ["box", "two", "b1", "axis"], ["wh"]),
         h.make_node("Mul", ["wh", "half"], ["hw"]), h.make_node("Sub", ["ctr", "hw"], ["p0"]), h.make_node("Add", ["ctr", "hw"], ["p1"]),
         h.make_node("ReduceMax", ["sc"], ["top"], axes=[1]), h.make_node("ArgMax", ["sc"], ["ci"], axis=1), h.make_node("Cast", ["ci"], ["cf"], to=T.FLOAT),
         h.make_node("Concat", ["p0", "p1", "top", "cf"], ["six"], axis=1), h.make_node("Transpose", ["six"], ["z"], perm=[0, 2, 1])]
    save("ends.onnx", a + b + e + n + q, {**ws, "two": np.int64([2])}, ["z"], (1, 3, size, size), names)


# ---------------------------------------------------------------- pictures
WORDS = ["R15", "C01", "LOT 24A7", "FIC12345678", "S/N 0042", "10uF", "IC-7805", "AB12", "2026-12", "BATCH", "x9Q", "R85", "MADE IN INDIA", "1.5K"]


def print_on(img, text, x, y, size, turn=0, ink=(230, 230, 230), font=None):
    f = ImageFont.truetype(font or R.choice(FONTS), size)
    l, t, r, b = f.getbbox(text)
    m = Image.new("L", (r - l + 8, b - t + 8), 0)
    ImageDraw.Draw(m).text((4 - l, 4 - t), text, 255, f)
    m = np.asarray(m.rotate(turn, expand=True, resample=Image.BICUBIC), np.float32) / 255
    hh, ww = m.shape
    x, y = min(x, img.shape[1] - ww), min(y, img.shape[0] - hh)
    if x < 0 or y < 0:
        return None
    p = img[y:y + hh, x:x + ww].astype(np.float32)
    img[y:y + hh, x:x + ww] = np.clip(p + (np.float32(ink) - p) * m[..., None], 0, 255).astype(np.uint8)
    return [x, y, ww, hh]


def noisy(img, s):
    return np.clip(img + N.normal(0, s, img.shape), 0, 255).astype(np.uint8)


def label(k):
    """A plate with print on it; where each word is."""
    w, hh = ((900, 640), (420, 300), (1500, 1100), (240, 90))[k % 4]
    dark = R.random() < .6
    img = np.full((hh, w, 3), (60, 90, 45) if dark else (215, 220, 222), np.uint8)
    ink = (225, 230, 232) if dark else (30, 30, 34)
    if R.random() < .15:
        ink = tuple(int(v) + (26 if dark else -26) for v in img[0, 0])       # faint
    words, tries = [], 0
    while len(words) < (1 if hh < 100 else R.randint(1, 7)) and tries < 30:
        tries += 1
        t, size = R.choice(WORDS), R.choice([14, 20, 28, 44, 70] if hh > 100 else [24, 34])
        x, y = R.randint(4, w - 30), R.randint(4, max(5, hh - 40))
        box = (x - 6, y - 6, x + size * len(t) * .8 + 12, y + size * 1.6 + 6)
        if any(box[0] < b[0] + b[2] and b[0] < box[2] and box[1] < b[1] + b[3] and b[1] < box[3] for _t, b in words):
            continue
        b = print_on(img, t, x, y, size, R.choice([0, 0, 0, 0, 90, 180, 270, 8, -15, 33]) if hh > 100 else 0, ink)
        if b:
            words.append((t, b))
    for _ in range(R.randint(0, 6)):
        cv2.circle(img, (R.randint(0, w), R.randint(0, hh)), R.randint(1, 3), ink, -1, cv2.LINE_AA)
    return noisy(img, R.choice([1, 3, 7, 14])), words


def codes(k):
    img = np.full((520, 760, 3), (R.randint(180, 235),) * 3, np.uint8)
    texts = []
    for i in range(R.choice([1, 1, 2])):
        t = R.choice(["FIC12345678", "https://example.com/p/%d" % R.randint(1, 9999), "LOT24A7-%03d" % R.randint(0, 999), "S/N 42"])
        q = cv2.QRCodeEncoder.create().encode(t)
        s = R.choice([2, 3, 5, 7])
        q = cv2.resize(q, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST)
        if q.shape[0] > 250:
            q = cv2.resize(q, (250, 250), interpolation=cv2.INTER_AREA)
        x, y = 40 + 370 * i, R.randint(30, 200)
        img[y:y + q.shape[0], x:x + q.shape[1]] = q[..., None] if q.ndim == 2 else q
        texts.append((t, [x, y, q.shape[1], q.shape[0]]))
    if k % 3 == 1:
        img = 255 - img
    if k % 4 == 3:
        img = cv2.GaussianBlur(img, (0, 0), R.choice([.8, 1.4, 2.0]))
    return noisy(img, R.choice([1, 4])), texts


def surface(k, bad=False):
    q = np.random.default_rng(5)
    img = np.full((360, 520, 3), (120, 125, 128), np.uint8)
    for _ in range(14):
        x, y = int(q.integers(20, 480)), int(q.integers(20, 330))
        cv2.rectangle(img, (x, y), (x + int(q.integers(8, 40)), y + int(q.integers(8, 30))), tuple(int(v) for v in q.integers(60, 200, 3)), -1)
    M = cv2.getRotationMatrix2D((260, 180), R.uniform(-.4, .4), 1)
    M[:, 2] += [R.uniform(-1, 1), R.uniform(-1, 1)]
    img = cv2.warpAffine(img, M, (520, 360), borderMode=cv2.BORDER_REPLICATE)
    if bad:
        for _ in range(R.randint(1, 3)):
            a = (R.randint(60, 420), R.randint(60, 280))
            cv2.line(img, a, (a[0] + R.randint(-60, 60), a[1] + R.randint(-50, 50)), R.choice([(235, 235, 235), (40, 40, 40)]), R.randint(2, 7), cv2.LINE_AA)
    return np.clip(noisy(img, 2) * R.uniform(.93, 1.07), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- jobs
rows, pics = [], {}


def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        v = v.item()
    return None if isinstance(v, float) and not np.isfinite(v) else v


def keep(name, img):
    if name not in pics:
        cv2.imwrite(os.path.join(OUT, name + ".png"), img)
        pics[name] = img
    return name


def inspect(kind, name, tools, barcode=None, rule=None, printed=()):
    p = Project.__new__(Project)
    p.folder, p.id, p.reference, p.advanced, p.calibration = os.path.join(OUT, "job"), "job", None, None, None
    p.spec = {"name": "job", "tools": tools}
    p.tools = p.build_tools()
    q = p.inspect(pics[name], barcode=barcode, code_rule=rule)
    for u in ("id", "timestamp", "total_ms", "images", "records", "input_image"):
        q.pop(u, None)
    for t in q["tools"]:
        t.pop("ms")
    q = json.loads(json.dumps(clean(q)).replace(OUT.replace("\\", "/"), "<OUT>"))
    rows.append({"kind": kind, "picture": name, "tools": tools, "barcode": barcode, "rule": rule, "printed": list(printed), "out": q})


def region(img, b=None, pad=12):
    hh, w = img.shape[:2]
    if b is None:
        return [0, 0, w, hh]
    x, y = max(0, b[0] - pad), max(0, b[1] - pad)
    return [x, y, min(w - x, b[2] + 2 * pad), min(hh - y, b[3] + 2 * pad)]


def maybe(p, chance=.3, **kw):
    for k, v in kw.items():
        if R.random() < chance:
            p[k] = R.choice(v)


def write(rows):
    with open(os.path.join(OUT, "models.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(len(rows), "answers,", sum(len(r["out"]["tools"]) for r in rows if "out" in r), "checks")


def main():
    networks()
    for k in range(JOBS):                                              # print
        img, words = label(k)
        name = keep("text%d" % k, img)
        tools = []
        for i in range(R.randint(1, 4)):
            t, b = R.choice(words) if words else ("R15", None)
            p = {"roi": region(img, b if R.random() < .75 else None, R.choice([2, 8, 16, 30]))}
            maybe(p, .15, angle=[5, 90, -12], shape=["ellipse"], detail=["fine", "fast"], ai_upscale=[True], script=["any"], min_chars=[2, 3])
            maybe(p, .2, min_confidence=[.3, .9, .99], ignore_stray_marks=[False], charset=["ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", "0123456789", "RC015"])
            if EARLIER:
                p.update({k: v for k, v in [("min_chars", R.choice([0, 1, 2, 3, 7, "2", None])), ("min_confidence", R.choice([0, .3, .5, .72, .9, .99, "0.8", None]))] if R.random() < .7})
            if EARLIER or R.random() < .5:
                maybe(p, .5, expect_contains=[t, t[:3], "ZZZ"], join=["|"], look_alike=[False], compare_barcode=[True])
                if R.random() < .12:
                    p["code_from_text"] = True
                tools.append({"id": "read%d" % i, "type": R.choice(["ocr_auto", "text_detect"]) if EARLIER else "ocr", "params": p})
            else:
                p["expect_text"] = R.choice([t, t, t, t.replace("1", "I"), "R51", t + "X", ""])
                if R.random() < .25:
                    p["expect_regex"], p["expect_text"] = R.choice([r"[A-Z]+\d+", r"R\d\d", r"(?=.*\d).{3,}", r"\w+", "[", r"[A-Z0-9/.\-]+"]), ""
                maybe(p, .2, strip_spaces=[False], look_alike=[False])
                tools.append({"id": "verify%d" % i, "type": "ocv", "params": p})
        code = R.choice([None, None, "FIC12345678", words[0][0] if words else "X"])
        inspect("text", name, tools, code, R.choice([None, {"prefix": "FIC", "length": 11}, {"length": 3}]))
    if EARLIER:
        return write(rows)
    for k in range(max(6, JOBS // 4)):                                 # codes
        img, texts = codes(k)
        name = keep("code%d" % k, img)
        tools = []
        for i, (t, b) in enumerate(texts + [("", None)]):
            p = {"roi": region(img, b, 25)}
            maybe(p, .3, expect_regex=[r"FIC\d+", ".+", "["], compare_barcode=[True], datamatrix=[False], ai_qr=[False])
            tools.append({"id": "code%d" % i, "type": "code_read", "params": p})
        inspect("code", name, tools, R.choice([None, texts[0][0]]), printed=[t for t, _b in texts])
    for k in range(max(8, JOBS // 2)):                                 # networks
        img = surface(k, k % 2 == 1)
        name = keep("net%d" % k, img)
        tools = []
        for i in range(4):
            ty = ("yolo_detect", "yolo_defect", "anomaly", "classify")[i]
            p = {"roi": [R.randint(0, 80), R.randint(0, 60), R.randint(90, 420), R.randint(80, 290)]}
            maybe(p, .15, angle=[4, 90], shape=["ellipse"])
            if i < 2:
                p.update(model="models/" + R.choice(["yolo", "turned", "ends", "yolo", "gone"]) + ".onnx", confidence=R.choice([.35, .5, .6, .66]))
                maybe(p, .3, iou=[.2, .7], only_classes=[["screw"], ["label", "led's"]], min_area=[200, 900], max_defects=[2, 40],
                      expect_total=[3, 10], expect_counts=[{"screw": 2}, {"label": 5, "led's": 0}], reject_when_found=[True])
            elif i == 2:
                p.update(model="models/heat.onnx", threshold=R.choice([.5, .8, .95]), input_size=R.choice([64, 128, 256]))
                maybe(p, .3, min_area=[0, 200])
            else:
                p.update(model="models/" + R.choice(["classes", "plain"]) + ".onnx")
                maybe(p, .3, classes=["a, b", ["x", "y", "z"]], accept=["scratch, dent", "good", ["x", "class_2"]], normalize=["0..1"], min_confidence=[.3, .9])
            tools.append({"id": ty, "type": ty, "params": p})
        inspect("network", name, tools)
    good = [surface(k) for k in range(12)]
    bad = [surface(k, True) for k in range(5)]
    for k, img in enumerate(good + bad):
        keep("face%d" % k, img)
    faces = ["face%d" % k for k in range(17)]
    for k, (method, n_ok, n_ng) in enumerate([("statistical", 1, 0), ("statistical", 3, 2), ("statistical", 9, 5), ("deep", 1, 0), ("deep", 5, 3),
                                             ("deep", 9, 4), ("auto", 2, 1), ("auto", 6, 2)]):
        p = {"roi": [R.randint(20, 60), R.randint(20, 40), R.choice([400, 300]), R.choice([280, 200])], "method": method,
             "model": "models/face%d.npz" % k}
        maybe(p, .5, flatten_lighting=[True], resolution=[320, 480])
        if k % 3 == 2:
            p["angle"] = 3.5
        tool = {"id": "face%d" % k, "type": "trained_surface", "params": p}
        use = [("face%d" % i, "ok") for i in range(n_ok)] + [("face%d" % (12 + i), "ng") for i in range(n_ng)]
        R.shuffle(use)
        rep = learned.train(make_tool(tool), [(pics[a], b) for a, b in use], lambda im: Context(), at("face%d.npz" % k))
        rows.append({"kind": "train", "tool": tool, "samples": use, "report": clean(rep)})
        for name in R.sample(faces, 6):
            t = json.loads(json.dumps(tool))
            maybe(t["params"], .2, max_defect_area=[5, 400], sensitivity_sigma=[2.5, 6], deep_sensitivity=[.7, 1.3], max_clipped=[0.0001])
            inspect("surface", name, [t])
    write(rows)


if __name__ == "__main__":
    main()
