"""Makes the jobs and pictures tools/speed_compare.py measures with.

    python tools/speed_jobs.py <Python app's folder> <out folder>

A generated board of 12 megapixels (the size of a line camera's picture).
    board     Align and 78 classic checks of 18 types
    text      Align and 30 text checks, read with the real networks in models/ocr
    networks  detector, classifier, anomaly map, trained surface (both ways), codes
              (networks of about the real size with random weights: the time is
              real, the answer means nothing)
    demo      the Python app's demo job"""
import json
import os
import shutil
import sys

REPO, OUT = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
sys.dont_write_bytecode = True
sys.argv = [sys.argv[0], REPO, os.path.join(OUT, "networks-made"), "1", "7"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import record_models as rm                       # its networks, print and codes
import cv2
import numpy as np
from onnx import TensorProto as T, helper as h, numpy_helper as nh
import onnx
from vision_station.core.engine import Context
from vision_station.tools import learned, make_tool

W, H, N = 4096, 3000, np.random.default_rng(12)
FONT = rm.FONTS[0]
WORDS = ["R15", "C01", "LOT24A7", "FIC12345678", "SN0042", "10UF", "IC7805", "AB12", "BATCH", "R85"]


# ---------------------------------------------------------------- networks
def net(path, layers, ends, size=("n", 3, "h", "w"), more=(), extra=None, out=None):
    """layers: (name, in, out, kernel, stride, from), plus ("add", a, b, name)."""
    nodes, w = [], dict(extra or {})
    for l in layers:
        if l[0] == "add":
            nodes += [h.make_node("Add", [l[1], l[2]], [l[3] + "s"]), h.make_node("Relu", [l[3] + "s"], [l[3]])]
            continue
        if l[0] == "pool":
            nodes.append(h.make_node("MaxPool", [l[1]], [l[2]], kernel_shape=[3, 3], strides=[2, 2], pads=[1] * 4))
            continue
        n, i, o, k, s, src = l
        w[n + "w"] = N.normal(0, (1.0 / (i * k * k)) ** .5, (o, i, k, k)).astype(np.float32)
        nodes += [h.make_node("Conv", [src, n + "w"], [n + "c"], kernel_shape=[k, k], strides=[s, s], pads=[k // 2] * 4),
                  h.make_node("Relu", [n + "c"], [n])]
    g = h.make_graph(nodes + list(more), "g", [h.make_tensor_value_info("x", T.FLOAT, size)],
                     [h.make_tensor_value_info(e, T.FLOAT, None) for e in ends], [nh.from_array(np.asarray(v), k) for k, v in w.items()])
    onnx.save(h.make_model(g, opset_imports=[h.make_opsetid("", 17)], ir_version=8), path)


def resnet18(path):
    """The surface check's backbone: ResNet-18 to its third stage."""
    l, src, c = [("s", 3, 64, 7, 2, "x"), ("pool", "s", "p")], "p", 64
    ends = []
    for stage, width in enumerate((64, 128, 256)):
        for b in range(2):
            s = 2 if stage and not b else 1
            n = "l%d%d" % (stage, b)
            l += [(n + "a", c, width, 3, s, src), (n + "b", width, width, 3, 1, n + "a")]
            skip = src
            if s == 2:
                l.append((n + "d", c, width, 1, 2, src))
                skip = n + "d"
            l.append(("add", n + "b", skip, n))
            src, c = n, width
        ends.append(src)
    net(path, l, ends[1:])


def detector(path, size=640, classes=3):
    """A one-stage detector the size of a small YOLO (about 9 billion steps)."""
    l, src, c = [], "x", 3
    for k, width in enumerate((16, 32, 64, 128, 256)):
        l.append(("d%d" % k, c, width, 3, 2, src))
        src, c = "d%d" % k, width
        for j in range(4):
            l.append(("e%d%d" % (k, j), c, c, 3, 1, src))
            src = "e%d%d" % (k, j)
        if k == 2:
            fine = src
    l += [("h0", 64, 64, 3, 1, fine), ("h1", 64, 64, 3, 1, "h0")]
    n = size // 8
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) * 8 + 4
    base = np.stack([xx.ravel(), yy.ravel(), np.full(n * n, 60, np.float32), np.full(n * n, 40, np.float32)])[None]
    # the deep end takes part through its mean, so that all of it is worked out
    more = [h.make_node("Conv", ["h1", "hw"], ["raw"], kernel_shape=[1, 1]), h.make_node("ReduceMean", [src], ["m"], keepdims=1, axes=[1, 2, 3]),
            h.make_node("Mul", ["m", "tiny"], ["mt"]), h.make_node("Add", ["raw", "mt"], ["raw2"]), h.make_node("Sigmoid", ["raw2"], ["sg"]),
            h.make_node("Reshape", ["sg", "to"], ["r"]), h.make_node("Slice", ["r", "b0", "b1", "ax"], ["bx"]), h.make_node("Slice", ["r", "b1", "b2", "ax"], ["sc"]),
            h.make_node("Mul", ["bx", "span"], ["bs"]), h.make_node("Add", ["bs", "base"], ["box"]), h.make_node("Concat", ["box", "sc"], ["y"], axis=1)]
    extra = {"hw": N.normal(0, .4, (4 + classes, 64, 1, 1)).astype(np.float32), "tiny": np.float32(1e-6), "to": np.int64([1, 4 + classes, n * n]),
             "b0": np.int64([0]), "b1": np.int64([4]), "b2": np.int64([4 + classes]), "ax": np.int64([1]), "span": np.float32([8, 8, 20, 20]).reshape(1, 4, 1), "base": base}
    net(path, l, ["y"], (1, 3, size, size), more, extra)
    m = onnx.load(path)
    h.set_model_props(m, {"names": "{0: 'a', 1: 'b', 2: 'c'}"})
    onnx.save(m, path)


# ---------------------------------------------------------------- the board
PART = [(300 + 290 * (i % 12), 420 + 210 * (i // 12), 150, 90) for i in range(48)]
TEXT = [(320 + 620 * (i % 6), 1400 + 130 * (i // 6), WORDS[i % 10]) for i in range(30)]
LED = [(500 + 150 * i, 2250) for i in range(8)]
HOLE = [(2100 + 260 * i, 2250, 70) for i in range(4)]
SCREW = [(150, 150), (W - 150, 150), (150, H - 150), (W - 150, H - 150)]
BAR = (400, 2500, 1200, 90)


def board(seed, turn=0.0, shift=(0, 0), wrong=()):
    img = np.full((H, W, 3), (58, 100, 44), np.uint8)
    q = np.random.default_rng(4)
    for _ in range(700):
        a = (int(q.integers(60, W - 60)), int(q.integers(60, H - 60)))
        d = int(q.integers(-300, 300))
        cv2.line(img, a, (a[0] + d, a[1]) if q.random() < .5 else (a[0], a[1] + d), (84, 146, 74), 5, cv2.LINE_AA)
    for x, y in SCREW:
        cv2.circle(img, (x, y), 60, (170, 175, 180), -1, cv2.LINE_AA)
        cv2.circle(img, (x, y), 60, (90, 90, 95), 5, cv2.LINE_AA)
        cv2.line(img, (x - 32, y - 18), (x + 32, y + 18), (60, 60, 60), 11, cv2.LINE_AA)
    for i, (x, y, w, hh) in enumerate(PART):
        if ("part", i) in wrong:
            continue
        cv2.rectangle(img, (x, y), (x + w, y + hh), (45, 45, 48), -1)
        for s in (0, w - 26):
            cv2.rectangle(img, (x + s, y), (x + s + 26, y + hh), (190, 198, 202), -1)
        for k in range(4):
            cv2.line(img, (x + 40 + 20 * k, y + 18), (x + 40 + 20 * k, y + 20 + (i * 7 + k * 13) % 50), (150, 150, 155), 5, cv2.LINE_AA)
    for i, (x, y, t) in enumerate(TEXT):
        cv2.rectangle(img, (x - 30, y - 24), (x + 500, y + 88), (38, 42, 40), -1)
        rm.print_on(img, "XX00" if ("text", i) in wrong else t, x, y, 58, 0, (228, 230, 232), FONT)
    for i, (x, y) in enumerate(LED):
        cv2.circle(img, (x, y), 44, [(40, 40, 230), (60, 220, 60), (230, 90, 40), (60, 220, 230)][i % 4], -1, cv2.LINE_AA)
    for x, y, r in HOLE:
        cv2.circle(img, (x, y), r, (205, 210, 212), -1, cv2.LINE_AA)
        cv2.circle(img, (x, y), r - 26, (25, 25, 25), -1, cv2.LINE_AA)
    x, y, w, hh = BAR
    cv2.rectangle(img, (x, y), (x + w, y + hh), (215, 218, 220), -1)
    pts = np.int32([[2100, 2520], [2500, 2580], [2900, 2510], [3100, 2600]])
    cv2.polylines(img, [pts], False, (30, 30, 32), 34, cv2.LINE_AA)
    code = cv2.QRCodeEncoder.create().encode("FIC12345678")
    code = cv2.resize(code, None, fx=9, fy=9, interpolation=cv2.INTER_NEAREST)
    img[2300:2300 + code.shape[0], 3400:3400 + code.shape[1]] = code[..., None]
    if turn or any(shift):
        M = cv2.getRotationMatrix2D((W / 2, H / 2), turn, 1)
        M[:, 2] += shift
        img = cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REPLICATE)
    noise = np.random.default_rng(seed).normal(0, 2.5, img.shape).astype(np.float32)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def job(name, tools, ref, pictures):
    d = os.path.join(OUT, name)
    os.makedirs(os.path.join(d, "models"), exist_ok=True)
    with open(os.path.join(d, "project.json"), "w") as f:
        json.dump({"name": name, "tools": tools}, f, indent=1)
    cv2.imwrite(os.path.join(d, "reference.png"), ref)
    for k, p in enumerate(pictures):
        cv2.imwrite(os.path.join(d, "picture%d.png" % k), p)


def main():
    ref = board(1)
    pics = [board(2, .25, (9, -6)), board(3, -.4, (-12, 8), {("part", 7), ("text", 4)}), board(4, .1, (3, 14))]
    t = lambda i, ty, roi, **p: {"id": i, "type": ty, "params": dict(p, roi=list(roi))}
    align = t("locate", "align", (90, 90, W - 180, H - 180), min_score=.4)
    grown = lambda b, m: (b[0] - m, b[1] - m, b[2] + 2 * m, b[3] + 2 * m)
    x, y, w, hh = BAR
    classic = [t("part%d" % i, "presence", grown(b, 10), check_seated=i % 2 == 0, search_pad=25) for i, b in enumerate(PART)]
    classic += [t("leds", "count_blob", (430, 2180, 1230, 140), threshold=200, min_area=500, expect_count=8),
                {"id": "colours", "type": "color_classify", "params": {"source": "leds", "expect": ["red", "green", "blue", "yellow"] * 2, "deltaE_max": 60}},
                {"id": "lit", "type": "led_glow", "params": {"source": "leds", "expect_state": [True] * 8}},
                t("screws", "count_template", (60, 60, W - 120, H - 120), template_roi=[85, 85, 130, 130], expect_count=4)]
    for i, (a, b, r) in enumerate(HOLE):
        box = (a - r - 30, b - r - 30, 2 * r + 60, 2 * r + 60)
        classic += [t("circle%d" % i, "find_circle", box), t("ellipse%d" % i, "find_ellipse", box)]
    classic += [t("top", "find_line", (x + 40, y - 40, w - 80, 80)), t("bottom", "find_line", (x + 40, y + hh - 40, w - 80, 80)),
                {"id": "gap", "type": "distance", "params": {"first": "top", "second": "bottom"}},
                t("width", "caliper", (x - 100, y + 20, w + 200, 50), pair_polarity="light"), t("length", "measure_length", (x - 100, y + 20, w + 200, 50)),
                t("bead", "bead", (2060, 2460, 1080, 180), shape="polygon", points=[[2100, 2520], [2500, 2580], [2900, 2510], [3100, 2600]], width=34, width_tolerance=8),
                t("grey", "histogram", (300, 400, 3400, 850)), t("sharp", "sharpness", (300, 400, 3400, 850)),
                t("green", "color_segment", (300, 400, 3400, 850)), t("same", "color_match", (300, 400, 3400, 850)),
                t("marks", "defect_diff", (300, 400, 3400, 850), max_defects=0), t("smooth", "image_process", (300, 2150, 3400, 600), kernel=9),
                t("ring", "polar_unwrap", (HOLE[0][0] - 100, HOLE[0][1] - 100, 200, 200)), t("code", "code_read", (3330, 2230, 420, 420), expect_regex="FIC.*")]
    job("board", [align] + classic, ref, pics)
    text = []
    for i, (a, b, s) in enumerate(TEXT):
        p = {"expect_text": s} if i % 2 else {"expect_contains": s}
        text.append(t("read%d" % i, "ocv" if i % 2 else "ocr", (a - 26, b - 20, 520, 104), **p))
    job("text", [align] + text, ref, pics)
    rm.networks()
    nets = [t("find", "yolo_detect", (300, 400, 3400, 1500), model="models/find.onnx", confidence=.75), t("kind", "classify", (300, 400, 160, 110), model="models/classes.onnx"),
            t("odd", "anomaly", (300, 2150, 1500, 500), model="models/heat.onnx", input_size=256),
            t("face", "trained_surface", (300, 2150, 1500, 500), method="statistical", model="models/face.npz"),
            t("deep", "trained_surface", (300, 2150, 1500, 500), method="deep", model="models/deep.npz")]
    job("networks", [align] + nets, ref, pics)
    to = os.path.join(OUT, "networks", "models")
    for f in ("classes", "heat"):
        shutil.copy(rm.at(f + ".onnx"), to)
    detector(os.path.join(to, "find.onnx"))
    resnet18(os.environ["VS_BACKBONE"])
    shutil.copy(os.environ["VS_BACKBONE"], os.path.join(OUT, "backbone.onnx"))
    good = [(board(20 + k), "ok") for k in range(4)]
    for tool in nets[3:]:
        tool = json.loads(json.dumps(tool))
        print(tool["id"], learned.train(make_tool(tool), good, lambda im: Context(reference=ref), os.path.join(OUT, "networks", tool["params"]["model"])))
    demo = os.path.join(REPO, "projects", "demo_led_panel")
    d = os.path.join(OUT, "demo")
    shutil.copytree(demo, d, dirs_exist_ok=True)
    for k, n in enumerate(("good", "bad", "good")):
        shutil.copy(os.path.join(demo, "images", n + ".png"), os.path.join(d, "picture%d.png" % k))


main()
