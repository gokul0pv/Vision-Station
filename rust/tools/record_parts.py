"""Records Find parts and the parts library, for crates/vs-engine/tests/parts.rs.

    python tools/record_parts.py <Python app's folder> <out folder> looks|colours|turned|trained|pieces

The boards are drawn here, and so is the network: it scores how much a box
stands out from what is round it. The sets are made side by side:
  looks    types by their look (a small backbone)
  colours  no backbone: types by their mean colour
  turned   a network that gives each part its own angle
  trained  a board's own model, which searches the whole picture
  pieces   the parts of it alone: clean-up, edges, looks, the library, print, checks"""
import json
import os
import random
import shutil
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO, SET = os.path.abspath(sys.argv[1]), sys.argv[3]
OUT = os.path.join(os.path.abspath(sys.argv[2]), SET)
HOME = os.path.join(OUT, "home")          # stands for the program's folder
shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(os.path.join(HOME, "models", "parts"))
os.symlink(os.path.join(HERE, "runtime"), os.path.join(HOME, "runtime"))
os.symlink(os.path.join(HERE, "models", "ocr"), os.path.join(HOME, "models", "ocr"))
MODEL = os.path.join(HOME, "models", "parts", "parts_trained.onnx" if SET == "trained" else "parts_general.onnx")
BACKBONE = os.path.join(HOME, "backbone.onnx")
os.environ.update(VS_PART_MODEL=MODEL, VS_BACKBONE=BACKBONE, VS_OCR_MODELS=os.path.join(HERE, "models", "ocr"), VS_CHECK_THREADS="1", VS_DEVICE="CPU")
sys.path.insert(0, REPO)
import cv2
import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh
from vision_station import paths
paths.MODELS = os.path.join(HOME, "models")
paths.APP_DIR = HOME                       # the library of the real program is never touched
from vision_station.core import part_finder as F, part_library as L
assert L.FOLDER.startswith(HOME) and F.MODEL == MODEL and F._is_trained() == (SET == "trained")

R = random.Random(12)
rows = []


def put(kind, **k):
    rows.append(dict(kind=kind, **k))


# ---------------------------------------------------------------- networks
def save(path, nodes, weights, out, shape, meta=None):
    used = {i for n in nodes for i in n.input}
    g = h.make_graph(nodes, "g", [h.make_tensor_value_info("x", T.FLOAT, shape)], [h.make_tensor_value_info(o, T.FLOAT, None) for o in out],
                     [nh.from_array(np.asarray(v), k) for k, v in weights.items() if k in used])
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
    if meta:
        h.set_model_props(m, meta)
    onnx.save(m, path)


SIDE = 320
SHAPES = [(16, 16), (24, 16), (16, 24), (32, 16), (16, 32), (32, 24), (24, 32), (48, 32), (32, 48), (64, 40), (40, 64), (96, 64), (64, 96), (120, 120), (160, 40)]


def finder(turned):
    g, n = np.random.default_rng(4), SIDE // 8
    eye = np.eye(3, dtype=np.float32).reshape(3, 3, 1, 1)
    board = np.float32([52, 112, 58]) / 255                       # red, green, blue
    w = {"cw": np.concatenate([eye, -eye]), "cb": np.concatenate([-board, board]), "gain": np.float32(1.1), "zero": np.float32(0), "one": np.float32(1),
         "top": np.float32(.96), "flat": np.int64([1, 1, -1]), "jw": g.normal(0, .5, (3, 3, 9, 9)).astype(np.float32), "jb": g.normal(0, .2, 3).astype(np.float32)}
    N = [h.make_node("Conv", ["x", "cw", "cb"], ["c"]), h.make_node("Relu", ["c"], ["r"]), h.make_node("ReduceSum", ["r", "axes"], ["d0"], keepdims=1),
         h.make_node("Mul", ["d0", "gain"], ["d1"]), h.make_node("Clip", ["d1", "zero", "one"], ["d"]),
         h.make_node("Conv", ["x", "jw", "jb"], ["j0"], strides=[8, 8], pads=[1, 1, 0, 0], kernel_shape=[9, 9]), h.make_node("Tanh", ["j0"], ["j1"])]
    w["axes"], w["to"] = np.int64([1]), np.int64([1, 3, n * n])
    N.append(h.make_node("Reshape", ["j1", "to"], ["j"]))
    base, scores, moves = [], [], []
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) * 8 + 4
    N.append(h.make_node("AveragePool", ["d"], ["cells"], kernel_shape=[8, 8], strides=[8, 8]))
    w["least"] = np.float32(-.3)
    for k, (bw, bh) in enumerate(SHAPES):
        def pool(ww, hh, o):               # an even number of cells: its middle is between two
            l, t = (ww // 8 - 1) // 2, (hh // 8 - 1) // 2
            return h.make_node("AveragePool", ["cells"], [o], kernel_shape=[hh // 8, ww // 8], count_include_pad=1, pads=[t, l, hh // 8 - 1 - t, ww // 8 - 1 - l])
        a, b = bw * bh, (bw + 16) * (bh + 16)
        # inside less what is round it: i - 1.1 (b o - a i) / (b - a)
        w["p%d" % k], w["q%d" % k] = np.float32(1.25 * (1 + 1.1 * a / (b - a))), np.float32(-1.25 * 1.1 * b / (b - a))
        N += [pool(bw, bh, "i%d" % k), pool(bw + 16, bh + 16, "o%d" % k), h.make_node("Mul", ["i%d" % k, "p%d" % k], ["u%d" % k]),
              h.make_node("Mul", ["o%d" % k, "q%d" % k], ["v%d" % k]), h.make_node("Sum", ["u%d" % k, "v%d" % k, "least"], ["w%d" % k]),
              h.make_node("Reshape", ["w%d" % k, "flat"], ["f%d" % k])]
        scores.append("f%d" % k)
        moves.append("j")
        base.append(np.stack([xx.ravel() + 4 * (bw % 16 == 0), yy.ravel() + 4 * (bh % 16 == 0), np.full(n * n, bw), np.full(n * n, bh)]).astype(np.float32))
    w["base"] = np.concatenate(base, 1)[None]
    N += [h.make_node("Concat", scores, ["all"], axis=2), h.make_node("Clip", ["all", "zero", "top"], ["s"]), h.make_node("Concat", moves, ["jj"], axis=2)]
    w.update(b0=np.int64([0]), b1=np.int64([1]), b2=np.int64([2]), b3=np.int64([3]), three=np.float32(3), six=np.float32(5), half=np.float32(.9), quarter=np.float32(.6))
    N += [h.make_node("Slice", ["jj", "b0", "b1", "axes"], ["j_a"]), h.make_node("Slice", ["jj", "b1", "b2", "axes"], ["j_b"]), h.make_node("Slice", ["jj", "b2", "b3", "axes"], ["j_c"]),
          h.make_node("Mul", ["j_a", "three"], ["mx"]), h.make_node("Mul", ["j_b", "three"], ["my"]), h.make_node("Mul", ["j_c", "six"], ["mw"]),
          h.make_node("Concat", ["mx", "my", "mw", "mx"], ["mm"], axis=1), h.make_node("Add", ["base", "mm"], ["box"])]
    if turned:
        N += [h.make_node("Mul", ["s", "half"], ["less"]), h.make_node("Mul", ["j_c", "quarter"], ["turn"]), h.make_node("Concat", ["box", "less", "s", "turn"], ["y"], axis=1)]
    else:
        N.append(h.make_node("Concat", ["box", "s"], ["y"], axis=1))
    save(MODEL, N, w, ["y"], (1, 3, SIDE, SIDE), {"task": "obb", "names": "{0: 'part', 1: 'chip'}"} if turned else None)


def backbone():
    g = np.random.default_rng(77)

    def conv(n, i, o, k, stride, src, dst):
        w = {n + "w": g.normal(0, 1 / np.sqrt(i * k * k), (o, i, k, k)).astype(np.float32), n + "b": g.normal(0, .3, o).astype(np.float32)}
        return [h.make_node("Conv", [src, n + "w", n + "b"], [n + "c"], kernel_shape=[k, k], strides=[stride] * 2, pads=[(k - 1) // 2] * 4), h.make_node("Relu", [n + "c"], [dst])], w
    a, w1 = conv("a", 3, 12, 5, 4, "x", "a")
    b, w2 = conv("b", 12, 48, 3, 2, "a", "b")
    c, w3 = conv("c", 48, 64, 3, 2, "b", "c")
    save(BACKBONE, a + b + c, {**w1, **w2, **w3}, ["b", "c"], ("n", 3, "h", "w"))


# ---------------------------------------------------------------- boards
def part(img, kind, x, y, g):
    f = cv2.FONT_HERSHEY_SIMPLEX
    if kind == 0:                          # an inductor with its value
        cv2.rectangle(img, (x, y), (x + 58, y + 46), (46, 44, 42), -1)
        cv2.rectangle(img, (x + 3, y + 3), (x + 55, y + 43), (62, 60, 58), 2)
        cv2.putText(img, "R15", (x + 8, y + 31), f, .72, (205, 208, 206), 2, cv2.LINE_AA)
        return 58, 46
    if kind == 1:                          # a small capacitor: ends and body
        cv2.rectangle(img, (x, y), (x + 30, y + 17), (150, 178, 204), -1)
        cv2.rectangle(img, (x, y), (x + 6, y + 17), (212, 214, 216), -1)
        cv2.rectangle(img, (x + 24, y), (x + 30, y + 17), (212, 214, 216), -1)
        return 30, 17
    if kind == 2:                          # a chip with legs
        for k in range(8):
            cv2.rectangle(img, (x + 6 + 11 * k, y), (x + 10 + 11 * k, y + 74), (190, 192, 194), -1)
        cv2.rectangle(img, (x, y + 8), (x + 94, y + 66), (30, 30, 32), -1)
        cv2.putText(img, "TX%02d" % g.integers(10, 99), (x + 10, y + 44), f, .8, (190, 190, 190), 2, cv2.LINE_AA)
        return 94, 74
    if kind == 3:                          # a round capacitor
        cv2.circle(img, (x + 20, y + 20), 20, (170, 172, 176), -1, cv2.LINE_AA)
        cv2.ellipse(img, (x + 20, y + 20), (20, 20), 0, 200, 300, (40, 36, 34), -1, cv2.LINE_AA)
        return 40, 40
    cv2.rectangle(img, (x, y), (x + 26, y + 52), (222, 226, 230), -1)      # a white connector
    for k in range(4):
        cv2.circle(img, (x + 13, y + 8 + 12 * k), 3, (60, 90, 120), -1, cv2.LINE_AA)
    return 26, 52


def board(n, w=640, hh=480, turn=0.0, quarter=True):
    """Rows of parts on a green board in a black tray, and where they are."""
    g = np.random.default_rng(1000 + n)
    img = np.full((hh, w, 3), (58, 112, 52), np.float32)
    img += np.linspace(-9, 9, w)[None, :, None] * [.6, 1, .6]
    img = img.astype(np.uint8)
    at, y = [], 36
    while y < hh - 110:
        kind, x, tall = int(g.integers(0, 5)), int(g.integers(28, 60)), 0
        while x < w - 130:
            if g.random() < .85:
                pw, ph = part(img, kind, x, y + int(g.integers(-2, 3)), g)
                at.append([x, y, pw, ph])
                tall = max(tall, ph)
            else:                          # empty pads, or the board's own print
                pw = 40
                cv2.rectangle(img, (x, y), (x + 9, y + 12), (120, 170, 190), -1)
                cv2.putText(img, "C%d" % g.integers(1, 99), (x + 12, y + 14), cv2.FONT_HERSHEY_PLAIN, .8, (220, 225, 220), 1, cv2.LINE_AA)
            x += pw + int(g.integers(14, 40))
            if g.random() < .2:
                kind = int(g.integers(0, 5))
        y += max(tall, 20) + int(g.integers(16, 34))
    cv2.rectangle(img, (0, 0), (w - 1, hh - 1), (24, 24, 26), 26)
    if turn:
        m = cv2.getRotationMatrix2D((w / 2, hh / 2), -turn, 1)
        img = cv2.warpAffine(img, m, (w, hh), borderMode=cv2.BORDER_CONSTANT, borderValue=(24, 24, 26))
    img = np.clip(img + g.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    name = "b%d_%d_%d" % (n, w, turn)
    cv2.imwrite(os.path.join(OUT, name + ".png"), img)
    return name, img, at


# ---------------------------------------------------------------- answers
def plain(p):
    q = {"box": [int(v) for v in p["box"]], "score": p["score"], "type": p.get("type"), "angle": float(p.get("angle", 0.0) or 0.0)}
    for k in ("text", "how", "kind", "name"):
        if k in p:
            q[k] = p[k]
    if p.get("text_lines"):
        q["text_lines"] = [plain(l) for l in p["text_lines"]]
    return q


def answer(r):
    return {"parts": [plain(p) for p in r["parts"]], "types": r["types"], "names": {str(k): v for k, v in (r.get("names") or {}).items()}, "extra": r.get("extra", 0)}


def search(pic, area, angle, any_angle, library, steps):
    name, img = pic
    raw, out = None, []
    for s in steps:
        told = []
        r = F.find_parts_turned(img, area, angle, s, any_angle, progress=lambda i, n: told.append([i, n]), raw=raw, extra=library)
        raw = r["candidates"]
        out.append(dict(answer(r), told=[len(told), told[-1] if told else None], known=F.extras_known(raw, r["parts"])))
    put("search", picture=name, area=area, angle=angle, any=any_angle, library=library, steps=steps, out=out)
    return r["parts"]


finder(SET == "turned")
if SET != "colours":
    backbone()
B = [board(n)[:2] for n in range(4)] + [board(4, 900, 640)[:2]]
AT = {n: board(n)[2] for n in range(4)}
T = [board(5, turn=20)[:2], board(6, turn=-33)[:2], board(7, turn=45)[:2], board(8, turn=6)[:2]]
grey = ("grey", cv2.cvtColor(B[0][1], cv2.COLOR_BGR2GRAY))
cv2.imwrite(os.path.join(OUT, "grey.png"), grey[1])
LEVELS = [[0.5, 1.0, 0.0], [0.5], [0.8, 0.2, 0.8], [0.0, 0.5], [1.7], [-1.0]]
AREAS = [None, [60, 60, 400, 260], [30.4, 200.5, 580.5, 90.5], [-40, -30, 300, 300], [500, 380, 400, 400], [220, 120, 60, 60], [700, 700, 50, 50], [10, 10, 0, 40]]

# the library: three kinds kept from other boards
_n, img, at = board(20)
kept = [{"box": b, "score": .9 - .01 * i, "type": i} for i, b in enumerate(at[::max(1, len(at) // 5)][:5])]
assert L.learn(img, kept, {0: "inductor", 1: " cap "}) >= 2
shutil.copytree(L.FOLDER, os.path.join(OUT, "library"))

if SET != "pieces":
    for k, a in enumerate(AREAS):
        for pic in (B[k % 4], B[(k + 1) % 4]):
            search(pic, a, 0.0, False, False, LEVELS[k % len(LEVELS)])
    search(B[4], None, 0.0, False, False, [0.5, 0.9])
    search(B[4], [300, 200, 420, 300], 0.0, False, True, [0.5, 0.9, 0.5])
    if SET != "turned":                    # there the app itself fails on a grey picture
        search(grey, [60, 60, 400, 260], 0.0, False, True, [0.5, 1.0])
    search(B[0], None, 0.0, False, True, [0.5, 1.0])
    search(B[1], [40, 40, 500, 300], 0.0, False, True, [0.5, 0.2, 0.5])
    for k, (pic, angle) in enumerate([(T[0], 20), (T[0], 18.5), (T[1], -33), (T[2], 45), (T[3], 6), (B[2], 20), (T[1], 57), (T[0], 200), (T[0], 0.0), (B[3], 360), (B[3], 90), (T[3], 2)]):
        area = [[140, 120, 360, 240], [200, 150, 200, 160], None][k % 3]
        search(pic, area, angle, False, k % 4 == 0, LEVELS[k % 3])
    search(T[0], [180, 140, 260, 200], 0.0, True, False, [0.5, 1.0])
    search(T[1], None, 0.0, True, False, [0.7])
    search(T[2], [180, 140, 180, 140], 10.0, True, True, [0.6])
    search(B[2], [100, 100, 300, 200], 0.0, True, False, [0.5])

if SET in ("looks", "colours"):
    for i in range(24):
        name, img = R.choice(B[:4] + T)
        H, W = img.shape[:2]
        n = R.choice([1, 3, 7, 8, 12, 25])
        near = [b for b in AT.get(int(name[1]), []) if name.endswith("_0")]
        boxes = []
        for _ in range(n):
            if near and R.random() < .7:
                x, y, w, hh = R.choice(near)
                boxes.append([x + R.uniform(-3, 3), y + R.uniform(-3, 3), x + w + R.uniform(-3, 3), y + hh + R.uniform(-3, 3)])
            else:
                x, y = R.uniform(0, W - 10), R.uniform(0, H - 10)
                boxes.append([x, y, min(W, x + R.uniform(3, 200)), min(H, y + R.uniform(3, 160))])
        b = np.float32(boxes)
        colour, lab = F.board_colour(img, b)
        put("board", picture=name, boxes=b.tolist(), part=[F.foreground_share(lab, x, colour) for x in b], board=[F.board_around(lab, x, colour, delta=40.0) for x in b],
            types=F.group_types(img, b).tolist())

if SET == "pieces":
    # which boxes stay: nested, side by side, twins
    g = np.random.default_rng(9)
    for i in range(300):
        def some(n):
            c, s = g.uniform(0, 300, (n, 2)), np.exp(g.uniform(1.5, 5, (n, 2)))
            b = np.concatenate([c, c + s], 1)
            for k in range(1, n):
                if g.random() < .6:            # inside an earlier one, or its twin
                    x1, y1, x2, y2 = b[g.integers(0, k)]
                    f = g.uniform(0, 1, 4) * (.12 if g.random() < .5 else .6)
                    b[k] = [x1 + f[0] * (x2 - x1), y1 + f[1] * (y2 - y1), x2 - f[2] * (x2 - x1) * .6, y2 - f[3] * (y2 - y1) * .6]
            return b.astype(np.float32), np.round(g.uniform(.05, .95, n), int(g.integers(1, 4))).astype(np.float32)
        b, s = some(int(g.integers(0, 30)))
        o, os_ = some(int(g.integers(0, 60))) if g.random() < .7 else (np.zeros((0, 4), np.float32), np.zeros(0, np.float32))
        put("keep", boxes=b.tolist(), scores=s.tolist(), others=o.tolist(), other_scores=os_.tolist(), out=F.drop_groups_and_duplicates(b, s, o, os_).tolist())
    put("names", out=[F.type_name(k) for k in range(800)])
    # the angle of a picture's edges
    for i in range(80):
        name, img = R.choice(B + T + [grey])
        x, y, w, hh = R.randint(30, 500), R.randint(30, 380), R.choice([3, 5, 24, 60, 110]), R.choice([4, 6, 20, 60, 90])
        put("edge", picture=name, box=[x, y, w, hh], out=list(F.edge_angle(img[y:y + hh, x:x + w])))
    # a look searched for
    for i in range(26):
        k = i % 4
        name, img = [B[k], T[k]][i % 2 if i > 8 else 0]
        other = R.randrange(4)
        x, y, w, hh = R.choice(AT[other])
        x, y = x + R.randint(-2, 2), y + R.randint(-2, 2)
        area, turn = R.choice([None, [60, 60, 400, 300], [-20, 90.5, 300, 200]]), R.choice([0, 0, 20, -33])
        angles = R.choice([L.NEAR, L.NEAR, [0, 90, 180, 270], list(range(0, 360, 3))])
        least, most = R.choice([.7, .85, .6]), R.choice([500, 500, 3])
        tpl = B[other][1][y:y + hh, x:x + w]
        got = F.find_similar(img, None, area, least, area_angle=turn, template=tpl, angles=angles, max_found=most)
        put("similar", picture=name, look=[B[other][0], x, y, w, hh], area=area, angle=turn, angles=[int(a) for a in angles], least=least, most=most, out=[plain(dict(p, type=None)) for p in got])
    # kinds kept, one lot after another
    for i in range(8):
        shutil.rmtree(L.FOLDER, ignore_errors=True)
        L._CACHE.update(mtime=None, entries=[], pics={})
        steps = []
        for s in range(3):
            k = R.randrange(4)
            some = [{"box": [b[0] + R.randint(-1, 1), b[1], b[2], b[3]], "score": round(R.random(), 3), "type": R.randrange(4), "angle": R.choice([0, 0, 0, 12.5])} for b in R.sample(AT[k], min(5, len(AT[k])))]
            some += [{"box": [40, 40, 9, 60], "score": .99, "type": 7}, {"box": [2, 2, 20, 20], "score": .99, "type": 8}, {"box": [60, 60, 60, 60], "score": 1.0, "type": 9, "text": "R15"}]
            names = {t: R.choice(["", "cap", " coil ", "ic"]) for t in range(4) if R.random() < .8}
            n = L.learn(B[k][1], some, names)
            es = L.entries()
            pics = []
            for j, e in enumerate(es):
                f = "kept_%d_%d_%d.png" % (i, s, j)
                shutil.copy(os.path.join(L.FOLDER, e["file"]), os.path.join(OUT, f))
                pics.append(f)
            steps.append({"picture": B[k][0], "parts": [plain(p) for p in some], "names": {str(a): b for a, b in names.items()}, "added": n,
                          "entries": [{q: e[q] for q in ("name", "w", "h")} for e in es], "pictures": pics})
        gone = R.randrange(len(es))
        L.forget(es[gone]["id"])
        put("learn", steps=steps, gone=gone, left=[{q: e[q] for q in ("name", "w", "h")} for e in L.entries()])
    # print, and the checks made of it all
    for k, (pic, angle) in enumerate([(B[0], 0), (B[1], 0), (B[2], 0), (B[3], 0), (T[0], 20), (T[3], 6)]):
        name, img = pic
        area = [None, [40.5, 50, 420, 300], [600, 440, 90, 90]][k % 3]
        lines = F.find_text(img, area)["parts"]
        parts = F.find_parts_turned(img, None if not angle else [120, 100, 400, 280], angle, .5, extra=False)["parts"]
        read = F.read_part_text(img, parts)
        whole = F.attach_text([dict(p) for p in parts], lines + read)
        boxes = [[p["box"], p.get("angle", 0.0) or 0.0] for p in (read + lines)[:5]] + [[[5, 5, 30, 20], 0.0], [[-90, -90, 20, 20], 0.0]]
        put("print", picture=name, area=area, lines=[plain(p) for p in lines], parts=[plain(p) for p in parts], read=[plain(p) for p in read],
            attached=[plain(p) for p in whole], boxes=boxes, said=[list(F.read_box(img, b, angle=a)) for b, a in boxes])
        H, W = img.shape[:2]
        for j in range(3):
            names = {t: R.choice(["", "inductor", " c 0402 ", "ic/7", "Größe", "  "]) for t in range(6) if R.random() < .7}
            used = R.choice([[], ["inductor_01", "inductor_03", "part_a_01", "part_a_damage_02"]])
            size, least = R.choice([None, (W, H)]), {t: R.choice([.5, .71234, .9]) for t in range(4) if R.random() < .4}
            seated, sure, good = R.random() < .5, R.choice([.5, .8, .95]), j == 0
            new = F.inspect_tools(whole, names, used, size, least, seated, sure, img if good else None)
            items = [{"box": p["box"], "text": p["text"], "angle": p.get("angle", 0.0), "name": R.choice(["", "lot no", "sn"])} for p in read + lines]
            kind, low = R.choice(["ocv", "ocr"]), R.choice([None, .61234])
            put("checks", picture=name, parts=[plain(p) for p in whole], names={str(a): b for a, b in names.items()}, used=used, size=size, least={str(a): b for a, b in least.items()},
                seated=seated, sure=sure, good=good, out=new, items=items, kind_=kind, low=low, text=F.text_tools(items, kind, used, size, min_confidence=low))

    # copies of kinds seen once or twice in rows of ten: how many are let in
    row = np.full((330, 900, 3), (58, 112, 52), np.uint8)
    for k in range(10):
        for y, kind in ((30, 0), (120, 3), (210, 2 if k < 8 else 1)):
            part(row, kind, 20 + (104 if kind == 2 else 84) * k, y, np.random.default_rng(3))
    row = np.clip(row + np.random.default_rng(2).normal(0, 2, row.shape), 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(OUT, "row.png"), row)
    one = lambda x, y, w, hh, t, sc=.9: {"box": [x, y, w, hh], "score": sc, "type": t}
    for some in ([one(20, 30, 58, 46, 0)], [one(20, 30, 58, 46, 0), one(104, 30, 58, 46, 0, .8)], [one(20, 120, 40, 40, 1), one(20, 210, 94, 74, 0)],
                 [one(104, 30, 58, 46, 0), one(188, 30, 58, 46, 0), one(272, 30, 58, 46, 0)], [one(20, 125, 39, 30, 0)]):
        for area in (None, [0, 0, 500, 330]):
            for library in (False, True):
                L.FOLDER = os.path.join(OUT, "library")
                got = L.extras(row, some, area, 0.0, use_library=library)
                put("copies", picture="row", parts=[plain(p) for p in some], area=area, library=library, out=[plain(p) for p in got])
    # print beside its part's box: on the part, or on the board
    for off in (0, 20, 30, 34, 38, 42, 46):
        some = [one(20 + 84 * k + off, 30 + (off // 6 if k % 2 else 0), 58, 46, 0) for k in range(4)]
        put("print", picture="row", area=[0, 0, 60, 60], lines=[plain(p) for p in F.find_text(row, [0, 0, 60, 60])["parts"]], parts=[dict(p, angle=0.0) for p in some],
            read=[plain(p) for p in F.read_part_text(row, some)], attached=[plain(p) for p in F.attach_text([dict(p) for p in some], F.find_text(row, [0, 0, 60, 60])["parts"] + F.read_part_text(row, some))], boxes=[], said=[])

with open(os.path.join(OUT, "parts.jsonl"), "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
n = [len(o["parts"]) for r in rows if r["kind"] == "search" for o in r["out"]]
print(SET, len(rows), "recorded; searches", len(n), "parts", sum(n), "empty", n.count(0), "copies", sum(o["extra"] for r in rows if r["kind"] == "search" for o in r["out"]),
      "turned", sum(p["angle"] != 0 for r in rows if r["kind"] == "search" for o in r["out"] for p in o["parts"]))
