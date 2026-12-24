"""Records jobs that have a network of their own, for crates/vs-engine/tests/advanced.rs.

    python tools/record_advanced.py <Python app's folder> <out folder> [jobs] [seed]

The network is one made here that finds dark parts and bright print, in both
layouts a trained one can have. Jobs are inspected whole. Also numpy's random
numbers for the seeds training uses, and which checks can be learned."""
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO, OUT = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
# record_training.py uses the boards and the network of this one, and has its own third argument
MORE = sys.argv[3:] if __name__ == "__main__" else []
JOBS, SEED = int((MORE + [40])[0]), int((MORE + [40, 1222])[1]) if len(MORE) != 1 else 1222
os.environ["VS_OCR_MODELS"] = os.path.join(HERE, "models", "ocr")
os.environ["VS_CHECK_THREADS"] = "1"
sys.path.insert(0, REPO)
import cv2
import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper as nh
from vision_station import paths
paths.MODELS = os.path.join(HERE, "models")
from vision_station.core import advanced as A
from vision_station.core.engine import Project

R = random.Random(SEED)
W, H = 1700, 1000
os.makedirs(OUT, exist_ok=True)


def network(path, ends):
    """Scores every place of a 5 px grid twice: how dark a 45 px square is
    ("part"), and how much bright print a 150 x 30 px strip holds ("text")."""
    n = 640
    g = [h.make_node("ReduceMean", ["x"], ["g"], axes=[1], keepdims=1), h.make_node("Sub", ["g", "t"], ["d"]), h.make_node("Relu", ["d"], ["e"])]
    boxes, scores = [], []
    for k, (src, bw, bh) in enumerate((("g", 45, 45), ("e", 150, 30))):
        gh, gw = (n - bh) // 5 + 1, (n - bw) // 5 + 1
        g.append(h.make_node("AveragePool", [src], ["a%d" % k], kernel_shape=[bh, bw], strides=[5, 5]))
        g.append(h.make_node("Reshape", ["a%d" % k, "flat"], ["f%d" % k]))
        g.append(h.make_node("Mul", ["f%d" % k, "m%d" % k], ["u%d" % k]))
        g.append(h.make_node("Add", ["u%d" % k, "o%d" % k], ["v%d" % k]))
        g.append(h.make_node("Clip", ["v%d" % k, "zero", "top"], ["s%d" % k]))
        yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32) * 5
        boxes.append(np.stack([xx.ravel() + bw / 2, yy.ravel() + bh / 2, np.full(xx.size, bw), np.full(xx.size, bh)]).astype(np.float32))
        scores.append(xx.size)
    a, b = scores
    w = {"t": np.float32(.5), "flat": np.int64([1, 1, -1]), "zero": np.float32(0), "top": np.float32(.97), "m0": np.float32(-3.4), "o0": np.float32(1.45),
         "m1": np.float32(11), "o1": np.float32(-.05), "za": np.zeros((1, 1, a), np.float32), "zb": np.zeros((1, 1, b), np.float32)}
    box = np.concatenate(boxes, 1)[None]
    if ends:
        box = np.concatenate([box[:, :2] - box[:, 2:] / 2, box[:, :2] + box[:, 2:] / 2], 1)
        w["cls"] = np.concatenate([np.zeros((1, 1, a)), np.ones((1, 1, b))], 2).astype(np.float32)
        g += [h.make_node("Concat", ["s0", "s1"], ["s"], axis=2), h.make_node("Concat", ["box", "s", "cls"], ["six"], axis=1),
              h.make_node("Transpose", ["six"], ["y"], perm=[0, 2, 1])]
    else:
        g += [h.make_node("Concat", ["s0", "zb"], ["p"], axis=2), h.make_node("Concat", ["za", "s1"], ["q"], axis=2),
              h.make_node("Concat", ["box", "p", "q"], ["y"], axis=1)]
    w["box"] = box
    m = h.make_model(h.make_graph(g, "g", [h.make_tensor_value_info("x", T.FLOAT, (1, 3, n, n))], [h.make_tensor_value_info("y", T.FLOAT, None)],
                                  [nh.from_array(np.asarray(v), k) for k, v in w.items()]), opset_imports=[h.make_opsetid("", 17)], ir_version=8)
    onnx.save(m, path)


PARTS = [(120 + 230 * i, 130 + 260 * j) for j in range(3) for i in range(6)]
PRINT = [("LOT 4711", 180, 900), ("R15", 700, 900), ("AB12", 1100, 900)]


def board(seed, missing=(), pale=(), no_print=()):
    img = np.full((H, W, 3), (150, 175, 150), np.uint8)
    cv2.circle(img, (70, 70), 30, (240, 240, 240), -1)
    cv2.rectangle(img, (1590, 40), (1660, 100), (30, 60, 200), -1)
    cv2.rectangle(img, (20, 845), (W - 20, H - 20), (70, 75, 70), -1)
    for i, (x, y) in enumerate(PARTS):
        if i in missing:
            continue
        c = 105 if i in pale else 28
        cv2.rectangle(img, (x, y), (x + 90, y + 90), (c, c, c), -1)
        cv2.putText(img, "U%d" % i, (x + 12, y + 55), 0, 1, (150, 150, 150), 2, cv2.LINE_AA)
    for i, (t, x, y) in enumerate(PRINT):
        if i not in no_print:
            cv2.putText(img, t, (x, y), 0, 1.5, (240, 240, 240), 4, cv2.LINE_AA)
    return np.clip(img + np.random.default_rng(seed).normal(0, 3, img.shape), 0, 255).astype(np.uint8)


def moved(img, dx, dy, turn=0.):
    M = cv2.getRotationMatrix2D((W / 2, H / 2), turn, 1)
    M[:, 2] += [dx, dy]
    return cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REPLICATE)


def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        v = v.item()
    return None if isinstance(v, float) and not np.isfinite(v) else v


PICS = {"ref": board(1), "same": board(2), "shift": moved(board(3), 14, -9), "turn": moved(board(4), 6, 8, 1.4),
        "bad": board(5, missing=(2, 9), pale=(4, 5, 12), no_print=(1,)), "far": moved(board(6, missing=(7,)), 40, 22),
        "small": cv2.resize(board(7), (850, 500), interpolation=cv2.INTER_AREA)}


def job(n):
    tools = []
    if R.random() < .7:
        tools.append({"id": "locate", "type": "align", "params": {"roi": R.choice([[30, 30, 90, 90], [1570, 20, 110, 100]]), "min_score": .5,
                                                                   "angle_range": [-3, 3], "angle_step": 1}})
    for i, (x, y) in enumerate(PARTS):
        if R.random() < .75:
            j = R.choice([4, 8, 8, 12, 40])
            p = {"roi": [x - j, y - j, 90 + 2 * j, 90 + 2 * j], "min_score": R.choice([.2, .3, .65])}
            for k, v, c in (("search_pad", [5, 25], .3), ("ai", [False], .06), ("angle", [90, 8], .1), ("enabled", [False], .05), ("critical", [False], .1),
                            ("capture", ["dark"], .03), ("fixture", ["none"], .05)):
                if R.random() < c:
                    p[k] = R.choice(v)
            if R.random() < .08:
                p.update(shape="polygon", points=[[x - 6, y - 6], [x + 96, y - 4], [x + 98, y + 97], [x - 5, y + 95]])
            tools.append({"id": "u%d" % i, "type": "presence", "params": p})
    for i, (t, x, y) in enumerate(PRINT[:R.choice([0, 1, 3])]):
        p = {"roi": [x - 20, y - 50, R.choice([300, 260]), 66]}
        ty = R.choice(["ocv", "ocr"])
        if ty == "ocv":
            p["expect_text"] = t
        tools.append({"id": "t%d" % i, "type": ty, "params": p})
    if R.random() < .3:
        tools.insert(R.randint(0, len(tools)), {"id": "blobs", "type": "histogram", "params": {"roi": [100, 100, 300, 200]}})
    d = os.path.join(OUT, "job%d" % n)
    os.makedirs(os.path.join(d, "advanced"), exist_ok=True)
    of = R.choice(["ends", "raw"])
    meta = {"zoom": R.choice([.5, .5, .5, .4, .3, .8]), "imgsz": 640, "min_conf": .35, "tools": {}, "thresholds": {}}
    for t in tools:
        if t["type"] in A.KINDS and R.random() < .92:
            meta["tools"][t["id"]] = A.CLASSES.index(A.KINDS[t["type"]])
            if R.random() < .6:
                meta["thresholds"][t["id"]] = round(R.uniform(.15, .9), 3)
    if R.random() < .1:
        meta = {"zoom": .5, "imgsz": 640, "tools": {k: 1 - v for k, v in meta["tools"].items()}}
    json.dump(meta, open(os.path.join(d, "advanced", "model.json"), "w"))
    broken = R.random() < .05
    return d, {"name": "job", "tools": tools, "advanced": {"requested": True, "trained": R.random() < .95}}, of, broken


def main():
    rows = []
    for name in ("ends", "raw"):
        network(os.path.join(OUT, name + ".onnx"), name == "ends")
    for k, v in PICS.items():
        cv2.imwrite(os.path.join(OUT, k + ".png"), v)
    for seed in (0, 1, 7):
        g = np.random.default_rng(seed)
        steps = []
        for _ in range(60):
            op, n = R.choice(["shuffle", "random", "uniform", "normal", "integers"]), R.choice([2, 3, 7, 16, 17, 40, 640])
            if op == "shuffle":
                v = list(range(n))
                g.shuffle(v)
            elif op == "integers":
                v = [int(q) for q in g.integers(0, n, 2)]
            else:
                v = [float({"random": g.random, "uniform": lambda: g.uniform(-.5, 2.), "normal": lambda: g.normal(1, 3)}[op]())]
            steps.append([op, n, v])
        rows.append({"kind": "random", "seed": seed, "steps": steps})
    for n in range(JOBS):
        d, spec, of, broken = job(n)
        net = os.path.join(d, "advanced", "model.onnx")
        if broken:
            open(net, "wb").write(b"not a network")
        else:
            if os.path.exists(net):
                os.remove(net)
            os.link(os.path.join(OUT, of + ".onnx"), net)
        p = Project.__new__(Project)
        p.folder, p.id, p.spec, p.reference, p.calibration = d, "job%d" % n, spec, PICS["ref"], None
        p.tools, p.advanced = p.build_tools(), A.load(d, spec)
        for name in R.sample(sorted(PICS), 3):
            q = p.inspect(PICS[name])
            for u in ("id", "timestamp", "total_ms", "images", "records", "input_image"):
                q.pop(u, None)
            for t in q["tools"]:
                t.pop("ms")
            rows.append({"kind": "inspect", "job": "job%d" % n, "spec": spec, "picture": name, "out": clean(q)})
        items, skip = A.learnable(spec)
        z, keep, why = A.choose_zoom(items)
        rows.append({"kind": "learn", "spec": spec, "items": [[i["id"], i["cls"], clean(i["ref"])] for i in items], "skip": skip, "zoom": z,
                     "keep": [i["id"] for i in keep], "why": why})
    with open(os.path.join(OUT, "advanced.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    seen = {}
    for r in rows:
        for t in r.get("out", {}).get("tools", []):
            v = t["values"]
            k = "%s %s" % (t["type"], "error" if "ai" in v else "sure" if "ai_note" in v else "found" if v.get("ai_found") else
                           "caught" if t["message"].startswith("AI did not") else "not found" if "ai_found" in v else "not asked")
            seen[k] = seen.get(k, 0) + 1
    print(len(rows), "answers", seen)


if __name__ == "__main__":
    main()
