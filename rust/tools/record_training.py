"""Records whole training sessions of a job's own network, for
crates/vs-engine/tests/training.rs, with tools/fake_vforge.sh as the trainer.

    python tools/record_training.py <Python app's folder> <out folder>

Kept: every tile and label the trainer was given, how it was started, the
model's record, the job's files afterwards, and what the window was told."""
import json
import os
import re
import shutil
import sys
import tempfile
import time
import zlib

from record_advanced import A, H, HERE, OUT, PARTS, PRINT, Project, W, board, clean, cv2, moved, network, np

WORK = tempfile.mkdtemp(prefix="vs-train-")
FORGE = os.path.join(WORK, "forge")
os.makedirs(FORGE)
shutil.copy(os.path.join(HERE, "tools", "fake_vforge.sh"), os.path.join(FORGE, "vforge"))
os.environ["VS_FORGE"] = os.path.join(FORGE, "vforge")
network(os.path.join(OUT, "net.onnx"), True)
shutil.copy(os.path.join(OUT, "net.onnx"), FORGE)
PICS = {"ref": board(1), "a": board(2), "b": moved(board(3), 14, -9), "c": moved(board(4), 6, 8, 1.4), "d": moved(board(5), -9, 5, -.6),
        "one_gone": board(6, missing=(2,)), "many_gone": board(7, missing=range(3, 15)), "lost": np.full((H, W, 3), 90, np.uint8),
        "small": cv2.resize(board(8), (850, 500), interpolation=cv2.INTER_AREA)}
for k, v in PICS.items():
    cv2.imwrite(os.path.join(OUT, k + ".png"), v)


def tools(parts=range(18), big=False, **more):
    out = [{"id": "locate", "type": "align", "params": {"roi": [30, 30, 90, 90], "min_score": .5, "angle_range": [-3, 3], "angle_step": 1}}]
    for i in parts:
        x, y = PARTS[i]
        out.append({"id": "u%d" % i, "type": "presence", "params": dict({"roi": [x - 8, y - 8, 106, 106], "min_score": .3, "search_pad": 12}, **more)})
    t, x, y = PRINT[0]
    out.append({"id": "lot", "type": "ocr", "params": {"roi": [x - 20, y - 50, 300, 66]}})
    if big:
        out[1:] = [{"id": "big%d" % i, "type": "presence", "params": {"roi": [60 + 300 * i, 60, 1150, 760], "min_score": .2}} for i in range(2)] + \
                  [{"id": "tiny", "type": "presence", "params": {"roi": [70, 70, 5, 5], "min_score": .1}},
                   {"id": "u4", "type": "presence", "params": {"roi": [PARTS[4][0] - 8, PARTS[4][1] - 8, 106, 106], "min_score": .3}}]
    return out


# name, checks, then teachings one after another: (pictures, settings, what the trainer does)
SETS = [
    ("first", tools(range(0, 18, 2)), [(["a", "b", "c"], {}, ["ok"]), (["d", "one_gone"], {}, ["plain"]), (["b", "a"], {"keep_earlier": False}, ["ok"])]),
    ("poor", tools(range(12)), [(["lost", "a", "lost", "lost"], {}, []), (["many_gone", "many_gone", "a"], {}, []), (["a", None, None, None], {"n_pictures": 4}, []),
                                (["a", "small"], {}, []), (["a", "one_gone", "one_gone"], {}, ["full", "full", "ok"]), (["a", "b"], {}, ["error"]),
                                (["a", "b"], {}, ["dies"]), (["a", "b"], {}, ["gone"]), (["a", "b"], {}, ["full", "full", "full"]), (["a", "b"], {"epochs": 5}, ["ok"])]),
    ("big", tools(big=True), [(["a", "b"], {"model_size": "medium"}, ["ok"])]),
    ("rounds", tools([0, 7]), [(["a", "b", "c", "d", "a", "b", "c", "d", "a", "b"], {"rounds": True, "light": 100}, ["ok"])]),
    ("many", tools([3]), [(["a", "b", "c", "d"] * 4 + ["a", "c"], {}, ["ok"])]),
    ("nothing", tools([])[:1], [(["a"], {}, [])]),
]


class Light:
    def __init__(self, base):
        self.base, self.sent = base, []

    def use_job_level(self, pid, level=None):
        self.sent.append(["use", pid, level])

    def hold(self, why):
        self.sent.append(["hold", why])

    def release(self, why):
        self.sent.append(["release", why])

    def settle(self):
        self.sent.append(["settle"])

    def job_level(self, pid, level=None):
        return self.base

    def send_level(self, v):
        self.sent.append(["level", v])


def stamps(text):
    all_ = sorted(set(re.findall(r"good_(\d{8}_\d{9})", text)))
    for i, s in enumerate(all_):
        text = text.replace(s, "T%d" % i)
    return text


def files(d):
    out = {}
    for root, _dirs, names in os.walk(d):
        for n in names:
            p = os.path.join(root, n)
            if n.endswith(".png"):
                m = cv2.imread(p)
                out[os.path.relpath(p, d)] = "%s %08x" % (m.shape, zlib.crc32(np.ascontiguousarray(m).tobytes()))
            elif n.endswith((".txt", ".yaml")):
                out[os.path.relpath(p, d)] = open(p).read()
            else:
                out[os.path.relpath(p, d)] = ""
    return dict(sorted(out.items()))


def read(p):
    return json.load(open(p)) if os.path.exists(p) else None


rows, only = [], sys.argv[3].split(",") if len(sys.argv) > 3 else None
for name, checks, teachings in SETS:
    if only and name not in only:
        continue
    d = os.path.join(WORK, name)
    os.makedirs(d)
    shutil.copy(os.path.join(OUT, "ref.png"), os.path.join(d, "reference.png"))
    spec = {"name": name, "reference_image": "reference.png", "tools": checks, "advanced": {"requested": True, "trained": False}}
    json.dump(spec, open(os.path.join(d, "project.json"), "w"))
    steps = []
    for pics, opt, mode in teachings:
        shutil.rmtree(os.path.join(FORGE, "data"), ignore_errors=True)
        open(os.path.join(FORGE, "args.txt"), "w").close()
        open(os.path.join(FORGE, "mode"), "w").write("\n".join(mode) + "\n")
        o = dict(opt)
        light = Light(o.pop("light")) if "light" in o else None
        left = list(pics)
        o.setdefault("n_pictures", len(pics))
        s = A.Session(Project(d), lambda: None if left[0] is None and left.pop(0) is None else PICS[left.pop(0)].copy(), light=light,
                      pid="j" if light else None, **o).start()
        rounds = 0
        while not s.snapshot()["done"]:
            if s.snapshot()["waiting"]:
                s.take_round() if rounds < len(pics) // A.ROUND else s.finish_capture()
                rounds += 1
            time.sleep(.01)
        s.wait()
        st = s.snapshot()
        keep = {k: st[k] for k in ("stage", "progress", "message", "ok", "cancelled", "error", "result", "epoch", "epochs", "round", "taken", "earlier", "can_cancel")}
        if keep["result"]:
            keep["result"].pop("seconds")
        model, job = read(os.path.join(d, "advanced", "model.json")), read(os.path.join(d, "project.json"))
        for v in (model, job["advanced"]):
            if v:
                v.pop("trained_at", None)
        row = {"pictures": pics, "options": opt, "mode": mode, "state": clean(keep), "model": model, "job": job, "files": files(d),
               "given": files(os.path.join(FORGE, "data")), "args": open(os.path.join(FORGE, "args.txt")).read(), "light": light and light.sent}
        steps.append(json.loads(stamps(json.dumps(row)).replace(WORK, "<WORK>")))
        time.sleep(1.1)                          # the next one's pictures are named by the time
    rows.append({"name": name, "spec": spec, "teachings": steps})
    print(name, [(t["state"]["ok"], t["state"]["error"], len(t["given"]), (t["state"]["result"] or {}).get("validation")) for t in steps])
with open(os.path.join(OUT, "training-%s.jsonl" % "-".join(only or ["all"])), "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
shutil.rmtree(WORK)
