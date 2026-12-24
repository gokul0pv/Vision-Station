"""The Python side of tools/speed_compare.py: inspects when told to and says how
long each step took. The same requests as crates/vs-engine/examples/speed_worker.rs.

    python tools/speed_worker.py <Python app's folder>"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.abspath(sys.argv[1]))
import cv2
import numpy as np
from vision_station import paths
paths.MODELS = os.path.join(HERE, "models")
from vision_station.core import annotate, imio
from vision_station.core.engine import Project

JOBS, PICTURES = {}, {}
say = os.fdopen(os.dup(1), "w")
os.dup2(2, 1)                                   # nothing else may write among the answers


def plain(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v.item() if hasattr(v, "item") else str(v)


def one(q):
    p = JOBS.get(q["job"]) or JOBS.setdefault(q["job"], Project(q["job"]))
    tools = None if q.get("only") is None else [t for t in p.tools if t.id in q["only"]]
    if tools is not None and q["picture"] not in PICTURES:
        PICTURES[q["picture"]] = imio.imread(q["picture"])
    t = [time.perf_counter()]
    lap = lambda: t.append(time.perf_counter())
    img = PICTURES[q["picture"]] if tools is not None else imio.imread(q["picture"])
    lap()
    r = p.inspect(img, tools=tools)
    lap()
    if tools is not None:                       # some checks alone: nothing is drawn
        return {"read": 0, "checks": (t[2] - t[1]) * 1000, "draw": 0, "write": 0, "verdict": r["verdict"], "tools": r["tools"]}
    pic = annotate.draw(img, r, banner=True, title="job", labels=True)
    lap()
    if not imio.imwrite(q["out"], pic, [int(cv2.IMWRITE_JPEG_QUALITY), 97]):
        raise OSError("not written")
    lap()
    ms = [(b - a) * 1000 for a, b in zip(t, t[1:])]
    return dict(zip(("read", "checks", "draw", "write"), ms), verdict=r["verdict"], tools=r["tools"])


for line in sys.stdin:
    try:
        a = one(json.loads(line))
    except Exception as e:
        a = {"error": "%s: %s" % (type(e).__name__, e)}
    say.write(json.dumps(a, default=plain) + "\n")
    say.flush()
