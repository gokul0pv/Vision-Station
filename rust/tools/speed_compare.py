"""Whole inspections and single checks, timed in the Python app and in Rust.

    python tools/speed_compare.py <Python app's folder> <jobs folder> [runs] [slowest] [quiet] [jobs=a,b] [rust=<program>] [other=<program>]

Jobs folder: tools/speed_jobs.py. Rust: cargo build --release -p vs-engine
--example speed_worker. Both programs stay open and are asked in turn, one run
at a time, Rust first and Python first alternately: whatever else the computer
does meets both. After 2 or 3 runs for warming up, `runs` runs over three pictures;
then the `slowest` check types of each job alone (where alone they mean
something). Medians in ms, and the middle half of the ratios. The answers are compared too: a time for another answer is worth nothing.

other: a second Rust program (a repair not yet taken over), measured beside
the first in the job named by otherjobs= (text).

quiet: holds both build places (.check/slots) while measuring, for at most
5 minutes; jobs that would not fit into them are named, not measured."""
import fcntl
import json
import os
import statistics as st
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO, JOBS = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
words = [a for a in sys.argv[3:] if not a.isdigit()]
numbers = [int(a) for a in sys.argv[3:] if a.isdigit()]
RUNS, SLOWEST = (numbers + [20, 4][len(numbers):])[:2]
opt = dict(a.split("=", 1) for a in words if "=" in a)
NAMES = opt.get("jobs", "demo,board,text,networks").split(",")
RUST = opt.get("rust", os.path.join(HERE, ".targets/speed/release/examples/speed_worker"))
LIMIT = 285
STEPS = ("read", "checks", "draw", "write")
env = dict(os.environ, VS_HOME=HERE, VS_DEVICE="CPU", VS_OCR_MODELS=os.path.join(HERE, "models", "ocr"),
           ORT_DYLIB_PATH=os.path.join(HERE, "runtime", "libonnxruntime.dylib"), VS_BACKBONE=os.path.join(JOBS, "backbone.onnx"))


class Side:
    def __init__(self, name, cmd):
        self.name = name
        self.out = os.path.join(JOBS, "written-%s.jpg" % name)
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(os.path.join(JOBS, name + ".log"), "w"),
                                  text=True, env=env)

    def ask(self, job, k, only):
        d = os.path.join(JOBS, job)
        if os.path.exists(self.out):
            os.remove(self.out)             # the station writes each picture under a new name
        self.p.stdin.write(json.dumps({"job": d, "picture": os.path.join(d, "picture%d.png" % (k % 3)), "only": only, "out": self.out}) + "\n")
        self.p.stdin.flush()
        a = json.loads(self.p.stdout.readline())
        if "error" in a:
            sys.exit("%s, %s %s: %s" % (self.name, job, only or "", a["error"]))
        return a


def said(a):
    """An answer without its times and drawings."""
    return [a["verdict"]] + [(t["tool_id"], t["status"], t.get("message"), t["score"] if t["type"] != "code_read" else 0) for t in a["tools"]]


def measure(sides, job, only, runs, warm):
    ms, differ = {s.name: [] for s in sides}, 0
    last = {}
    for k in range(-warm, runs):
        for s in sides[k % len(sides):] + sides[:k % len(sides)]:
            last[s.name] = s.ask(job, k + warm, only)
            if k >= 0:
                ms[s.name].append([last[s.name][x] for x in STEPS])
        differ += sum(said(a) != said(last["python"]) for a in last.values())
    return ms, differ, last


def line(name, ms, differ, alone=False):
    row = {s: [st.median(r[i] for r in v) for i in range(4)] + [st.median(sum(r) for r in v)] for s, v in ms.items()}
    p = row.pop("python")
    for side, r in row.items():
        q1, _, q3 = st.quantiles([b[1] / a[1] for a, b in zip(ms["python"], ms[side])], n=4) if len(ms[side]) > 1 else (0, 0, 0)
        cells = [] if alone else ["%.1f / %.1f" % (a, b) for a, b in zip(p, r)]
        cells = cells or ["%.1f / %.1f" % (p[1], r[1])]
        print("| %s | %s | %.2f (%.2f to %.2f) | %s |" % (name + (", " + side if side != "rust" else ""), " | ".join(cells), r[1] / p[1], q1, q3, differ or "same"), flush=True)


held = []
if "quiet" in words:
    held = [open(os.path.join(HERE, ".check/slots", n), "a") for n in "12"]
    for f in held:
        fcntl.flock(f, fcntl.LOCK_EX)
start = time.time()
sides = [Side("rust", [RUST]), Side("python", [sys.executable, os.path.join(HERE, "tools/speed_worker.py"), REPO])]
other = [Side("rust with the proposal", [opt["other"]])] if "other" in opt else []
try:
    print("load of the computer at the start: %.1f; %d runs each; python / rust in ms" % (os.getloadavg()[0], RUNS))
    print("| job | read picture | checks | draw | write JPEG | whole | checks, rust/python | answers |\n|---|---|---|---|---|---|---|---|")
    slow = []
    for name in NAMES:
        t0 = time.time()
        here = sides + (other if name in opt.get("otherjobs", "text").split(",") else [])
        for s in here:
            s.ask(name, 0, None)
        a_run = time.time() - t0
        if time.time() - start + (RUNS + 2) * a_run * .8 > LIMIT and held:
            print("| %s | not measured: no time left in this quiet place |" % name)
            continue
        ms, differ, last = measure(here, name, None, RUNS, 2)
        line("**%s**" % name, ms, differ)
        if differ:
            for a, b in zip(said(last["python"]), said(last["rust"])):
                if a != b:
                    print("    differs: python %s rust %s" % (a, b))
        by = {}
        for a, b in zip(last["python"]["tools"], last["rust"]["tools"]):
            v = by.setdefault(a["type"], [0, 0, a["tool_id"]])
            v[0], v[1] = max(v[0], a.get("ms") or 0), max(v[1], b.get("ms") or 0)
        slow += sorted(((max(v[:2]), name, ty, v[2]) for ty, v in by.items()), reverse=True)[:SLOWEST]
    if SLOWEST:
        print("\nThe slowest checks alone, one of the kind, without Align\n")
        print("| check | ms | rust/python | answers |\n|---|---|---|---|")
    for n, (_, name, ty, i) in enumerate(slow):
        if held and time.time() - start > LIMIT:
            print("not measured, no time left:", ", ".join("%s (%s)" % (s[2], s[1]) for s in slow[n:]))
            break
        ms, differ, _ = measure(sides, name, [i], RUNS, 2)
        line("%s (%s)" % (ty, name), ms, differ, True)
finally:
    for s in sides + other:
        s.p.stdin.close()
        s.p.wait(20)
    for f in held:
        f.close()
    print("\n%.0f s; load of the computer at the end: %.1f" % (time.time() - start, os.getloadavg()[0]))
