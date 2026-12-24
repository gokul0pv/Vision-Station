#!/usr/bin/env python3
"""vs-engine against its recordings, one build, then its independent parts side by side.

    python3 tools/check_engine.py cargo [part ...]      (the word cargo: it counts as a build)
Every part of tools/check.sh for this crate is run; the logs are the same ones in .check/. Exit 1 when anything differs."""
import json, os, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C = ROOT + "/.check"
SIDE_BY_SIDE = 3        # each part uses several cores and up to 1 GB itself
t0 = time.time()
b = subprocess.run(["cargo", "test", "--release", "-p", "vs-engine", "--no-run", "--message-format=json"], cwd=ROOT, capture_output=True, text=True)
if b.returncode:
    sys.exit(b.stderr[-3000:])
exe = {}
for l in b.stdout.splitlines():
    m = json.loads(l) if l.startswith("{") else {}
    if m.get("executable") and m.get("profile", {}).get("test"):
        exe[m["target"]["name"]] = m["executable"]
print(f"built in {time.time() - t0:.0f} s: {', '.join(sorted(exe))}", flush=True)
P = {}
for k in (1, 2, 3):
    P[f"eng{k}"] = ("agree", {"VS_ENGINE_CASES": f"{C}/eng{k}"}, [])
for k in (1, 2):
    P[f"adv{k}"] = ("advanced", {"VS_ADVANCED_CASES": f"{C}/adv{k}"}, [])
for k in ("mod1", "mod2", "mod3", "mod4", "rules"):
    P[k] = ("models", {"VS_MODEL_CASES": f"{C}/{k}"}, [])
for s in ("first", "poor", "big-nothing", "rounds", "many"):
    P["train-" + s] = ("training", {"VS_TRAINING_CASES": f"{C}/train", "VS_TRAINING_SET": s}, ["same_as_python"])
P["train-stops"] = ("training", {"VS_TRAINING_CASES": f"{C}/train"}, ["--skip", "same_as_python"])
for k in ("rest", "tuning", "parts", "files", "copies"):
    P[k] = (k, {}, [])
P["unit"] = ("vs_engine", {}, [])


def run(k):
    name, env, args = P[k]
    t = time.time()
    with open(f"{C}/{k}.log", "w") as f:
        code = subprocess.run([exe[name], *args, "--nocapture"], cwd=ROOT + "/crates/vs-engine", env={**os.environ, **env}, stdout=f, stderr=subprocess.STDOUT).returncode
    text = open(f"{C}/{k}.log", errors="replace").read()
    word = re.findall(r".*\d+ differ.*", text)[-1:] or re.findall(r"test result.*", text)[-1:]
    print(f"{'ok  ' if code == 0 else 'BAD '} {k:18} {time.time() - t:4.0f} s  {' '.join(word)[:150]}", flush=True)
    return code


want = [a for a in sys.argv[1:] if a != "cargo"] or list(P)
with ThreadPoolExecutor(SIDE_BY_SIDE) as pool:
    bad = sum(c != 0 for c in pool.map(run, want))
print(f"{len(want)} parts, {bad} bad, {time.time() - t0:.0f} s")
sys.exit(bad > 0)
