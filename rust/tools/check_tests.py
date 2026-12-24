#!/usr/bin/env python3
"""Every test program of the crates, one build, then side by side; a log each in .check/tests/.

    python3 tools/check_tests.py cargo [crate ...]     (the word cargo: it counts as a build)
vs-engine is left out unless named: its recordings are compared by tools/check_engine.py.
What fails is run once more alone, so that a busy machine is not taken for a fault: "BAD" failed both times,
"LOAD" only beside others (look at it: a race, or a time limit that is too short). Exit 1 when anything is BAD."""
import json, os, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS = ROOT + "/.check/tests"
SIDE_BY_SIDE = 3                    # memory: this Mac has 8 GB
SPLIT = {("vs-station", "sessions"), ("vs-win-settings", "all"), ("vs-win-editor", "windows"), ("vs-win-editor", "python"), ("vs-win-tools", "windows"), ("vs-canvas", "python")}
MAIN_PARTS = re.findall(r'\("(\w+)", \w+(?: as fn\(\))?\)', re.search(r"for \(name, part\) in \[(.*)\]", open(ROOT + "/crates/vs-win-main/tests/window.rs").read())[1])
FIRST = ["sessions", "windows", "window", "all", "python", "parts"]      # the long ones start first

t0 = time.time()
os.makedirs(LOGS, exist_ok=True)
names = [a for a in sys.argv[1:] if a != "cargo"]
b = subprocess.run(["cargo", "test", "--no-run", "--message-format=json", *(x for n in names for x in ("-p", n)), *([] if names else ["--workspace"])],
                   cwd=ROOT, capture_output=True, text=True)
if b.returncode:
    sys.exit("\n".join(json.loads(l)["message"]["rendered"] for l in b.stdout.splitlines() if l.startswith("{") and '"level":"error"' in l)[:6000] or b.stderr[-3000:])
jobs = []
for l in b.stdout.splitlines():
    m = json.loads(l) if l.startswith("{") else {}
    if not (m.get("executable") and m.get("profile", {}).get("test")):
        continue
    folder = os.path.dirname(m["manifest_path"])
    crate, target, exe = os.path.basename(folder), m["target"]["name"], m["executable"]
    if crate == "vs-engine" and crate not in names:
        continue
    if (crate, target) == ("vs-win-main", "window") and MAIN_PARTS:
        jobs += [(crate, f"{target}-{p}", exe, folder, [], {"WIN_MAIN_PART": p}) for p in MAIN_PARTS]
    elif (crate, target) in SPLIT:
        tests = re.findall(r"^(\S+): test$", subprocess.run([exe, "--list"], cwd=folder, capture_output=True, text=True).stdout, re.M)
        jobs += [(crate, f"{target}-{n.replace('::', '.')}", exe, folder, ["--exact", n], {}) for n in tests]
    else:
        jobs.append((crate, target, exe, folder, [], {}))
jobs.sort(key=lambda j: next((i for i, w in enumerate(FIRST) if j[1].startswith(w)), 99))
print(f"built in {time.time() - t0:.0f} s, {len(jobs)} runs", flush=True)


def run(j, again=False):
    crate, name, exe, folder, args, env = j
    log, t = f"{LOGS}/{crate}-{name}{'-alone' if again else ''}.log", time.time()
    with open(log, "w") as f:
        try:
            code = subprocess.run([exe, *args, "--nocapture"], cwd=folder, env={**os.environ, **env}, stdout=f, stderr=subprocess.STDOUT, timeout=900).returncode
        except subprocess.TimeoutExpired:
            code = "stopped after 900 s"
    text = open(log, errors="replace").read()
    seen = re.findall(r"test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored", text)
    if code == 0 and not seen:
        code = "no test ran"
    word = " ".join(re.findall(r"\d+ differ", text)[-1:]) + (f" {seen[-1][0]} passed" + (f", {seen[-1][2]} IGNORED" if seen[-1][2] != "0" else "") if seen else "")
    why = (re.findall(r"panicked at .*\n.*", text) or [""])[0].replace("\n", " | ")[:220]
    print(f"{'ok  ' if code == 0 else 'fail'} {time.time() - t:4.0f} s  {crate} {name}{' (alone)' if again else ''}: {word} {'' if code == 0 else f'[{code}] {why}'}", flush=True)
    return code == 0


with ThreadPoolExecutor(SIDE_BY_SIDE) as pool:
    fine = list(pool.map(run, jobs))
failed = [j for j, ok in zip(jobs, fine) if not ok]
bad = [j for j in failed if not run(j, True)]
print(f"{len(jobs)} runs, BAD: {', '.join(j[0] + ' ' + j[1] for j in bad) or 'none'}, LOAD: {', '.join(j[0] + ' ' + j[1] for j in failed if j not in bad) or 'none'}, {time.time() - t0:.0f} s")
sys.exit(bool(bad))
