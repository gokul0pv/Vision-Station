"""Record what the Python app's storage modules do, for vs-store's tests.

    python tools/record_store.py <Python app's folder> <out.jsonl>

Works only in a temporary folder; every name and value is made up."""
import json, os, random, shutil, sys, tempfile, types
sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])
from vision_station.core import dedupe as D, picture_index as I, result_images as RI, results as RS
R = random.Random(20261223); out = open(sys.argv[2], "w", encoding="utf-8"); count = {}
def rec(fn, args, ok):
    out.write(json.dumps({"fn": fn, "args": args, "ok": ok}, ensure_ascii=False) + "\n"); count[fn] = count.get(fn, 0) + 1

FL = [0.0, -0.0, 1.0, 0.1, 1e-4, 1e-5, 1.5e-7, 1e15, 1e16, 1.25e22, 123456789.125, 2.675, 0.5, 1.5, 2.5, 1/3, 1e300, 5e-324, 100.0]
for f in FL + [R.uniform(-1, 1) * 10 ** R.randint(-9, 18) for _ in range(1500)]:
    rec("dumps", [f, None], json.dumps(f))
    for n in (0, 1, 2, 4): rec("round", [f, n], float(round(f, n)))
STR = ["", "a", "é", "日本", "😀", 'q"\\', "\n\r\t\b\f\x01\x7f", "\u2028", "Top side", "A&B", "x/y", "²", "Ⅷ", "Ⓐ", "का", "a.b", "ß-_"]
def val(d=0):
    k = R.randint(0, 7 if d < 3 else 5)
    if k == 6: return [val(d + 1) for _ in range(R.randint(0, 3))]
    if k == 7: return {R.choice(STR): val(d + 1) for _ in range(R.randint(0, 3))}
    return [None, True, False, R.randint(-10**6, 10**12), R.choice(FL), R.choice(STR)][k]
for _ in range(800):
    v = val(); ind = R.choice([None, 2]); rec("dumps", [v, ind], json.dumps(v, indent=ind))
for s in STR: rec("safe", [s], RI._safe(s))
def cfg():
    c = {k: R.random() < .5 for k in ("clean_good", "marked_good", "marked_ng", "annotated", "original") if R.random() < .5}
    for k, v in (("folder", ["/r", ""]), ("which", ["all", "fail", "pass", "none"]), ("format", ["png", "jpg", "avif", "gif"]), ("subfolder", ["FIC1", ""]), ("code", ["FIC1", "", "a/b é"])):
        if R.random() < .6: c[k] = R.choice(v)
    return c
for _ in range(800):
    c, v = cfg(), R.choice(["PASS", "FAIL", "WARN"]); rec("kinds", [c, v], RI.kinds(c, v)); rec("wanted", [c, v], RI.wanted(c, v))
    c["folder"] = "/r"; w = R.choice([1766400000.0, 1766400000.0009995, 1.5, 1751299199.9996]) + R.randint(0, 10**7) / 1000
    n = R.choice(STR); rec("paths_for", [c, n, v, w], list(RI.paths_for(c, n, v, w)))

DAYS = ["2026-11-19", "2026-12-02", "2026-13"]; CODES = ["FIC123", "fic1234", "A_B", "S N"]
def name():
    job = R.choice(["Top", "Top_side", "", "Job_1"]); v = R.choice(["_ACCEPT", "_REJECT", ""]); o = R.choice(["", "", "_original"]); e = R.choice([".jpg", ".PNG", ".avif", ".txt", ""])
    k = R.randint(0, 3)
    if k == 0: return "143502_118_%s%s%s%s" % (job, v, o, e)
    if k == 1: return "%s_%s_2026-12-10_143502_%03d%s%s%s" % (R.choice(CODES).replace(" ", "_"), job, R.randint(0, 999), v, o, e)
    if k == 2: return "%s%s%s%s" % (job or "x", v, o, e)
    return R.choice([".hidden.jpg", "..jpg", "a.b.jpg", "_ACCEPT.jpg", "14350_118_a.jpg", "é_2026-12-10_143502_118.jpg"])
def rel():
    f = [R.choice(DAYS + CODES) for _ in range(R.randint(0, 6))]
    return "/".join(f + [name()])
def pic(p): return [p.day, p.code, p.job, p.verdict, p.time, p.original, p.key]
for _ in range(2000):
    r, m = rel(), 1766400000.0 + R.randint(0, 10**6); rec("picture", ["/root/" + r, "/root", m], pic(I.Picture("/root/" + r, "/root", m)))
for _ in range(25):
    root = os.path.realpath(tempfile.mkdtemp()); files = sorted({rel() for _ in range(40)}); files = [[f, 1766400000 + 7 * i] for i, f in enumerate(files)]; R.shuffle(files)
    for f, m in files:
        p = os.path.join(root, f)
        if os.path.isdir(p) or any(os.path.isfile(os.path.join(root, *f.split("/")[:i])) for i in range(1, f.count("/") + 1)): continue
        os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "w").close(); os.utime(p, (m, m))
    ix = I.PictureIndex(); ix.set_roots([root, root + "/", ""]); ix.scan(); qs = []
    for _q in range(25):
        q = [R.choice(["", "fic123", "FIC", "top", "2026-11 top", "a_b", "reject", "zzz"]), R.choice([3, 500]), R.choice([None, "ACCEPT", "REJECT"]), R.random() < .5]
        got, n = ix.search(*q); qs.append([q, [os.path.relpath(p.path, root) for p in got], n])
    rec("index", [files], qs); shutil.rmtree(root)

for _ in range(30):
    root = os.path.realpath(tempfile.mkdtemp()); files = []
    for i in range(14):
        f = "%s/%s%s" % (R.choice(["a", "b/ok", "advanced", "c"]), R.choice(["", "advanced_"]), R.choice(["p.png", "p.PNG", "q.jpg", "n.txt", "model.pt", "model.onnx", "p.png.dedupe-old"]))
        files.append([f, R.choice([5000, 5000, 100]), R.choice("xxy"), 1766400000 + R.choice([0, 0, 9])])
    files = list({f[0].lower(): f for f in files}.values())
    for f, n, c, m in files:
        p = os.path.join(root, f); os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "w").write(c * n); os.utime(p, (m, m))
    got = D.link_duplicates(root); tree = {}
    for d, _x, fs in os.walk(root):
        for f in fs: p = os.path.join(d, f); tree.setdefault(os.stat(p).st_ino, []).append(os.path.relpath(p, root))
    rec("dedupe", [files], [list(got), sorted(sorted(v) for v in tree.values())]); shutil.rmtree(root)

from vision_station.core import job as J, atomic as A
import time as _t
NAMES = ["Top", "top", "Side 2", "CON", "com7", "COM10", "x" * 60, "a" * 39 + "  b", "", "__", "é side", "日本", "²", "Ⓐ", "İ", "a/b", "Top_2", "job"]
def job_case(R, kinds):
    root = tempfile.mkdtemp(); f = os.path.join(root, "board"); j = J.create_job(f, "Board é"); ops, log = [], []
    J.time = types.SimpleNamespace(time=lambda: 1766400000.5, monotonic=_t.monotonic, sleep=_t.sleep, perf_counter=_t.perf_counter)
    for _i in range(R.randint(2, 9)):
        ids = [m["id"] for m in j.spec["sides"]]; op = R.choice(kinds); n = R.choice(NAMES); sid = R.choice(ids + ["gone"])
        if op == "add":
            sid = j.unique_side_id(n); d = os.path.join(f, "sides", sid); os.makedirs(os.path.join(d, "models"))
            A.write_json(os.path.join(d, "project.json"), {"id": sid, "name": n, "tools": []}); j.spec.setdefault("sides", []).append({"id": sid, "name": n}); j.save()
        elif op == "rename": j.rename_side(sid, n)
        elif op == "remove": j.remove_side(sid, 0)
        elif op == "busy":                      # nothing can be moved into removed/
            to = os.path.join(f, "removed"); os.makedirs(to, exist_ok=True); os.chmod(to, 0o555); j.remove_side(sid, 0)
            if os.path.isdir(to): os.chmod(to, 0o755)
        elif op == "tidy": J.Job.move_leftovers(f); j.load()
        else: n = ["board/%s/t.score" % i for i in ids] + ["%s/t.n" % sid, "board/x/y"]; j.set_posted(n)
        ops.append([op, sid, n]); log.append([open(j.path, encoding="utf-8").read(), sorted(os.listdir(os.path.join(f, "sides"))), sorted(os.listdir(os.path.join(f, "removed"))) if os.path.isdir(os.path.join(f, "removed")) else []])
    rec("job", [ops], log); shutil.rmtree(root)
for _ in range(150): job_case(R, ["add", "add", "add", "rename", "remove", "post"])

NOW = 1766400000.0
RS.time = types.SimpleNamespace(time=lambda: NOW, sleep=__import__("time").sleep)
for k in range(12):
    root = tempfile.mkdtemp(); st = RS.ResultStore(root, "job/side"); runs = []
    for i in range(40):
        tools = [{"tool_id": R.choice(["a", "b", "c", "d"]) , "type": "ocr", "status": R.choice(["pass", "fail", "error", "warn"]), "score": R.choice([0.5, 1.0, 0.12345]), "ms": 1.25,
                  "message": R.choice(["", 'say "hi", ok', "é\nline"]), "values": {"t": R.choice(STR), "n": R.choice(FL)}} for _ in range(R.randint(0, 3))]
        runs.append([{"id": "run%d" % i, "timestamp": NOW - 3601.5 * i, "verdict": R.choice(["PASS", "PASS", "FAIL", "WARN"]), "total_ms": R.choice([10.25, 99.95, 1e-5]), "source": "cam",
                      "barcode": R.choice([None, "FIC1", ""]), "tools": tools}, R.choice(["", "op"]), R.choice([None, "/p/x.jpg"])])
    for r, op, im in runs: st.log(r, None, op, im)
    gone = ["run3", "run7", "nope"]
    for g in gone: st.remove_run(g)
    end = __import__("time").monotonic() + 20
    while st._q.unfinished_tasks and __import__("time").monotonic() < end: __import__("time").sleep(.01)
    def reads():
        o = {}
        for h in (None, 0, 5.5, 30):
            csvp = os.path.join(root, "o.csv"); n = st.export_csv(csvp, h)
            o[str(h)] = [st.recent(7, h), st.summary(h), [[p["count"], p["pct_of_rejects"]] for p in st.pareto(h)], n, sorted(open(csvp, encoding="utf-8", newline="").read().split("\r\n"))]
        c = st._connect(); o["values"] = [r[0] for r in c.execute("SELECT values_json FROM tool_results ORDER BY id")]; c.close()
        o["hourly"] = st.hourly_yield(12); o["failed"] = [st.failed_tools_for(i) for i in (1, 2, 5)]; return o
    a = reads(); n = st.purge_older_than(1); rec("results", [runs, gone, NOW], [a, n, reads()]); st.close(); shutil.rmtree(root)
# 26 December: folders in use when their job is deleted, moved later. Last, so that the cases before stay as they were
R2 = random.Random(20261226)
for _ in range(40): job_case(R2, ["add", "add", "add", "rename", "remove", "post", "busy", "busy", "tidy"])
out.close(); print(sum(count.values()), "cases", count)
