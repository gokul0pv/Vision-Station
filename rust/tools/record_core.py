"""Record what the Python app's rule modules answer, for tests/agree.rs.

    python tools/record_core.py <Python app's folder> <out.jsonl>

Inputs are generated from a fixed seed; every value is made up."""
import copy, json, random, sys
sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])
from vision_station.core import barcode as B, schema as S, terminals as T, xml_report as X
from vision_station.core.board_cycle import BoardCycle
from vision_station.core import history as H

R = random.Random(20261222)
out = open(sys.argv[2], "w", encoding="utf-8")
count = {}

def rec(fn, args, call):
    a = copy.deepcopy(args)
    try:
        r = {"ok": call(*args)}
    except (ValueError, TypeError) as e:
        r = {"err": type(e).__name__}
    out.write(json.dumps(dict(fn=fn, args=a, **r), ensure_ascii=False) + "\n")
    count[fn] = count.get(fn, 0) + 1

CODES = ["FIC12345678", "fic12345678", "S/N FIC12345678", "FIC123", "", "  FIC12345678\r\n", "]C1FIC12345678",
         "A,B;FIC12345678", "abc:def", "FIC 1234 5678", "straße", "ÉCOLE", "İstanbul", "ﬁc12345678", "日本123", "a\tb",
         "x/y\\z?", "..", " . ", "con|<>", "\x1c12\x1f", "12\u00a034", "O0I1", "S5B8Z2", "RiS", "R15", "0", "\x7fAB", "a\x85b"]
PRE = ["", "FIC", "fic", "S/N", "ß", "ss", "İ", "É", "日", "]C1", "ﬁ"]
def cfg():
    c = {}
    if R.random() < .8: c["prefix"] = R.choice(PRE)
    if R.random() < .7: c["length"] = R.choice([0, 0, 3, 6, 11, 11, 14, None, "11", "x", 11.9, True])
    if R.random() < .4: c["match_case"] = R.choice([True, False])
    for k, v in (("enabled", [True, False]), ("mode", ["auto", "manual"]), ("auto_trigger", ["button", "always"])):
        if R.random() < .5: c[k] = R.choice(v)
    return c
def code():
    return R.choice(CODES) if R.random() < .7 else R.choice(CODES) + R.choice([" ", ",", "-", "\n", ""]) + R.choice(CODES)

for _ in range(1500):
    rec("check", [code(), cfg()], B.check)
    rec("pick_code", [code(), cfg()], B.pick_code)
    rec("code_from_texts", [[code() for _ in range(R.randint(0, 3))], cfg()], B.code_from_texts)
    rec("code_matches", [code(), [code() for _ in range(R.randint(0, 3))], R.random() < .5, R.random() < .5], B.code_matches)
for _ in range(300):
    rec("describe", [cfg()], B.describe); rec("clean", [code()], B.clean); rec("folder_name", [code()], B.folder_name)
    rec("is_auto", [cfg()], B.is_auto); rec("on_button", [cfg()], B.on_button)
    m = dict(cfg(), **{k: v for k, v in (("port", R.choice(["COM7", "", None])), ("baud", R.choice([9600, "115200", None, "fast"])),
             ("auto_port", R.choice(["", "COM3"])), ("auto_parity", R.choice(["", "E", None]))) if R.random() < .7})
    rec("migrate", [m], B.migrate)
    rec("result_cfg", [{k: R.random() < .5 for k in ("clean_good", "annotated", "original") if R.random() < .6}, "/r", code()], B.result_cfg)

TYPES = sorted(S.SCHEMA)
def tools(n):
    ts, ids = [], ["t%d" % i for i in range(n)]
    for i in ids:
        p = {}
        for k in ("capture", "fixture", "first", "second", "source", "third"):
            if R.random() < .3: p[k] = R.choice(ids + ["", "default", "auto", "none"])
        if R.random() < .3: p["links"] = {R.choice(["min_score", "expect_count"]): R.choice(ids) + R.choice([".score", ".a.b"])}
        for k in ("compare_barcode", "code_from_text"):
            if R.random() < .25: p[k] = R.random() < .7
        t = {"id": i, "type": R.choice(["ocr", "code_read", "align"] + TYPES), "params": p}
        if R.random() < .2: t["enabled"] = R.random() < .5
        ts.append(t)
    return ts, ids
def results(ids):
    return {i: {"values": {"n": 3, "ok": True, "name": "x", "f": 1.5}} for i in ids if R.random() < .5}
def names(ts, d):
    base = ["InputImage", "Fixture", "first", "second", "source", "min_score", "nope", "expect_count", "third"]
    t = next((t for t in ts if t["id"] == d), None)
    return base + ([k for k, _ in T.linkable_params(t)] if t else [])
def changed(f):
    def run(ts, *a):
        r = f(ts, *a); return [r, ts]
    return run
for _ in range(1200):
    ts, ids = tools(R.randint(1, 6)); d = R.choice(ids + ["gone"]); n = R.choice(names(ts, d))
    rec("link", [ts, d, n, R.choice(ids + [T.SOURCE, "gone"]), R.choice(["OutputImage", "Pose", "Feature", "Blobs", "score", "n"])], changed(T.link))
    ts, ids = tools(R.randint(1, 6)); d = R.choice(ids + ["gone"])
    rec("compatible_sources", [ts, d, R.choice(names(ts, d)), results(ids)], T.compatible_sources)
for _ in range(500):
    ts, ids = tools(R.randint(1, 6)); rec("unlink", [ts, R.choice(ids + ["gone"]), R.choice(names(ts, ids[0]))], changed(T.unlink))
    ts, ids = tools(R.randint(1, 6)); rec("rename_references", [ts, R.choice(ids), "new"], changed(T.rename_references))
    ts, ids = tools(R.randint(1, 6)); rec("place_compare_checks", [ts], changed(B.place_compare_checks))
    ts, ids = tools(R.randint(1, 6)); rec("reads_code", [{"tools": ts}], B.reads_code)
    ts, ids = tools(R.randint(1, 6)); rec("deletable", [ts, ids], S.deletable)
    ts, ids = tools(1); rec("inputs", [ts[0]], T.inputs)
    ts, ids = tools(1); rec("outputs", [ts[0], results(ids).get(ids[0])], T.outputs)
KEYS = sorted({k[1] if isinstance(k, tuple) else k for k in S.HELP}) + ["nope"]
for t in TYPES + ["nope"]:
    rec("defaults", [t], S.defaults); rec("linkable_params", [{"id": "a", "type": t}], T.linkable_params)
    for k in KEYS: rec("help_for", [t, k], S.help_for)

NAMES = ["Top", "Bottom", "A&B", "<x>", 'q"q', "it's", "日本", "", "{Date}", "{Nope}", "a\nb"]
TPL = [X.DEFAULT_TEMPLATE, "<r>{SerialNo}</r>", "<r>{Nope}</r>", "<r>{each job}{JobName}{end}</r>\n", "<r>{each job}x</r>", "<r>",
       "<r a='{Date} {Time}'>\n\t{each job}<j>{JobResult}{JobCount}</j>\n{end}</r>", "<r>\n ab {each job}<j/>{end}</r>", "text", "<r>{JobName}</r>"]
def board():
    return [R.choice(CODES[:14]), R.choice(["PASS", "FAIL", "WARN"]), [{"name": R.choice(NAMES), "verdict": R.choice(["PASS", "FAIL"])}
            for _ in range(R.randint(0, 3))], R.choice(["", "demo", "a<b&c"]), R.choice([1766400000.0, 1.5, 1751299199.9996, 1790000000.25])]
for _ in range(600):
    b = board(); rec("xml_build", b, lambda *a: X.build(*a).decode())
    b = board(); rec("xml_render", [R.choice(TPL)] + b + [R.choice(["PASS", "OK", ""]), R.choice(["FAIL", "NG<", ""])], lambda *a: X.render(*a).decode())
    rec("xml_file_name", [code(), b[4]], X.file_name)

def cycle(codev, n, ops):
    c = BoardCycle(codev, [{"pid": "p%d" % i, "name": "Job %d" % i} for i in range(n)]); log = []
    for op, a, v in ops:
        r = {"begin": lambda: c.begin(), "accept": lambda: c.accept(a, {"verdict": v}, ["x", "", None]), "failed": lambda: c.failed(a),
             "cancel": lambda: c.cancel_capture(), "undo": lambda: c.undo()}[op]()
        log.append([r, c.state_of(a), c.done, c.busy, c.taken, c.can_undo(), c.verdict(), c.summary(), c.label, c.name_of(a), (c.current() or {}).get("pid")])
    return log
for _ in range(600):
    n = R.randint(0, 4)
    ops = [[R.choice(["begin", "begin", "accept", "accept", "accept", "failed", "cancel", "undo"]), "p%d" % R.randint(0, 4), R.choice(["PASS", "PASS", "FAIL"])] for _ in range(R.randint(1, 14))]
    rec("board_cycle", [R.choice(["C1", None, ""]), n, ops], cycle)

def hist(limit, ops):
    h = H.History(limit); log = []; clock = [0.0]; H.time = type("t", (), {"monotonic": staticmethod(lambda: clock[0])})
    for i, (op, label, dt) in enumerate(ops):
        clock[0] += dt; r = None
        if op == "push": h.push(label, i)
        elif op in ("undo", "redo"): r = getattr(h, op)(i)
        elif op == "mute": h.mute(label == "a")
        elif op == "brk": h.break_coalesce()
        else: h.reset()
        log.append([r, h.can_undo(), h.can_redo(), h.undo_label(), h.redo_label()])
    return log
for _ in range(600):
    rec("history", [R.choice([1, 3, 100]), [[R.choice(["push"] * 6 + ["undo", "undo", "redo", "mute", "brk", "reset"]), R.choice("ab"), R.choice([0.25, 0.5, 1.0, 2.0])] for _ in range(R.randint(1, 16))]], hist)
out.close(); print(sum(count.values()), "cases", count)
