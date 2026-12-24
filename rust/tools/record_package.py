"""Records what the Python app does with packages, AVIF pictures, result
pictures, the pre-run check and drafts, for crates/vs-package/tests/agree.rs.

    python tools/record_package.py <Python app's folder> <out folder> [more]

"more" adds what planted bugs showed to be missing (more.jsonl) and leaves the
rest of the recording alone.
Everything is made up here; the Python app's own projects/ is not touched."""
import contextlib
import hashlib
import io
import json
import os
import random
import shutil
import subprocess
import sys
import time
import types
import zipfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO, OUT = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
os.environ["VS_OCR_MODELS"] = os.path.join(HERE, "models", "ocr")
os.environ["VISION_STATION_CACHE"] = os.path.join(OUT, "cache-python")
sys.dont_write_bytecode = True
sys.path.insert(0, REPO)
import cv2
import numpy as np
from vision_station import paths
paths.MODELS = os.path.join(HERE, "models")
from vision_station.core import annotate, atomic, editor_drafts, imio, package, preflight, result_images, vsruntime
from vision_station.core.engine import Project

R = random.Random(1223)
MORE = sys.argv[3:] == ["more"]
if not MORE:
    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(OUT)
at = lambda *p: os.path.join(OUT, *p)
rows = []


def rec(kind, **kw):
    rows.append(dict(kind=kind, **kw))


def said(f, *a):
    """What a call gives, or the fault's kind and words."""
    try:
        return {"ok": f(*a)}
    except Exception as e:
        return {"error": type(e).__name__, "text": str(e)}


def board(seed, w=900, h=640, noise=3):
    r, img = np.random.default_rng(seed), np.full((h, w, 3), (60, 105, 45), np.uint8)
    for _ in range(40):
        x, y = int(r.integers(0, w)), int(r.integers(0, h))
        c = tuple(int(v) for v in r.integers(0, 256, 3))
        cv2.rectangle(img, (x, y), (x + int(r.integers(5, 90)), y + int(r.integers(5, 60))), c, -1)
    cv2.circle(img, (w // 2, h // 2), min(w, h) // 6, (205, 205, 210), -1, cv2.LINE_AA)
    cv2.putText(img, "R15 LOT 24A7", (20, h // 3), 0, 1, (240, 240, 240), 2, cv2.LINE_AA)
    return np.clip(img + r.normal(0, noise, img.shape), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- AVIF
def avif():
    os.makedirs(at("avif"))
    from PIL import Image
    n = 0
    for (w, h), noise, q, info in [((900, 640), 3, 55, {"light_level": 12}), ((641, 479), 8, 55, None), ((320, 200), 0, 90, {"a": "é\"", "b": 1.5}),
                                   ((33, 17), 5, 30, None), ((1, 1), 0, 55, None), ((700, 500), 12, 100, {}), ((400, 300), 3, 0, {"light_level": 0})]:
        img, name = board(n, w, h, noise), "avif/p%d" % n
        cv2.imwrite(at(name + ".png"), img)
        assert imio.imwrite(at(name + ".avif"), img, [imio.AVIF_QUALITY, q], info=info)
        cv2.imwrite(at(name + "_read.png"), imio.imread(at(name + ".avif")))
        cv2.imwrite(at(name + "_grey.png"), imio.imread(at(name + ".avif"), cv2.IMREAD_GRAYSCALE))
        rec("avif", name=name, quality=q, info=info, read=imio.read_info(at(name + ".avif")))
        n += 1
    # as other programs write them
    rgb = Image.fromarray(cv2.cvtColor(board(50, 421, 300), cv2.COLOR_BGR2RGB))
    for sub in ("4:4:4", "4:2:2", "4:2:0", "4:0:0"):
        for rng in ("full", "limited"):
            name = "avif/p%d" % n
            rgb.save(at(name + ".avif"), quality=70, speed=8, subsampling=sub, range=rng)
            cv2.imwrite(at(name + "_read.png"), imio.imread(at(name + ".avif")))
            rec("avif", name=name, read=imio.read_info(at(name + ".avif")), other=sub + " " + rng)
            n += 1
    open(at("avif", "bad.avif"), "wb").write(open(at("avif/p0.avif"), "rb").read()[:700])


def sig(a):
    import zlib
    a = np.ascontiguousarray(a)
    return "%s %08x" % ("x".join(map(str, a.shape)), zlib.crc32(a.tobytes()))


def tree(d):
    out = {}
    for r, _d, fs in os.walk(d):
        for f in fs:
            p = os.path.join(r, f)
            out[os.path.relpath(p, d).replace(os.sep, "/")] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return dict(sorted(out.items()))


def plain(v):
    """Without what differs from one run to the next."""
    return json.loads(json.dumps(v, default=lambda o: o.item() if hasattr(o, "item") else None).replace(OUT, "<OUT>"))


# ---------------------------------------------------------------- applications
def tool(tid, ty, roi, **p):
    return {"id": tid, "type": ty, "params": dict(p, roi=roi)}


FRONT = [tool("locate", "align", [350, 220, 200, 200], min_score=.4), tool("hole", "find_circle", [330, 200, 240, 240]),
         tool("edge", "count_blob", [10, 10, 300, 200], expect_count=99), tool("there", "presence", [340, 210, 220, 220])]
MARKS = [tool("read", "ocr", [5, 170, 330, 70]), tool("code", "code_read", [5, 5, 200, 120], enabled=False)]


def put(path, data=b"x"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def side(folder, spec, picture, more=()):
    atomic_dir = os.path.join(folder, "models")
    os.makedirs(atomic_dir, exist_ok=True)
    atomic.write_json(os.path.join(folder, "project.json"), spec)
    cv2.imwrite(os.path.join(folder, spec.get("reference_image", "reference.png")), picture)
    for name in more:
        put(os.path.join(folder, name), name.encode() * 40)


EXTRA = ["training/there/ok/a.png", "training/there/ng/b.png", "results/results.db", "dataset/x.txt", "removed/old/project.json", "__pycache__/a.pyc",
         "loose.pyc", "half.png.partial", "advanced/good/g1.png", "advanced/model.pt", "advanced/model.vfm", "advanced/notes.json", "good/kept.png",
         "models/a.npz", "é ü/ß.txt", "model.pt", "Z.txt", "a.txt", ".hidden", "deep/results.txt", "deep/training/t.txt"]


def applications():
    pics = [board(60), board(61), board(62)]
    j = at("apps", "chassis")
    names = [("front", "Front top"), ("marks", "Marks é"), ("plain", "")]
    os.makedirs(j)
    atomic.write_json(os.path.join(j, "job.json"), {"name": "Chassis No. 7 / é", "sides": [{"id": i, "name": n} for i, n in names],
                                                    "output": {"folder": "results"}})
    put(os.path.join(j, "results", "log.csv"))
    side(os.path.join(j, "sides", "front"), {"id": "front", "name": "Front top", "tools": FRONT}, pics[0], EXTRA)
    side(os.path.join(j, "sides", "marks"), {"id": "marks", "name": "Marks", "tools": MARKS, "image_source": {"mode": "files", "paths": [at("pics", "a.png"), at("pics")]}}, pics[1])
    side(os.path.join(j, "sides", "plain"), {"id": "plain", "tools": [], "image_source": {"mode": "camera", "camera": "2"}}, pics[2])
    side(at("apps", "panel"), {"id": "led panel", "name": "LED panel", "tools": FRONT, "reference_image": "ref.png"}, pics[0], EXTRA)
    side(at("apps", "bare"), {"tools": MARKS[:1]}, pics[1])
    os.makedirs(at("pics", "sub"))
    for n, p in (("a.png", board(60, noise=5)), ("b.JPG", board(63)), (".x.png", board(64, 300, 200)), ("bad.bmp", None), ("no.txt", None)):
        if p is None:
            put(at("pics", n))
        else:
            open(at("pics", n), "wb").write(cv2.imencode(".jpg" if n.endswith("JPG") else ".png", p)[1].tobytes())


# ---------------------------------------------------------------- packages
def packages():
    applications()
    os.makedirs(at("vsp"))
    for app in ("chassis", "panel", "bare"):
        for training in (False, True):
            for runtime in (True, False):
                name = "%s%s%s" % (app, "_t" if training else "", "" if runtime else "_n")
                m = package.export_package(at("apps", app), at("vsp", name + ".vsp"), training, runtime)
                with zipfile.ZipFile(at("vsp", name + ".vsp")) as z:
                    rec("export", app=app, training=training, runtime=runtime, manifest=m, names=z.namelist())
    # what an import does with good, odd and broken packages
    os.makedirs(at("zips"))
    good = {"app/project.json": b'{"name": "x", "tools": []}', "app/models/a.txt": b"a", "app/b/c.txt": b"bc"}
    n = [0]

    def pack(files, manifest=None, listed=True, say=None):
        p = at("zips", "z%d.vsp" % n[0])
        n[0] += 1
        m = dict({"format": package.FORMAT, "version": 1, "name": "Part A", "jobs": []}, **(manifest or {}))
        if listed is True:
            m["files"] = {k: hashlib.sha256(v).hexdigest() for k, v in files.items() if not k.endswith("/")}
        elif listed:
            m["files"] = listed
        with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as z:
            if say is not False:
                z.writestr("manifest.json", say if say is not None else json.dumps(m))
            for k, v in files.items():
                z.writestr(zipfile.ZipInfo(k), v)
        return p

    sums = {k: hashlib.sha256(v).hexdigest() for k, v in good.items()}
    many = {"app/%d.txt" % i: b"%d" % i for i in range(9)}
    cases = [pack(good, {"name": s}) for s in ("Part A", "part a", "PART-A!", "", "___", "日本 7", "İstanbul", "ΑΣ", "²x", "_a__b_", "con", "a/b\\c", "x" * 90)]
    cases += [pack(good, listed=False), pack(good, listed={}), pack(good, {"version": 0}), pack(good, {"version": "1"}), pack(good, {"version": 2}),
              pack(good, {"version": 1.9}), pack(good, {"version": "2"}), pack(good, {"format": "other"}), pack(good, {"format": None}), pack(good, say="{"),
              pack(good, say=False), pack(good, listed=dict(sums, **{"app/gone.txt": "0"})), pack(dict(good, **{"app/more.txt": b"m"}), listed=sums),
              pack(dict(good, **{"app/b/c.txt": b"other"}), listed=sums), pack(dict(good, **{"other/readme.txt": b"m"}), listed=sums),
              pack(many, listed={"app/%d.txt" % i: "0" for i in range(4, 14)}), pack(many, listed={"app/%d.txt" % i: sums["app/b/c.txt"] for i in range(9)}),
              pack(dict(good, **{"runtime/x.py": b"1", "vsruntime.py": b"2", "app/empty/": b""}))]
    cases += [pack({**good, k: b"evil"}) for k in ("app/../out.txt", "app/../../out.txt", "app//etc/x.txt", "app/a/../ok.txt", "app/a/../../no.txt", "app/.", "app/..",
                                                  "app/./fine.txt", "app/b//two.txt", "../out.txt", "/abs.txt", "app")]
    open(at("zips", "none.vsp"), "wb").write(b"not a zip at all")
    whole = bytearray(open(cases[0], "rb").read())
    spot = bytes(whole).index(b"app/b/c.txt") + len("app/b/c.txt")
    whole[spot] ^= 0x55
    open(at("zips", "crc.vsp"), "wb").write(whole)
    cases += [at("zips", "none.vsp"), at("zips", "crc.vsp"), at("zips", "absent.vsp")]
    root = at("imported")
    os.makedirs(root)
    for p in cases:
        before = set(os.listdir(root))
        q = said(package.import_package, p, root)
        new = sorted(set(os.listdir(root)) - before)
        rec("import", file=os.path.relpath(p, OUT), got=plain(q), tree=tree(os.path.join(root, new[0])) if new and "ok" in q else None)
        load = said(lambda: vsruntime._extract(p) and "unpacked") if os.path.exists(p) else None
        rec("unpack", file=os.path.relpath(p, OUT), got=plain(load))
        for left in new if "error" in q else ():
            shutil.rmtree(os.path.join(root, left))       # what a refused package leaves behind in Python
    shutil.rmtree(root)
    shutil.rmtree(os.environ["VISION_STATION_CACHE"], ignore_errors=True)


# ---------------------------------------------------------------- running one
def answers(r):
    ids = list(r.tools) + ["none"]
    keys = ["score", "status", "message", "text", "shift_x_px", "radius_px", "count", "nothing"]
    shapes = [r.shapes(*a) for a in ((None, False, False), (None, True, True), ("hole", True, False), ("none", True, True))]
    looks = [{}, {"banner": False}, {"labels": False, "only_failures": True}, {"labels": "failed", "search": True}]
    return {"dict": r.to_dict(), "values": [[r.value(t, k) for k in keys] for t in ids], "pose": [r.pose(), r.pose("locate"), r.pose("none")],
            "at": [r.to_reference(10, 20.5), r.to_reference(500, 300, "none")], "shapes": shapes, "failed": r.failed_tools, "passed": r.passed,
            "repr": repr(r), "drawn": None if r.image is None else [sig(r.annotated(**o)) for o in looks]}


def running():
    for n in ("chassis", "panel", "bare"):
        app = vsruntime.load(at("vsp", n + ".vsp"))
        say = {"app": n, "jobs": app.jobs, "name": app.name, "repr": repr(app)}
        for job in [None, "front", "Front top", "LED panel", "led panel", "missing", "it's"]:
            say.setdefault("source", []).append([job, plain(said(app.source, job))])
        rec("application", **say)
        for jid, _name in app.jobs:
            for pic in ("a.png", "b.JPG"):
                r = app.run(at("pics", pic), jid)
                for k in ("images", "records", "input_image"):
                    r.raw.pop(k, None)
                r.raw = plain(r.raw)
                r.tools = {t["tool_id"]: t for t in r.raw["tools"]}
                rec("run", app=n, job=jid, picture=pic, raw=r.raw, answers=plain(answers(r)))
        # everything as taught, pictures written; the banner's time is not compared
        for k, (over, bad_only) in enumerate([({}, False), ({"Front top": at("pics"), "plain": [at("pics", "a.png"), at("pics", "gone.png")], "led panel": at("pics")}, True),
                                              ({"plain": at("pics", ".x.png"), "marks": at("pics", "sub"), "Marks é": None}, False)]):
            save, seen = at("taught"), []
            if n == "chassis" and k == 0:
                over = {"plain": at("pics", "sub")}       # its camera is not asked for here
            res = app.run_taught(over, save_to=save, only_failures=bad_only, on_result=lambda r: seen.append(r.source))
            rec("taught", app=n, over=plain(over), only_failures=bad_only, seen=plain(seen), saved=sorted(os.listdir(save)), verdict=app.verdict(res),
                results=[[r.job_id, plain(r.source), r.verdict, plain(r.error)] for r in res])
            shutil.rmtree(save)
        res = [vsruntime.Result(j, "", {"verdict": v, "tools": []}, None) for j, _n in app.jobs for v in ("PASS", "WARN")]
        rec("verdicts", app=n, got=[app.verdict(res[a:b]) for a in range(len(res) + 1) for b in range(a, len(res) + 1)] + [app.verdict(res[::2])])
    pack, pic = "vsp/panel.vsp", "pics/a.png"
    lines = [[pack, pic], ["vsp/chassis.vsp", pic], ["vsp/chassis.vsp", pic, "--job", "Marks é"], ["apps/bare", "pics/b.JPG", "--job=bare"],
             ["apps/chassis", pic, "--job", "plain", "--save", "saved.jpg"], ["vsp/chassis.vsp", pic, "--job", "nowhere"], [pack, "pics/gone.png"], ["vsp/gone.vsp", pic],
             [pack, "pics/bad.bmp"], ["zips/none.vsp", pic], ["vsp/bare.vsp", pic, "--json"], ["--sav", "saved.jpg", pack, "--", pic], ["--jo=led panel", pack, pic],
             # what argparse says of the options themselves
             [pack, pic, "--save", "nowhere/saved.jpg"], [pack], [], ["-h"], ["--help", "--nothing"], ["--he"], [pack, "--job"], [pack, "--job", "--json", pic], [pack, "--job", "-", pic],
             ["--job", "-1", "--job=", pack], [pack, pic, "--nothing"], [pack, pic, "--nothing=1", "more", "-x"], [pack, "--nothing"], [pack, pic, "more", "again"],
             [pack, pic, "--show=1"], [pack, pic, "--json=it's"], [pack, pic, "--s", "x"], [pack, "--jo"], ["-5", "-.5", "- x", "--y z"], ["--", "-h", "--job", "more"], [pack, "--", "--"]]
    command(lines)


def command(lines):
    for a in lines:
        there = [at(x) if x.startswith(("vsp/", "pics/", "apps/", "zips/")) else x for x in a]
        code = "import sys; sys.argv[0] = 'vision-run'; from vision_station.core import vsruntime; sys.exit(vsruntime.main())"
        p = subprocess.run([sys.executable, "-c", code] + there, cwd=OUT, capture_output=True, text=True,
                           env=dict(os.environ, PYTHONPATH=REPO, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", COLUMNS="80"))
        fault = "\n".join(x for x in p.stderr.split("\n") if "[W:onnxruntime" not in x).strip("\n")
        rec("command", args=a, code=p.returncode, out=p.stdout, fault=fault if p.returncode == 2 else plain(fault.split("\n")[-1]), saved=os.path.exists(at("saved.jpg")))
        if os.path.exists(at("saved.jpg")):
            os.remove(at("saved.jpg"))


def more():
    """An application without jobs; arguments with a dash and a space."""
    shutil.rmtree(at("apps", "empty"), ignore_errors=True)
    os.makedirs(at("apps", "empty"))
    with open(at("apps", "empty", "job.json"), "w") as f:
        json.dump({"name": "Nothing yet", "sides": []}, f)
    app = said(vsruntime.load, at("apps", "empty"))
    if "ok" in app:
        a = app["ok"]
        other = vsruntime.Result("gone", "", {"verdict": "PASS", "tools": []}, None)
        app = {"jobs": a.jobs, "verdicts": [a.verdict([]), a.verdict([other]), a.verdict(a.run_taught({}))]}
    rec("empty", got=plain(app))
    pic = "pics/a.png"
    command([["- x", pic], ["--y z", pic], ["vsp/panel.vsp", "- x"], ["--job x", "vsp/panel.vsp", pic], ["-j x", pic], ["--job=a b", "vsp/panel.vsp", pic], ["apps/empty", pic]])


# ---------------------------------------------------------------- result pictures
def writer():
    img = cv2.imread(at("pics", "a.png"))
    raws = [r["raw"] for r in rows if r["kind"] == "run"]
    os.makedirs(at("written"))
    for k in range(60):
        cfg = {"folder": at("written"), "format": R.choice(["png", "jpg", "jpg", "avif", "gif", None])}
        for key, vals in (("clean_good", (True, False)), ("marked_good", (True, False)), ("marked_ng", (True, False)), ("annotated", (True, False)), ("original", (True, False)),
                          ("labels", (True, False, "failed")), ("banner", (True, False)), ("quality", (40, 85, "70", 97.6)), ("subfolder", ("FIC1", "")), ("code", ("FIC1", "a/b"))):
            if R.random() < .4:
                cfg[key] = R.choice(vals)
        look = {"ok_colour": R.choice([None, "#00ff00", "#abc", "red"]), "ng_colour": R.choice([None, "#00FF00", "#102030"]), "line_scale": R.choice([None, 2, "0.5", 9])}
        annotate.set_look(look["ok_colour"], look["ng_colour"], look["line_scale"])
        light, raw = R.choice([None, {"light_level": R.randint(0, 255)}]), R.choice(raws)
        imio.light_info = lambda: light
        when = 1766400000.0 + R.randint(0, 10 ** 8) / 1000
        made = said(result_images.write, cfg, img, raw, "Top é/1", when)
        files = []
        os.makedirs(at("writer"), exist_ok=True)
        for p in made.get("ok", []):
            data = open(p, "rb").read()
            if p.endswith("avif"):
                cv2.imwrite(at("writer", "%d_%d.png" % (k, len(files))), imio.imread(p))
            files.append([os.path.relpath(p, OUT), None if p.endswith("avif") else hashlib.sha256(data).hexdigest(), sig(imio.imread(p)) if not p.endswith("avif") else None,
                          imio.read_info(p)])
        rec("write", k=k, cfg=plain(cfg), look=look, light=light, raw=raw, when=when, files=files, got=plain(made))
        shutil.rmtree(at("written"))
    annotate.set_look(None, None, None)
    # the queue: nine results while the disk stands still, then an undo
    import threading
    for depth, more in ((6, 9), (2, 5), (3, 2)):
        go, held = threading.Event(), threading.Event()

        def light():
            held.set()
            go.wait()
        imio.light_info = light
        w, told = result_images.ResultImageWriter(depth), []
        w.on_written.append(lambda p: told.append(len(p)))
        w.configure({"folder": at("written"), "format": "jpg", "clean_good": False, "annotated": False, "original": True})
        small = img[:40, :40]
        gave = [w.submit(small, {"verdict": "PASS", "tools": []}, "j0")]
        held.wait()
        for i in range(1, more + 1):
            gave.append(w.submit(small, {"verdict": "PASS", "tools": []}, "j%d" % i))
        last = [os.path.basename(p) for p in w.last_submitted]
        none = [w.submit(None, {"verdict": "PASS"}, "x"), w.submit(small, {"verdict": "PASS"}, "x", {}), w.submit(small, {"verdict": "PASS"}, "x", dict(w.cfg, which="fail"))]
        go.set()
        w.discard([gave[-1]])
        end = time.time() + 10
        while time.time() < end and (not w._q.empty() or os.path.exists(gave[-1]) or w.written + w.dropped < more + 1):
            time.sleep(.02)
        left = sorted(f.split("_")[2] for _r, _d, fs in os.walk(at("written")) for f in fs)
        rec("queue", depth=depth, more=more, dropped=w.dropped, written=w.written, left=left, told=len(told), last=len(last), none=none)
        shutil.rmtree(at("written"))


# ---------------------------------------------------------------- drafts
def drafts():
    good = {"name": "A é", "tools": [tool("a", "ocr", [1, 2, 30, 40])], "n": 1, "f": 2.0}
    changed = dict(good, n=2)
    odd = [("changed", changed), ("the same", good), ("the same numbers", dict(good, n=1.0, f=2)), ("true for one", dict(good, n=True)), ("tools gone", {"name": "b"}),
           ("tools not a list", dict(good, tools={"a": 1})), ("unknown check", dict(good, tools=[{"id": "x", "type": "nothing"}])), ("no type", dict(good, tools=[{"id": "x"}])),
           ("check not a dict", dict(good, tools=[5])), ("params null", dict(good, tools=[{"id": "x", "type": "ocr", "params": None}])), ("no checks", dict(good, tools=[])),
           ("other order", dict(reversed(list(good.items())))), ("bad region", dict(good, tools=[{"id": "x", "type": "ocr", "params": {"roi": "abc"}}]))]
    # done to the draft's file or the job after it was written
    after = [None, "recipe", "picture time", "picture size", "picture gone", "text", "list", "pid", "no note", "note null", "note number", "no spec", "spec list", "gone"]
    n = 0
    for refs in ("reference.png", "other.png", "none.png", None):
        for what, spec in odd:
            for then in after if what == "changed" else [None]:
                root = at("drafts", "d%d" % n)
                n += 1
                folder = os.path.join(root, "job")
                saved = dict(good) if refs == "reference.png" else dict(good, reference_image=refs)
                spec2 = dict(spec) if refs == "reference.png" else dict(spec, reference_image=refs)
                if refs is None:
                    spec2 = dict(spec)
                    saved = dict(good)
                    saved["reference_image"] = "reference.png"
                    spec2["reference_image"] = "reference.png"
                os.makedirs(folder)
                atomic.write_json(os.path.join(folder, "project.json"), saved)
                for name in ("reference.png", "other.png"):
                    put(os.path.join(folder, name), b"abc")
                    os.utime(os.path.join(folder, name), ns=(1766400000123456789, 1766400000123456789))
                p = types.SimpleNamespace(path=os.path.join(folder, "project.json"), folder=folder, spec=spec2)
                editor_drafts.write(root, "job/é %d" % n, p, note="note é")
                f = editor_drafts.path(root, "job/é %d" % n)
                text = f.read_text(encoding="utf-8")
                d = json.loads(text)
                ref = os.path.join(folder, saved.get("reference_image", "reference.png"))
                if then == "recipe":
                    atomic.write_json(os.path.join(folder, "project.json"), dict(saved, x=1))
                elif then == "picture time" and os.path.exists(ref):
                    os.utime(ref, ns=(5, 1766400000123456788))
                elif then == "picture size" and os.path.exists(ref):
                    put(ref, b"abcd")
                    os.utime(ref, ns=(1766400000123456789, 1766400000123456789))
                elif then == "picture gone" and os.path.exists(ref):
                    os.remove(ref)
                elif then == "text":
                    f.write_text("{half")
                elif then == "list":
                    f.write_text("[1]")
                elif then == "gone":
                    editor_drafts.clear(root, "job/é %d" % n)
                    editor_drafts.clear(root, "job/é %d" % n)
                elif then:
                    d.update({"pid": {"pid": "x"}, "note null": {"note": None}, "note number": {"note": 5}, "spec list": {"spec": [1]}}.get(then, {}))
                    d.pop({"no note": "note", "no spec": "spec"}.get(then, "-"), None)
                    f.write_text(json.dumps(d))
                q = types.SimpleNamespace(path=p.path, folder=folder, spec=saved, build_tools=lambda s, fo=folder: Project.build_tools(types.SimpleNamespace(folder=fo), s))
                got = editor_drafts.read(root, "job/é %d" % n, q)
                rec("draft", root="drafts/d%d" % (n - 1), pid="job/é %d" % n, spec=spec2, saved=saved, name=f.name, text=text, then=then, what=what, got=got)


# ---------------------------------------------------------------- the check before a run
def checks():
    """What Python says of many PCs. Its rows for text engines that are not
    ported are taken out; the packaged program's words, as ours is one."""
    from vision_station.core import part_finder
    from vision_station.tools import deep_surface, text
    paths.FROZEN = True
    preflight.platform = types.SimpleNamespace(system=lambda: "Windows", release=lambda: "11")
    preflight.tesseract_binary = lambda: (None, None)
    text._engine = lambda: {"name": None}
    every = [c for c in preflight.CHECKS if c[0] not in ("PaddleOCR", "EasyOCR", "pytesseract", "pytest")]
    readers = [{"engine": "onnx", "device": d, "models": m, "error": e} for d, m, e in (
        ("CPU", ("det_small.onnx", "rec_small.onnx"), None), ("GPU", ("det_medium.onnx", "rec_medium.onnx"), None),
        ("CPU", ("det_server.onnx", "rec_mobile.onnx"), "GPU: RuntimeError: no memory left"))]
    readers += [{"engine": None, "device": "CPU", "models": (), "error": None}, {"engine": None, "device": "CPU", "models": (), "error": "RuntimeError: broken"}]
    for k in range(80):
        preflight.CHECKS = [c for c in every if R.random() < .8] or every[:1]
        there = {m: R.random() < (.97 if need else .6) or k % 8 == 0 for _n, m, _w, need in every}
        reader, gpu = R.choice(readers), R.choice([[], ["DmlExecutionProvider"], ["CUDAExecutionProvider", "DmlExecutionProvider"]])
        reasons = R.choice([{}, {}, {"paddle": "not installed"}, {"a": "x: y", "PP-OCR": "é"}])
        deep, parts = R.random() < .5, R.random() < .5 or k % 8 == 0
        preflight._present, preflight.text_reader, preflight.gpu_runtime = there.get, lambda: reader, lambda: gpu
        preflight.ocr_fallback_reasons = lambda: reasons
        deep_surface.available, part_finder.available = lambda: deep, lambda: parts
        said_ = io.StringIO()
        with contextlib.redirect_stdout(said_):
            code = preflight.main()
        rec("preflight", rows=preflight.check(), reader=reader, gpu=gpu, reasons=list(reasons.items()), deep=deep, parts=parts, folder=str(paths.ROOT),
            engine=preflight.ocr_engine(), missing=preflight.missing_required(), summary=preflight.summary_lines(), report=said_.getvalue(), code=code)


PARTS = [("avif", avif), ("packages", packages), ("running", running), ("writer", writer), ("drafts", drafts), ("checks", checks)]
if __name__ == "__main__":
    for name, f in [("more", more)] if MORE else PARTS:
        f()
        print(name, len(rows), "so far", flush=True)
    with open(at("more.jsonl" if MORE else "package.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
