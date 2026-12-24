"""Records what Vision Station's main window does apart from drawing itself, for
crates/vs-station/tests/agree.rs.

    .check/qt/bin/python tools/record_station.py <Python app's folder> <out folder> small|edit|jobs|run|more|ai [seed] [how many]

small: single functions and the settings. The others drive the real window
offscreen - its camera, light controller, scanner and line client are made
here - and write down after every step what it said, asked, shows and wrote."""
import json
import os
import random
import shutil
import sys

os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["VS_ENGINE"] = "thread"
os.environ["VS_INSPECT_QUICK"] = "0"
sys.path.insert(0, os.path.abspath(sys.argv[1]))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT, PART = os.path.abspath(sys.argv[2]), sys.argv[3]
SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 1223
MANY = int(sys.argv[5]) if len(sys.argv) > 5 else 0
os.makedirs(OUT, exist_ok=True)
R = random.Random(SEED)
if PART == "ai":             # the stand-in networks made by tools/record_parts.py
    CHECK = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".check", "parts", "pieces", "home")
    os.environ.update(VS_PART_MODEL=os.path.join(CHECK, "models", "parts", "parts_general.onnx"), VS_BACKBONE=os.path.join(CHECK, "backbone.onnx"),
                      VS_OCR_MODELS=os.path.join(CHECK, "models", "ocr"), VS_DEVICE="CPU")
rows = []


def put(kind, **k):
    rows.append(dict(kind=kind, **k))


def small():
    import cv2
    import numpy as np
    from vision_station.core import barcode, schema, xml_report
    from vision_station.hardware import light
    from vision_station.hardware.camera import CameraSettings
    from vision_station.ui import main_window as V, open_project as O, settings_dialog as D, simple_view as S
    clone = lambda v: json.loads(json.dumps(v))

    # ------------------------------------------------ words
    for v in [0, .4, .5, 1.5, 2.5, 99.5, 999.4, 999.5, 1000, 1050, 1250.0, 35866, None] + [R.uniform(0, 4000) for _ in range(60)]:
        put("fmt_ms", ms=v, out=V.fmt_ms(v))
    TYPES = sorted(schema.LABELS)

    def tool(n):
        ty = R.choice(TYPES + ["ocv", "presence", "measure_length", "no_such"])
        name = R.choice(["%s_%d" % (ty, n), "%s_%d" % (ty, n), "lot_code%d" % n, "inductor_%02d" % n, "part 7", "ä_ß%d" % n, "%s_x" % ty, "%d" % (n + 10), "_%d" % n, "a_%s_%d" % (ty, n)])
        p = {}
        if R.random() < .8:
            p["roi"] = [R.randint(-9, 200), R.randint(0, 200), R.randint(1, 90), R.randint(1, 90)]
        if R.random() < .3:
            p["angle"] = R.choice([0, 0.0, 12.5, -30, R.uniform(-90, 90)])
        if R.random() < .2:
            p.update(shape=R.choice(["polygon", "ellipse", "rect"]), points=[[R.uniform(0, 200), R.randint(0, 200)] for _ in range(R.randint(3, 6))])
        if R.random() < .2:
            p["template_roi"] = [R.randint(0, 99), R.randint(0, 99), R.randint(1, 30), R.randint(1, 30)]
        if R.random() < .3:
            p["group"] = R.choice(["inductor", "", "ic", 5])
        if R.random() < .5:
            p[R.choice(["min_score", "expect_text", "enabled", "x"])] = R.choice([.5, 1, 1.0, "A", None, True])
        return {"id": name, "type": ty, "params": p}

    def recipe():
        t = [tool(n) for n in range(R.randint(0, 6))]
        seen = set()
        return {"name": "x", "tools": [x for x in t if not (x["id"] in seen or seen.add(x["id"]))]}
    MSG = ["match 0.07 below 0.65", "Score 12 ABOVE 3.5.", "", "  size 3.2 below .5 ", "below 3", "no OCR engine installed", "inference runtime: boom {x}", "Model file not found: a/b.onnx",
           "read 'AB' does not match /^X/", "read 'it's' does not match /a/b/ or", "found 3 of 4", "élan 1 above 1", "No region", "camera delivered no image", "two\nlines below 3", "NEED two edges, sorry"]

    def result(tools):
        out = []
        for t in tools + ([{"id": "gone_1", "type": "ocv"}] if R.random() < .3 else []):
            d = {"tool_id": t["id"], "type": t["type"], "status": R.choice(["pass", "fail", "error", "fail"]), "message": R.choice(MSG)}
            if R.random() < .6:
                d["score"] = R.choice([0.0, .5, R.random()])
            if t["type"] == "align" and R.random() < .8 or R.random() < .1:
                a, s = R.choice([0, 0, .0005, .01, .2]), R.choice([1, 1, 1.0005, 1.02])
                d["values"] = {"matrix": R.choice([[], [[s * np.cos(a), -s * np.sin(a), R.choice([0, .3, 9.5])], [s * np.sin(a), s * np.cos(a), R.choice([0, -.6, .4])]]])}
            out.append(d)
        return clone({"verdict": "PASS" if all(d["status"] == "pass" for d in out) else "FAIL", "tools": out})
    for _ in range(500):
        spec = recipe()
        t = spec["tools"]
        r = result(t)
        rr = [("Job",) + x for x in S.reason_rows(r, t)]
        put("result", tools=t, result=r, friendly=[S.friendly_message(x) for x in r["tools"]], rows=rr, sorted=sorted(rr, key=V._lowest_first), failed=S.failed_names(r, t),
            reasons=S.reasons(r, t), spaces=[[k, v] for k, v in V.spaces_for(r).items()], moved=V.fixture_moved(r), names=[[S.display_name(x), S.short_name(x), S.kind_of(x)] for x in t])
        # a change
        new = clone(spec)
        n = new["tools"]
        for _ in range(R.choice([0, 1, 1, 1, 2])):
            how = R.randrange(9)
            if how == 0:
                n.insert(R.randint(0, len(n)), dict(tool(50), id="new_%d" % len(n)))
            elif how == 1 and n:
                n.pop(R.randrange(len(n)))
            elif how == 2:
                R.shuffle(n)
            elif how == 3 and n:
                R.choice(n)["id"] = "other"
            elif how in (4, 5, 6) and n:
                p = R.choice(n)["params"]
                for k in R.sample(["roi", "angle", "points", "shape", "x", "min_score"], R.randint(1, 2)) if how < 6 else ["angle", "points"]:
                    p[k] = R.choice([1, 1.0, None, [1, 2, 3, 4], "polygon", 0])
            elif how == 7:
                new["other"] = 1
            elif n:
                p = R.choice(n)["params"]
                for k, v in list(p.items()):       # the same values, written otherwise
                    if isinstance(v, int) and not isinstance(v, bool):
                        p[k] = float(v)
        put("change", old=spec, new=new, out=V.QuickBuild._describe_change(spec, new), same=spec == new)
        # groups, names
        put("groups", tools=t, names=[V.group_name(x) for x in t], members=[[y["id"] for y in V.group_members(x, t)] for x in t])
        # regions
        if t:
            x, kind = clone(t[0]), R.choice(["rect", "ellipse", "polygon"])
            box = [R.uniform(-5, 99) for _ in range(2)] + [R.uniform(1, 60) for _ in range(2)]
            geom = {"points": [[R.uniform(-5, 200), R.uniform(0, 200)] for _ in range(R.randint(3, 6))]} if kind == "polygon" else {"roi": box, "angle": R.choice([0.0, 33.25, -7.5])}
            before = clone(x)
            V.apply_drawn_region(x, kind, geom)
            put("drawn", tool=before, shape=kind, geom=geom, out=x)
            a = R.choice([0, .0004, .001, .02, -.3, 1.2])
            M = [[float(np.cos(a)), float(-np.sin(a)), R.uniform(-40, 40)], [float(np.sin(a)), float(np.cos(a)), R.choice([0.0, .5, R.uniform(-40, 40)])]]
            moved = clone(t)
            V.move_regions(moved, M)
            put("moved", tools=t, matrix=M, out=moved)
    put("tags", out=[[n, c, V.tags_only_failures(n, c)] for n in (0, 12, 13, 40) for c in ({}, {"ok_tags": True}, {"ok_tags": False})])
    # which records show the regions
    g = np.random.default_rng(3)
    A = g.integers(0, 256, (70, 95, 3), dtype=np.uint8)
    B, C = A.copy(), A.copy()
    B[29, 31, 1] ^= 1
    C[1, 1] = 0
    pics = {"a": A, "copy": A.copy(), "grid": B, "off": C, "cut": A[:60], None: None}
    for k, p in pics.items():
        if p is not None:
            cv2.imwrite(os.path.join(OUT, "same_%s.png" % k), p)
    for x in pics:
        for y in pics:
            put("same_picture", a=x, b=y, out=V.same_picture(pics[x], pics[y]))
            for res in (None, {"tools": [{"tool_id": "f", "type": "align", "values": {"matrix": [[1, 0, 3], [0, 1, 0]]}}]}):
                for rec in ("Reference", "Current.InputImage", "LastRun.InputImage", "LastRun.OutputImage", "mask"):
                    put("fit", record=rec, a=x, b=y, result=res, out=bool(V.regions_fit(rec, pics[x], pics[y], res)))

    # ------------------------------------------------ settings
    class Store(dict):
        def value(self, k, d=None):
            return self[k] if self.get(k) is not None else d

        def setValue(self, k, v):
            self[k] = clone(v)

        def sync(self):
            pass
    NUM = lambda lo, hi: R.choice([R.randint(lo, hi), round(R.uniform(lo, hi), 2)])
    kept = lambda st: {k: (json.loads(v) if isinstance(v, str) and v[:1] == "{" else v) for k, v in st.items()}
    show = lambda s: None if s is None else s.to_dict()
    win = lambda st: type("W", (), {"_settings": lambda self: st, "ADVANCED_KEY": V.QuickBuild.ADVANCED_KEY})()
    maybe = lambda st, k, *v: R.random() < .6 and st.update({k: R.choice(v)})
    for i in range(700):
        st, n = Store(), R.randint(0, 2)
        cam = {"exposure_ms": NUM(1, 90), "gain_db": NUM(0, 20), "auto_exposure": R.random() < .5, "auto_white_balance": R.random() < .5, "address": R.choice(["", "10.0.0.7", " 10.0.0.8 "]),
               "rotation": R.choice([0, 90, 12.5]), "balance_red": NUM(0, 3), "unknown": 1}
        maybe(st, "camera%d/settings" % n, json.dumps(cam), json.dumps({k: cam[k] for k in list(cam)[:3]}), "{broken", "", "[1]")
        maybe(st, "camera%d/exposure_ms" % n, 12.5, "8.0", "x", 7)
        maybe(st, "camera%d/gain" % n, 3.5, "2", "y")
        maybe(st, "camera%d/auto_exposure" % n, True, "true", "false", False, "True", 1)
        maybe(st, "results/saving", json.dumps({"folder": "/r", "format": "png", "quality": 97}), json.dumps({"folder": "", "format_v": 2, "ok_tags": True, "line_scale": 2.0}), "{", "", json.dumps({"format_v": None}))
        maybe(st, "barcode/settings", json.dumps({"enabled": True, "mode": "auto", "one_job_at_a_time": False}), json.dumps({"enabled": 1, "prefix": "FIC", "length": 11}), "nope", json.dumps({"auto_run": False, "folder": "/old"}))
        maybe(st, "xml/settings", json.dumps({"enabled": True, "keep_days": 10}), json.dumps({"keep_days": 400, "pickup_folder": "/p"}), json.dumps({"keep_days": None}), "[")
        maybe(st, "light/settings", json.dumps({"enabled": True, "port": "COM3", "brightness": [1, 2, 3, 4]}), json.dumps({"job_levels": {"a/b": 7}}), "{{")
        maybe(st, "theme", "dark", "light", "", "system")
        maybe(st, "vivid_pictures", True, False, "false", "true", "0", 0, "No")
        maybe(st, "advanced_training/use", True, False, "true", "1", "0", "False", 1)
        maybe(st, "advanced_training/model", "small", "medium", "26-large", "xlarge", "tiny", "", "26-small", "nano")

        def get(f):
            try:
                return f()
            except Exception as e:
                return {"stops": type(e).__name__}
        before = clone(st)
        out = {"camera": get(lambda: show(D.load_camera_settings(st, n))), "results": get(lambda: D.load_result_settings(st)), "barcode": get(lambda: barcode.load(st)), "xml": get(lambda: xml_report.load(st)),
               "light": get(lambda: light.load(st)), "theme": str(st.value("theme", "system") or "system"), "vivid": V.QuickBuild.vivid_pictures(win(st)),
               "advanced": V.QuickBuild.advanced_training_on(win(st)), "size": V.QuickBuild.advanced_model_size(win(st))}
        put("settings", kept=before, index=n, out=out)
        # written
        st, what = Store(), {}
        what["camera"] = CameraSettings.from_dict(cam)
        D.save_camera_settings(st, n, what["camera"])
        for name, mod in (("barcode", barcode), ("xml", xml_report), ("light", light)):
            d = {k: R.choice([v, not v] if isinstance(v, bool) else [v]) for k, v in mod.DEFAULTS.items() if R.random() < .5}
            if name == "xml" and R.random() < .6:
                d["keep_days"] = R.choice([5, 90, 91, "120", None, 0])
            what[name] = clone(d)
            mod.save(st, d)
        what["results"] = {"folder": "/x", "format": "jpg"}
        D.save_result_settings(st, what["results"])
        put("saved", index=n, given=dict(what, camera=what["camera"].to_dict()), kept=kept(st))
    for pw in ("", "a", "Prüfer 1", "x" * 90):
        h = V._hash_password(pw, "00ff10ab00ff10ab")
        put("password", password=pw, salt="00ff10ab00ff10ab", hash=h, ok=[[x, s, V._check_password(x, s)] for x in ("", pw, "b") for s in (h, h[:-1], "nothing", "$", "ab$" + h.split("$")[1])])
    # projects opened from elsewhere
    tree = os.path.join(OUT, "recent")
    shutil.rmtree(tree, ignore_errors=True)
    names = ["p%d" % i for i in range(14)]
    for i, n in enumerate(names):
        os.makedirs(os.path.join(tree, n))
        text = [{"name": "Name %d" % i}, {"name": ""}, None, "{", {"x": 1}][i % 5]
        if text is not None:
            with open(os.path.join(tree, n, "job.json" if i % 2 else "project.json"), "w") as f:
                f.write(text if isinstance(text, str) else json.dumps(text))
    st, seen = Store(), []
    for _ in range(40):
        p = os.path.join(tree, R.choice(names))
        q = R.choice([p, p, os.path.join(p, "..", os.path.basename(p)), p + os.sep])
        O.remember(st, q)
        seen.append([os.path.relpath(q, tree) if ".." not in q else q[len(tree) + 1:], [os.path.relpath(x, tree) for x in O.recent(st)], [os.path.relpath(x, tree) for x in st[O.RECENT_KEY]]])
    put("recent", steps=seen, projects=[[n, O.is_project(os.path.join(tree, n)), O.project_name(os.path.join(tree, n))] for n in names + ["gone"]])
    sources(clone)


# ---------------------------------------------------------------- where pictures come from
def picture(n, w=64, h=48):
    """A picture told apart by its number: both languages make the same."""
    import numpy as np
    y, x = np.mgrid[0:h, 0:w]
    return np.stack([(x * 3 + n * 40) % 256, (y * 5 + n * 7) % 256, (x + y + n * 11) % 256], -1).astype(np.uint8)


class PlainCamera:
    """Gives its pictures one after another; `plan`: None is a frame missed."""
    fresh_frames, model = 3, "Fake"

    def __init__(self, plan):
        self.plan, self.backend, self.last_error, self.alive, self.stops, self.asked = list(plan), "fake", None, True, 0, []

    def is_alive(self):
        return self.alive

    def stop(self):
        self.stops += 1
        self.alive = False

    def frame_after(self, *a, **k):
        raise AssertionError("not asked in this way")

    def frame_at_exposure(self, ms, settle=3, timeout_s=6.0, gain=None):
        self.asked.append([ms, settle, gain])
        n = self.plan.pop(0) if self.plan else None
        if n == "dies":
            self.alive, self.last_error = False, "unplugged"
            return None
        if n is None:
            self.last_error = "no frame came"
            return None
        self.last_error = None
        return picture(n)


def sources(clone):
    import cv2
    import types
    from vision_station.ui import main_window as V
    V.WRITE_WAIT_S = .4
    V.take_image.__defaults__ = (.4, None)
    top = os.path.join(OUT, "sources")
    shutil.rmtree(top, ignore_errors=True)
    os.makedirs(top)
    which = lambda m: None if m is None else [int(m[0, 0, 0]), int(m[0, 0, 1]), list(m.shape)]
    for i in range(260):
        ini = R.choice([{}, {"mode": "reference", "camera": 2}, {"mode": "files", "paths": []}, {"mode": "files", "paths": ["a.png", "/b.png"], "folder": "x", "mono": "G"}, {"mode": "folder", "folder": ""},
                        {"mode": "folder", "folder": "f", "consume": True, "camera_feed": True, "camera": 3}, {"mode": "folder", "folder": "f", "camera_feed": True, "camera": None}, {"mode": "camera", "camera": 1, "mono": ""},
                        {"mode": "camera", "colour": {"low": [1, 2, 3], "high": [200, 210, 220], "saturation": 1.5}}, {"mode": "camera", "colour": {"x": 1}}, {"mode": "elsewhere", "folder": "f", "consume": 1}])
        s = V.ImageSource.from_spec(types.SimpleNamespace(spec={}, reference=None), clone(ini))
        s.base = "/no/where"
        put("source_spec", spec=ini, out=s.to_spec(), says=s.describe(), camera=s.uses_camera(), fed=s.fed_by_camera(), waiting=s.waiting(), problem=s.location_problem())
    for i in range(170):
        base = os.path.join(top, "s%03d" % i)
        os.makedirs(os.path.join(base, "f"))
        spec = {}
        if R.random() < .4:
            spec["camera_exposure_ms"] = R.choice([5, 7.5, 0, None])
        if R.random() < .3:
            spec["camera_gain"] = R.choice([0, 2, 3.5])
        ref = R.choice([None, 9, 9])
        p = types.SimpleNamespace(spec=spec, reference=None if ref is None else picture(ref))
        s = V.ImageSource(p)
        s.base = base
        s.reference_ok = R.random() < .85
        cams, plans, steps, t, n = [], [], [], 1e9, 0

        def factory(index):
            if R.random() < .15:
                plans.append("refuses")
                raise RuntimeError("held by another program")
            plans.append([R.choice([1, 2, 3, 4, 5, None, "dies"]) for _ in range(3)])
            cams.append(PlainCamera(plans[-1]))
            return cams[-1]
        if R.random() < .9:
            s.camera_factory = factory
        for _ in range(R.randint(4, 12)):
            how = R.choice(["use", "write", "write", "grab", "grab", "grab", "grab", "delete"])
            step = {"do": how}
            if how == "use":
                step["mode"] = m = R.choice(["reference", "files", "folder", "folder", "job", "job", "fed", "camera", "camera"])
                if m == "reference":
                    s.use_reference()
                elif m == "files":
                    step["files"] = R.sample(["f/1.png", "f/2.jpg", "f/3.PNG", "no.png", "f/bad.png"], R.randint(0, 3))
                    s.use_files(step["files"])
                elif m == "camera":
                    s.use_camera(None, R.randint(0, 2))
                    step["number"] = s.camera_index
                else:
                    step["folder"] = R.choice(["f", "f", "f", "gone", os.path.join(base, "f")])
                    s.use_folder(step["folder"], consume=m != "folder", camera_feed=m == "fed" or R.random() < .1, camera=R.choice([None, 1]))
                    step.update(consume=s.consume, feed=s.camera_feed, camera=s.camera_index)
                    step["folder"] = "." if step["folder"] == os.path.join(base, "f") else step["folder"]
            elif how == "write":
                step["name"] = nm = R.choice(["1.png", "2.jpg", "3.PNG", "%02d.bmp" % n, "%02d.png" % (90 - n), "bad.png", "note.txt"])
                n, t = n + 1, t + R.choice([1, 1, -5, 0])
                step["n"], step["time"] = n, t
                f = os.path.join(base, "f", nm)
                if nm in ("bad.png", "note.txt"):
                    with open(f, "w") as h:
                        h.write("not a picture")
                else:
                    ok, b = cv2.imencode(nm[-4:].lower() if nm[-3:] != "jpg" else ".png", picture(n))
                    b.tofile(f)              # a PNG named .jpg: the same pixels everywhere
                os.utime(f, (t, t))
            elif how == "delete":
                fs = sorted(os.listdir(os.path.join(base, "f")))
                if not fs:
                    continue
                step["name"] = R.choice(fs)
                os.remove(os.path.join(base, "f", step["name"]))
            else:
                m = s.grab()
                step.update(got=which(m), error=s.last_error, now=which(s.current),
                            path=None if s.current_path is None else (os.path.basename(s.current_path) if not s.fed_by_camera() else "camera"))
            step.update(says=s.describe(), index=s.index, waiting=s.waiting(), left=sorted(os.listdir(os.path.join(base, "f"))), problem=s.location_problem())
            steps.append(json.loads(json.dumps(step).replace(base, "<base>")))
        put("source", n=i, spec=spec, reference=ref, reference_ok=s.reference_ok, cameras=s.camera_factory is not None, plans=plans, steps=steps, stops=[c.stops for c in cams], asked=[c.asked for c in cams])
        shutil.rmtree(base)


if __name__ == "__main__":
    from PySide6.QtWidgets import QApplication
    app = QApplication([])
    if PART == "small":
        small()
    else:
        import station_sessions
        station_sessions.record(PART, OUT, R, MANY, put)
    with open(os.path.join(OUT, PART + ".jsonl"), "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(PART, len(rows), "rows")
    sys.stdout.flush()
    os._exit(0)          # Qt would end with an abort: threads of closed windows
