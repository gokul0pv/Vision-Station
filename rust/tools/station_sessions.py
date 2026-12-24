"""Whole sessions of Vision Station's real window, offscreen, for
crates/vs-station/tests/sessions.rs. Started by record_station.py.

Every session begins with a folder of projects made here ("start", kept beside
the recording, so that Rust begins with the same files), goes through steps
chosen with a fixed seed, and writes down after every step what was asked,
said, shown and written. Camera, light controller and scanner are made here;
in every text the session's own folder is written <base>."""
import json
import os
import shutil
import socket
import sys
import threading
import time
import zlib

import cv2
import numpy as np

PICS = 14
SCENES = []          # the ai part: boards on which its networks find parts and text


def picture(k):
    """A little board: two squares, three dots and an edge. k moves and spoils it."""
    r = np.random.RandomState(500 + k)
    if SCENES:
        m = np.roll(SCENES[k % len(SCENES)], (k % 3, k % 4), (0, 1)).astype(int)
        return np.clip(m + r.randint(-3, 4, m.shape), 0, 255).astype(np.uint8)
    m = np.full((150, 200, 3), 205, np.uint8)
    dx, dy = [(0, 0), (0, 0), (2, 1), (-3, 2), (0, 0), (4, -3), (0, 0), (1, 1), (0, 0), (-2, -2), (0, 0), (3, 0), (0, 2), (0, 0)][k]
    cv2.rectangle(m, (30 + dx, 30 + dy), (80 + dx, 70 + dy), (40, 40, 45), -1)
    if k not in (4, 9):
        cv2.rectangle(m, (120 + dx, 30 + dy), (150 + dx, 60 + dy), (30, 60, 200), -1)
    for i in range(3):
        if (k, i) not in ((6, 1), (9, 2)):
            cv2.circle(m, (50 + 40 * i + dx, 110 + dy), 9, (60, 60, 60), -1)
    noise = r.randint(-3, 4, m.shape)
    return np.clip(m.astype(int) + noise, 0, 255).astype(np.uint8)


LINE = ("run", "more", "ai")        # taken by cameras and from folders
CHECKS = [("presence", dict(roi=[115, 25, 40, 40])), ("count_blob", dict(roi=[35, 95, 110, 32])), ("measure_length", dict(roi=[20, 40, 75, 16])),
          ("sharpness", dict(roi=[20, 20, 80, 60])), ("color_match", dict(roi=[125, 35, 20, 20])), ("histogram", dict(roi=[30, 30, 40, 30])),
          ("caliper", dict(roi=[15, 40, 40, 16])), ("distance", {}), ("find_circle", dict(roi=[35, 95, 30, 30]))]


class World:
    """What is before the camera, on the light controller and under the scanner."""

    def __init__(self):
        self.k, self.light, self.cams, self.controller, self.scanner = 0, None, [], None, None
        self.exposes = False       # a longer exposure gives a brighter picture


class Camera:
    fresh_frames, info, call = 3, {"model": "Fake"}, None

    def __init__(self, index, world, settings=None):
        from vision_station.hardware.camera import CameraSettings
        self.index, self.world, self.backend, self.last_error, self.alive = index, world, "fake", None, True
        self.settings = self.base_settings = settings or CameraSettings()
        world.cams.append(self)

    def is_alive(self):
        return self.alive

    def stop(self):
        self.alive = False

    def update_settings(self, s):
        self.settings = s

    def get_frame(self, timeout=None, ms=None, **k):
        w = self.world
        if w.k is None:
            self.last_error = "no frame came"
            return None
        self.last_error = None
        m = picture((w.k + self.index) % PICS)
        c = w.controller
        if c is not None and w.light is not None and w.light.enabled:
            f = round(ms * 100) if ms and w.exposes else 1000        # 10 ms: as it is
            m = np.minimum(m.astype(int) * (c.level[1] if c.on[1] else 0) * f // 255000, 255).astype(np.uint8)
        return m

    def frame_after(self, *a, **k):
        return self.get_frame()

    def frame_at_exposure(self, ms, settle=3, timeout_s=6.0, gain=None):
        return self.get_frame(ms=ms)


class Controller:
    """The light: as tests/test_light.py's."""

    def __init__(self):
        self.on, self.level, self.out, self.dead = {1: True}, {1: 90}, b"", False

    def reset_input_buffer(self):
        self.out = b""

    def flush(self):
        pass

    def close(self):
        pass

    def write(self, data):
        from vision_station.hardware import light as L
        if self.dead:
            return len(data)
        f = data.decode()
        cmd, ch, v = f[1], int(f[2]), int(f[3:6], 16)
        if L.frame(cmd, ch, v).decode() != f or ch not in self.on:
            self.out += b"&"
        elif cmd in "12":
            self.on[ch] = cmd == "1"
            self.out += b"$"
        elif cmd == "3":
            self.level[ch] = v
            self.out += b"$"
        elif cmd == "4":
            self.out += L.frame("4", ch, self.level[ch])
        return len(data)

    def read(self, n):
        got, self.out = self.out[:n], self.out[n:]
        return got


class Scanner:
    """Vs_light::fake::Barcodes, in Python."""

    def __init__(self):
        self.board, self.out, self.reading, self.lons, self.lock = None, b"", False, 0, threading.Lock()

    def send(self, data):
        with self.lock:
            self.out += data

    def port(self, fits):
        s = self

        class Port:
            def write(self, data):
                with s.lock:
                    if not fits:
                        return
                    if data == b"LON\r":
                        s.lons += 1
                        s.reading = s.board is None
                        if s.board:
                            s.out += s.board.encode() + b"\r"
                    elif data == b"LOFF\r" and s.reading:
                        s.reading = False
                        s.out += b"ERROR\r"

            def read(self, n):
                time.sleep(.005)
                if not fits:
                    return b""
                with s.lock:
                    got, s.out = s.out[:n], s.out[n:]
                return got

            def reset_input_buffer(self):
                with s.lock:
                    s.out = b""

            def close(self):
                pass
        return Port()


def no_cameras():
    """Those of a program that ended are gone with it."""
    from vision_station.ui import main_window as V
    for e in list(V._shared_cameras.values()):
        e[0].stop()
    V._shared_cameras.clear()


def write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def start_tree(R, base, part):
    """The projects a session begins with."""
    from vision_station.core.schema import defaults
    os.makedirs(os.path.join(base, "pics"))
    for k in range(PICS):
        cv2.imwrite(os.path.join(base, "pics", "%d.png" % k), picture(k))
    with open(os.path.join(base, "pics", "bad.png"), "w") as f:
        f.write("not a picture")
    for d in ("in1", "in2", "elsewhere"):
        os.makedirs(os.path.join(base, d))
        with open(os.path.join(base, d, "keep.txt"), "w") as f:
            f.write("a folder git and copies keep")

    def tools():
        out = [{"id": "fixture", "type": "align", "params": dict(defaults("align"), roi=[20, 15, 160, 120])}] if R.random() < .75 else []
        for ty, p in R.sample(CHECKS, R.randint(1, 4)):
            q = dict(defaults(ty), **p)
            if ty == "count_blob":
                q.update(R.choice([dict(min_count=3, max_count=3), {}]))
            if R.random() < .12:
                q["enabled"] = False
            if R.random() < .15:
                q["group"] = "mine"
            out.append({"id": R.choice(["%s_1" % ty, "%s_1" % ty, "part_%s" % ty[:3]]), "type": ty, "params": q})
        return out

    def source(cam):
        r = R.random()
        if part in LINE and cam is not None and r < .6:
            return {"mode": "camera", "paths": [], "folder": "", "camera": cam}
        if r < .75:
            return {"mode": "files", "paths": ["<base>/pics/%d.png" % R.randrange(PICS) for _ in range(R.randint(1, 4))], "folder": ""}
        if r < .92 and part in LINE:
            return {"mode": "folder", "paths": [], "folder": "<base>/" + R.choice(["in1", "in2"]), "consume": True}
        return None if r > .97 else {"mode": "reference", "paths": [], "folder": ""}

    def project(folder, pid, name, cam, extra=None):
        spec = {"id": pid, "name": name, "tools": tools()}
        s = source(cam)
        if s:
            spec["image_source"] = s
        if R.random() < .2:
            spec["mm_per_px"] = .05
        spec.update(extra or {})
        write(os.path.join(folder, "project.json"), spec)
        os.makedirs(os.path.join(folder, "models"), exist_ok=True)
        cv2.imwrite(os.path.join(folder, "reference.png"), picture(R.choice([0, 1, 8])))
    n = R.choice([1, 2, 2, 3])
    cam = R.choice([0, 0, None]) if part in LINE else None
    sides = [{"id": "s%d" % i, "name": ["Top side", "Bottom", "Side ß"][i]} for i in range(n)]
    job = {"name": "Board A", "sides": sides}
    if R.random() < .3:
        job["posted"] = ["alpha/s0/fixture.score"]
    write(os.path.join(base, "root", "alpha", "job.json"), job)
    for i, s in enumerate(sides):
        project(os.path.join(base, "root", "alpha", "sides", s["id"]), s["id"], s["name"], cam if cam is None or R.random() < .8 else 1)
    project(os.path.join(base, "root", "solo"), "solo", "Single model", cam)
    write(os.path.join(base, "elsewhere", "beta", "job.json"), {"name": "Beta", "sides": [{"id": "b1", "name": "Only"}]})
    project(os.path.join(base, "elsewhere", "beta", "sides", "b1"), "b1", "Only", cam)
    if part == "few":
        few_tree(base)


def few_tree(base):
    """The projects of the written sessions: one check that sees the red square, pictures from files."""
    from vision_station.core.schema import defaults
    red = {"id": "presence_1", "type": "presence", "params": dict(defaults("presence"), roi=[115, 25, 40, 40])}
    sides = [{"id": "s0", "name": "Top side"}, {"id": "s1", "name": "Bottom"}]
    write(os.path.join(base, "root", "alpha", "job.json"), {"name": "Board A", "sides": sides})
    shutil.rmtree(os.path.join(base, "root", "alpha", "sides"))
    for folder, pid, name, paths in (("alpha/sides/s0", "s0", "Top side", ["bad.png"]), ("alpha/sides/s1", "s1", "Bottom", ["0.png"]), ("solo", "solo", "Single model", ["0.png", "4.png"])):
        f = os.path.join(base, "root", folder)
        write(os.path.join(f, "project.json"), {"id": pid, "name": name, "tools": [red], "image_source": {"mode": "files", "paths": ["<base>/pics/" + p for p in paths], "folder": ""}})
        os.makedirs(os.path.join(f, "models"), exist_ok=True)
        cv2.imwrite(os.path.join(f, "reference.png"), picture(0))


GATE = dict(enabled=True, prefix="AB", length=0, match_case=False, auto_run=True, one_job_at_a_time=False, mode="manual", auto_trigger="button", auto_port="COM1", auto_baud=9600, auto_parity="E",
            auto_read_ms=200, auto_gap_ms=50, auto_scan_s=600, folder="<base>/codes")
# sessions written by hand, for what the drawn ones do not reach
FEW = [
    # runs with a code that all passed, then barcodes off: the queue has the column, its failures have not; then the same with a failure that has a code
    [("open", ["solo"]), ("barcode", [GATE]), ("code", ["AB1"]), ("barcode", [dict(GATE, enabled=False)]), ("run", []), ("run", []), ("barcode", [GATE]), ("code", ["AB2"]), ("barcode", [dict(GATE, enabled=False)]), ("reset_counts", []), ("run", [])],
    # a board whose first picture cannot be read: the job goes on waiting for it
    [("open", ["alpha"]), ("barcode", [dict(GATE, one_job_at_a_time=True, auto_run=False)]), ("code", ["AB1"]), ("capture", []), ("capture", []), ("run", []), ("open_editor", ["alpha/s0"]),
     ("source", ["alpha/s0", {"mode": "files", "paths": ["<base>/pics/0.png"]}]), ("capture", []), ("undo_job", []), ("capture", []), ("capture", []), ("code", ["AB2"]), ("cancel", [])],
    # the job a board waits for is taken out of the application: Capture finds nothing to inspect
    [("open", ["alpha"]), ("barcode", [dict(GATE, one_job_at_a_time=True, auto_run=False)]), ("code", ["AB1"]), ("remove_job", ["alpha/s0"]), ("capture", []), ("capture", []), ("run", []), ("cancel", []), ("code", ["AB2"]), ("run", [])],
]


def fill_in(folder, base):
    """<base> in the start files becomes the session's own folder."""
    for top, _d, files in os.walk(folder):
        for f in files:
            if f.endswith(".json"):
                p = os.path.join(top, f)
                with open(p, encoding="utf-8") as h:
                    t = h.read()
                if "<base>" in t:
                    with open(p, "w", encoding="utf-8") as h:
                        h.write(t.replace("<base>", base))


def brief(res):
    if res is None:
        return None
    return {"verdict": res["verdict"], "aborted": res.get("aborted"), "barcode": res.get("barcode"), "ng": res.get("barcode_ng"),
            "saved": len(res.get("saved_paths") or []),
            "tools": [[t["tool_id"], t["type"], t["status"], t["message"], None if t.get("score") is None else round(float(t["score"]), 3)] for t in res["tools"]]}


def summed(img):
    return None if img is None else [list(img.shape), zlib.adler32(np.ascontiguousarray(img).tobytes())]


class Session:
    def __init__(self, app, base):
        from PySide6.QtCore import QSettings
        self.app, self.base, self.w = app, base, World()
        self.ini = QSettings(os.path.join(base, "settings.ini"), QSettings.IniFormat)
        self.said, self.asks, self.ran, self.beeps, self.answers = [], [], [], 0, {}
        self.ended = 0.0
        self.banner, self.failed = None, None
        self.open()

    # ------------------------------------------------------- the window
    def open(self):
        from vision_station.ui import main_window as V
        self.qb = qb = V.QuickBuild(os.path.join(self.base, "root"))
        st = qb.station
        st.jobResult.connect(lambda pid, r: self.ran.append(["result", pid, r["verdict"]]))
        st.runError.connect(lambda pid, m: self.ran.append(["error", pid, m]))
        st.runFinished.connect(self.finished)
        st.previewResult.connect(lambda pid, r: self.previewed(pid, r))
        self.previews = {}
        self.w.light = st.light
        st.barcode_root = os.path.join(self.base, "results")
        qb.show()
        self.settle(.05)

    def finished(self):
        self.ran.append(["finished"])
        self.ended = time.monotonic()

    def dark(self):
        """A run lets go of the light a moment (off_after_ms, 300 at first) after its end."""
        self.settle(max(.03, self.ended + .4 - time.monotonic()))

    def leaving(self):
        """A code is held, its board is gone: the reader notices at its next read."""
        a, code = self.qb.autoScanner, self.qb.autoScanner.held_code()
        cfg = self.qb.station.barcode.cfg
        return bool(code) and code != self.w.scanner.board and a.state[0] == "ok" and cfg.get("mode") == "auto" and cfg.get("auto_trigger") == "always"

    def previewed(self, pid, r):
        self.previews[pid] = r

    def settle(self, quiet=.03, limit=25.0):
        """Until nothing runs and nothing has been said for `quiet` seconds."""
        t0 = last = time.monotonic()
        seen = None
        # a board waits for a picture in a folder: looked for every 300 ms
        if self.qb.scan_loop().get("stage") == "board" and any(s.mode == "folder" for s in self.qb.station.sources.values()):
            quiet = max(quiet, .45)
        while time.monotonic() - t0 < limit:
            self.app.processEvents()
            now = (self.qb.station.running or (self.leaving() and time.monotonic() - t0 < 1.5), len(self.said), len(self.ran), len(self.asks), self.qb.autoScanner.state[0] == "finding")
            if now != seen or now[0] or now[4]:
                seen, last = now, time.monotonic()
            elif time.monotonic() - last >= quiet:
                return
            time.sleep(.002)
        raise SystemExit("the window did not come to rest")

    def editor(self, pid):
        return self.qb._job_editors.get(pid)

    # ------------------------------------------------------- what is seen
    def look(self):
        qb, st = self.qb, self.qb.station
        st.result_images.flush()             # written beside the window
        qb._refresh_jobs(), qb._refresh_counts(), qb._refresh_banner()
        bar, bp = qb.barcodeBar, qb.boardPanel
        rows = [[qb.jobs.topLevelItem(i).text(0), qb.jobs.topLevelItem(i).text(1), qb.jobs.topLevelItem(i).text(2), qb.jobs.topLevelItem(i).toolTip(0)] for i in range(qb.jobs.topLevelItemCount())]
        tables, heads = [], []
        for only in (False, True):
            qb.queueFailuresOnly = only
            qb._fill_queue()
            q = qb.queue
            heads.append([q.horizontalHeaderItem(c).text() for c in range(q.columnCount())])
            tables.append([[q.item(r, c).text() if q.item(r, c) else "" for c in range(q.columnCount())] for r in range(q.rowCount())])
        qb.queueFailuresOnly = False
        qb._fill_queue()
        out = {
            "title": qb.windowTitle(), "app": st.app_id, "rows": rows,
            "tiles": {pid: [t.badge.text(), t.status.text(), t.badge.property("tone")] for pid, t in qb._tiles.items()},
            "banner": self.banner, "failed": self.failed,
            "counts": [qb.sCounts.text()] + [qb.kpi[k].said for k in ("accept", "reject", "yield", "cycle")],
            "heads": heads[0], "failure_heads": heads[1], "queue": tables[0], "failures": tables[1],
            "bar": {"visible": not bar.isHidden(), "camera": bool(getattr(bar, "_camera", False)), "text": bar.state.text(), "tone": bar.state.property("tone"), "field": bar.field.text(),
                    "rule": bar.rule.text(), "folder": bar._folder},
            "loop": self.loop(), "xml": getattr(qb, "xml_status", None), "line": [qb.sComms.text(), qb.sComms.property("tone") if qb.sComms.text() else None],
            "running": [st.running, st.continuous], "operator": [bool(getattr(qb, "operator_mode", False)), st.operator],
            "devices": [list(d) for d in qb.device_states()], "posted": list(st.posted), "dirty": sorted(qb.dirty),
            "light": [st.light.sent_level, st.light.is_on, self.w.controller.level[1], self.w.controller.on[1]] if st.light.enabled else None,
        }
        if self.part in ("more", "ai"):
            from vision_station.hardware import light
            from vision_station.ui.settings_dialog import load_camera_settings
            out["kept"] = {"light": light.load(self.ini), "advanced": qb._pref_advanced(), "cameras": [c and c.to_dict() for c in (load_camera_settings(self.ini, i) for i in (0, 1))]}
        out["board"] = None if bp.isHidden() else self.board(bp)
        for j in st.jobs:
            pid = j["pid"]
            p, s, h = st.projects[pid], st.sources[pid], getattr(qb, "_hist", {}).get(pid)
            out["job " + pid] = {"spec": p.spec, "source": s.to_spec(), "says": s.describe(), "reference": summed(p.reference),
                                 "undo": h.undo_label() if h and h.can_undo() else None, "redo": h.redo_label() if h and h.can_redo() else None,
                                 "last": brief(st.last.get(pid)), "preview": brief(self.previews.get(pid)), "current": summed(s.current)}
        out["disk"] = self.disk()
        return json.loads(json.dumps(out, ensure_ascii=False, default=str).replace(self.base, "<base>"))

    def loop(self):
        d = self.qb.scan_loop()
        return {k: d.get(k, False) for k in ("stage", "step", "text", "held", "auto", "can_read_again", "can_scan", "button")}

    def board(self, bp):
        open_ = not bp.captureBtn.isHidden()
        d = {"title": bp.title.text(), "next": bp.next.text(), "tone": bp.property("tone"), "open": open_}
        if "cancelled  -" not in bp.next.text():
            d.update(count=bp.count.text(), chips=[c.text() for c in bp._chips.values()], done=[bp.progress.value(), bp.progress.maximum()])
            if open_:
                d.update(capture=[bp.captureBtn.text(), bp.captureBtn.isEnabled()], undo=[bp.undoBtn.text(), bp.undoBtn.isEnabled()], cancel=bp.cancelBtn.isEnabled())
        return d

    def disk(self):
        out = {}
        for top, dirs, files in os.walk(self.base):
            if top == self.base:
                dirs[:] = [d for d in dirs if d not in ("pics", "app")]
                files = []
            for f in files:
                p = os.path.join(top, f)
                rel = os.path.relpath(p, self.base).replace(os.sep, "/")
                if ".db" in f or f.endswith((".tmp", "-wal", "-shm")):
                    continue
                if f.endswith((".json", ".xml", ".csv")):
                    with open(p, encoding="utf-8", errors="replace", newline="") as h:
                        t = h.read()
                    out[rel] = json.loads(t) if f.endswith(".json") else t
                else:
                    out[rel] = 1
        return out

    # ------------------------------------------------------- the steps
    def do(self, name, *a):
        return getattr(self, "do_" + name)(*a)

    def tool(self, pid, tid):
        return self.editor(pid)._tool(tid)

    def do_open_editor(self, pid):
        return self.qb.open_job_editor(pid) is not None

    def do_add(self, pid, ty, area):
        ed = self.editor(pid)
        if area:
            ed._keep_pending_area(area[0], area[1])
        return ed.add_tool(ty)

    def do_here(self, pid, tid, area):
        ed = self.editor(pid)
        ed._keep_pending_area(area[0], area[1])
        ed.move_tool_region(tid)

    def do_length(self, pid, a, b, tol, nominal):
        return self.editor(pid).add_length_check(tuple(a), tuple(b), tol, nominal)

    def do_delete(self, pid, ids):
        ed = self.editor(pid)
        ed.delete_tool(ids[0]) if len(ids) == 1 else ed.delete_tools(ids)

    def do_move(self, pid, tid, step):
        self.editor(pid).move_tool(tid, step)

    def do_toggle(self, pid, tid):
        self.editor(pid).toggle_tool(tid)

    def do_rename_tool(self, pid, tid, new):
        self.editor(pid).rename_tool(tid, new)

    def do_duplicate(self, pid, ids):
        return self.editor(pid).duplicate_tools(ids)

    def do_params(self, pid, tid, new):
        ed, t = self.editor(pid), self.tool(pid, tid)
        ed.props.load(t)
        t["params"] = json.loads(json.dumps(new))
        ed.props.tool = t
        ed._props_changed()

    def do_box(self, pid, tid, roi):
        self.editor(pid)._canvas_geometry(tid, roi)

    def do_angle(self, pid, tid, deg):
        self.editor(pid)._canvas_angle(tid, deg)

    def do_polygon(self, pid, tid, pts):
        self.editor(pid)._canvas_polygon(tid, [tuple(p) for p in pts])

    def do_lock(self, pid, tid, on):
        self.editor(pid)._canvas_lock(tid, on)

    def group(self, pid, ids):
        ed = self.editor(pid)
        ed.groupBar.members = [ed._tool(i) for i in ids]
        return ed.groupBar

    def do_group_threshold(self, pid, ids, v):
        self.group(pid, ids)._apply_threshold(v)

    def do_group_texts(self, pid, ids):
        ed = self.editor(pid)
        ed._preview = self.previews.get(pid)
        self.group(pid, ids)._teach_texts()

    def do_group_on(self, pid, ids, on):
        from PySide6.QtCore import Qt
        g = self.group(pid, ids)
        g.onBox.setCheckState(Qt.Checked if on else Qt.Unchecked)
        g._set_enabled()

    def do_links(self, pid):
        """every pair that may be linked"""
        from vision_station.core import terminals as T
        ed, out = self.editor(pid), []
        tools, got = ed._tools(), ed.results_by_id()
        for d in tools:
            for i in T.inputs(d):
                for s in tools:
                    for o in T.outputs(s, got.get(s["id"])):
                        if ed.can_link(("in", d["id"], i[0], i[1]), ["out", s["id"], o[0], o[1]]):
                            out.append([d["id"], i[0], s["id"], o[0]])
        return out

    def do_link(self, pid, d, i, s, o):
        return self.editor(pid).link_terminal(d, i, s, o) is None

    def do_unlink(self, pid, d, i):
        self.editor(pid).unlink_terminal(d, i)

    def do_undo(self, pid):
        return self.qb.undo(pid)

    def do_redo(self, pid):
        return self.qb.redo(pid)

    def do_save(self, pid):
        return self.qb.save_job(pid)

    def do_save_all(self):
        return self.qb.save_all()

    def do_discard(self):
        self.qb.discard_changes()

    def do_reload(self, pid):
        self.qb.reload_job(pid)

    def do_preview(self, pid):
        self.qb.station.preview(pid)
        self.qb.station.wait_preview()

    def do_reset_job(self, pid):
        self.qb.station.last.pop(pid, None)
        self.qb.job_changed(pid)

    def do_reference(self, pid, k):
        return bool(self.editor(pid).set_reference(picture(k) if k >= 0 else np.zeros((60, 70, 3), np.uint8)))

    def do_reference_moved(self, pid):
        """the last inspected picture, its regions going with the part"""
        ed = self.editor(pid)
        ed.refresh()
        ed.display.record.setCurrentText("LastRun.InputImage")
        assert ed.display.current_record() == "LastRun.InputImage"
        return bool(ed.set_reference())

    def do_reference_file(self, pid, k):
        self.pick = os.path.join(self.base, "pics", "%s.png" % k)
        return bool(self.editor(pid).set_reference(ask=True))

    def do_source(self, pid, spec):
        from vision_station.ui import main_window as V
        ed = self.editor(pid)
        dlg = V.ImageSourceDialog(ed)
        {"files": dlg.rFiles, "folder": dlg.rFolder, "camera": dlg.rCam, "reference": dlg.rRef}[spec["mode"]].setChecked(True)
        dlg.files.clear()
        for p in spec.get("paths", []):
            dlg.files.addItem(p)
        dlg.folderEdit.setText(spec.get("folder", ""))
        dlg.consume.setChecked(bool(spec.get("consume")))
        dlg.feed.setChecked(bool(spec.get("camera_feed")))
        dlg.camIndex.setValue(int(spec.get("camera") or 0))
        ok = dlg.apply()
        dlg.close()
        return bool(ok)

    def do_crash(self):
        """The program ends without a word: opened again, its drafts are there."""
        old = self.qb
        old.station.stop()
        old.station.light.shutdown()
        old.line and old.line.stop()
        for lg in old.station.logs.values():
            lg.flush()
        self.gone = getattr(self, "gone", []) + [old]
        old.hide()
        self.previews = {}
        no_cameras()
        self.open()

    def do_new_app(self, name, k):
        return self.qb.new_application(name, os.path.join(self.base, "pics", "%s.png" % k))

    def do_add_job(self, name, k):
        return self.qb.add_job(name, os.path.join(self.base, "pics", "%s.png" % k))

    def do_rename_job(self, pid):
        self.qb.rename_job(pid)

    def do_rename_project(self):
        self.qb.rename_project()

    def do_remove_job(self, pid):
        return self.qb.remove_job(pid)

    def do_open(self, app):
        return self.qb.open_application(app)

    def do_open_folder(self, folder):
        return self.qb.open_project_folder(folder)

    def do_postable(self):
        from vision_station.ui import main_window as V
        d = V.PostedItemsDialog(self.qb)
        out = sorted(it.data(0, 0x100) for it in d.leaves())
        d.close()
        return out

    def do_posted(self, items):
        self.qb.station.set_posted(sorted(items))
        self.qb._refresh_queue()

    def do_comms(self, on, port, broadcast):
        self.qb.communication(on, port, broadcast)
        return self.qb.comms_settings()

    def do_output(self, folder, show, only):
        return self.qb.result_output(folder, show, only)

    def do_operator(self):
        return self.qb.enter_operator_mode()

    def do_leave_operator(self):
        return self.qb.exit_operator_mode()

    def do_password(self, t):
        self.qb.set_supervisor_password(t)

    def do_export(self, training):
        return bool(self.qb.export_package(os.path.join(self.base, "out.vsp"), training))

    def do_import(self, name):
        return self.qb.import_package(os.path.join(self.base, name))

    def do_history(self):
        from vision_station.ui import main_window as V
        h = V.HistoryView(self.qb)
        rows, par = h.refresh()
        h.close()
        return [rows, [list(p) for p in par]]

    def do_keys(self, pid, keys):
        """what Picture settings writes"""
        from vision_station.ui import main_window as V
        p = self.qb.station.projects[pid]
        for k, v in keys.items():
            if v is None:
                p.spec.pop(k, None)
            else:
                p.spec[k] = v
        V.write_recipe_keys(p.path, keys)

    # running
    def do_place(self, k):
        self.w.k = k

    def do_run(self):
        self.qb.run_once()

    def do_run_job(self, pid):
        self.qb.run_job(pid)

    def do_continuous(self, n):
        qb, ran, left = self.qb, self.ran, [n]

        def one():
            left[0] -= 1
            if left[0] == 0:
                qb.stop()
        qb.station.runFinished.connect(one)
        qb.aRunCont.setChecked(True)
        qb.toggle_continuous()
        t0 = time.monotonic()
        while qb.station.continuous and time.monotonic() - t0 < 1.2:
            self.app.processEvents()
            time.sleep(.002)
        qb.stop()
        self.settle()
        qb.station.runFinished.disconnect(one)

    def do_code(self, raw):
        return self.qb.barcode_scanned(raw)

    def do_send(self, raw):
        """Into a read that has just begun: what comes between two reads of a
        fixed reader is thrown away, and it was luck which one it met."""
        n, t0 = self.w.scanner.lons, time.monotonic()
        while self.qb.station.barcode.cfg.get("mode") == "auto" and self.w.scanner.lons == n and time.monotonic() - t0 < 1.6:
            self.app.processEvents()
            time.sleep(.002)
        self.w.scanner.send(raw.encode())
        self.settle(.25)

    def do_under(self, code):
        """a board is put under the reader, or taken away"""
        self.w.scanner.board = code
        self.settle(.6)

    def do_scan(self):
        r = self.qb.scan_now()
        self.settle(3 if self.qb.station.barcode.cfg.get("auto_scan_s") == 2 else .5)
        return r

    def do_read_again(self):
        r = self.qb.read_again()
        self.settle(.4)
        return r

    def do_capture(self):
        return bool(self.qb.capture_next())

    def do_undo_job(self):
        return self.qb.undo_last_job()

    def do_cancel(self):
        return self.qb.cancel_board()

    def do_reset_counts(self):
        self.qb.reset_counts()

    def do_barcode(self, cfg):
        self.qb.apply_barcode(cfg)
        self.settle(.4)

    def do_xml(self, cfg):
        return self.qb.apply_xml(cfg)

    def do_results(self, cfg):
        from vision_station.ui import settings_dialog as D
        D.save_result_settings(self.ini, cfg)
        self.qb.station.result_images.configure(D.load_result_settings(self.ini))

    def do_light(self, cfg):
        self.dark()
        self.qb.apply_light(cfg)

    def do_dead(self, on):
        """the light controller stops answering"""
        self.w.controller.dead = on

    def do_drop(self, folder, names):
        """pictures land in a job folder"""
        t = time.time() - 60
        for i, (name, k) in enumerate(names):
            p = os.path.join(self.base, folder, name)
            shutil.copy(os.path.join(self.base, "pics", "%s.png" % k), p + ".tmp")
            os.utime(p + ".tmp", (t + i, t + i))
            os.replace(p + ".tmp", p)
        self.settle(1.3)

    def do_line(self, texts):
        """a controller on the line sends these, each once the last is answered"""
        out = []
        s = socket.create_connection(("127.0.0.1", self.qb.line.port), 5)
        s.settimeout(.002)
        self.settle(.05)
        out.append([self.qb.sComms.text()])
        for t in texts:
            s.sendall((t + "\r\n").encode())
            got, t0, last = b"", time.monotonic(), time.monotonic()
            while time.monotonic() - t0 < 15 and (not got or self.qb.station.running or time.monotonic() - last < .06):
                self.app.processEvents()
                try:
                    b = s.recv(4096)
                    got, last = got + b, time.monotonic()
                except TimeoutError:
                    pass
            out.append(got.decode().replace("\r", "").strip("\n").split("\n"))
        s.close()
        self.settle(.1)
        return out

    # ------------------------------------------------- the 'more' and 'ai' parts
    def do_boxes(self, pid, boxes):
        """several checks dragged together: each follows, each is let go"""
        ed = self.editor(pid)
        for tid, roi in boxes:
            ed._canvas_live(tid, roi)
        for tid, roi in boxes:
            ed._canvas_geometry(tid, roi)

    def do_advanced(self, on):
        self.qb.set_advanced(on)

    def do_parallel(self, on):
        self.qb._set_parallel(on)

    def do_lamp(self, page):
        """Settings > Light, with what the page carries over. Python forgets that
        it was switched off or has another port (the old settings are told, and
        kept, as the controller is handed back): asked to be repaired."""
        from vision_station.hardware import light
        self.dark()
        lt = self.qb.station.light
        v = dict(page, **{k: json.loads(json.dumps(lt.cfg.get(k, light.DEFAULTS[k]))) for k in light.KEPT})
        was, port = lt.ctl is not None, lt.cfg.get("port")
        self.qb.apply_light(v)
        if not v["enabled"] and was:
            light.save(self.ini, dict(lt.cfg, in_use=False))
        elif was and v["port"] != port:
            light.save(self.ini, lt.cfg)

    def do_camera(self, index, values):
        from vision_station.hardware.camera import CameraSettings
        from vision_station.ui import main_window as V
        from vision_station.ui.settings_dialog import save_camera_settings
        s = CameraSettings.from_dict(values)
        save_camera_settings(self.ini, index, s)
        return bool(V.apply_camera_settings(index, s))

    def do_shown(self, i, only):
        """a row of the queue chosen: its picture and results"""
        qb, got = self.qb, []
        src = list(qb.station.failures if only else qb.station.history)[::-1]
        if i >= len(src):
            return None
        show = qb.queueDisplay.set_records
        qb.queueDisplay.set_records = lambda r, *a, **k: got.append(r["Record"])
        try:
            qb._show_queue_entry(src[i])
        finally:
            qb.queueDisplay.set_records = show
        return [summed(got[0][0]), [t["tool_id"] for t in got[0][1]]] if got else None

    def do_exports(self):
        from vision_station.ui import main_window as V
        h = V.HistoryView(self.qb)
        out = h.export_csv(os.path.join(self.base, "exported"))
        if out:
            self.qb.statusBar().showMessage("Exported %d file(s) to %s" % (len(out), os.path.dirname(out[0])), 8000)
        h.deleteLater()
        return out

    def do_exposes(self, on):
        self.w.exposes = on

    def do_ai(self, pid, name, which):
        """The AI reference picture: of a job, or for a new application or job."""
        self.which = which
        if pid:
            return self.editor(pid).teach_with_best_light() is not None
        if name.startswith("job "):
            return self.qb.add_job(name, source="camera")
        return self.qb.new_application(name, source="camera")

    def do_close(self):
        r = self.qb.close()
        self.settle(.05)
        return r


# ----------------------------------------------------------- what is done next
def choose(R, S, part, n):
    """The next step: (name, arguments, answers)."""
    qb = S.qb
    st = qb.station
    pids = [j["pid"] for j in st.jobs]
    base = S.base
    ans = {"sure": R.choice(["yes", "yes", "yes", "no"]), "board": R.choice(["yes", "yes", "no"]), "unsaved": R.choice(["save", "save", "discard", "discard", "cancel"]),
           "draft": R.choice(["yes", "yes", "no", "cancel"]), "text": R.choice(["New name", "Bottom", "top SIDE", "Öl-Kanne 7", "  spaced  ", "", None, "x"]), "password": R.choice(["geheim", "falsch", None])}
    pid = R.choice(pids) if pids else None
    word = lambda *w: R.choices([x[0] for x in w], [x[1] for x in w])[0]
    if part == "edit":
        what = word(("edit", 80), ("run_job", 5), ("run", 2), ("preview", 5), ("crash", 2), ("open", 1))
    elif part == "jobs":
        what = word(("edit", 14), ("run", 9), ("new_app", 4), ("add_job", 9), ("rename_job", 8), ("rename_project", 5), ("remove_job", 9), ("open", 6), ("open_folder", 6), ("postable", 2), ("posted", 6), ("comms", 5),
                    ("output", 4), ("operator", 4), ("leave_operator", 6), ("password", 3), ("export", 3), ("import", 3), ("history", 3), ("source", 8), ("keys", 3), ("crash", 3), ("save_all", 3), ("discard", 2), ("reset_counts", 1))
    elif part == "more":
        what = word(("edit", 26), ("boxes", 14), ("advanced", 9), ("lamp", 7), ("crash", 5), ("run", 14), ("place", 6), ("run_job", 5), ("exports", 3), ("shown", 7), ("parallel", 4), ("camera", 4), ("history", 3), ("open", 2), ("line", 0), ("add_job", 2),
                    ("undo", 6))
    elif part == "ai":
        what = ["exposes", "camera", "lamp", "ai", "run", "ai", "ai", "run"][n]
    else:
        what = word(("place", 14), ("run", 18), ("run_job", 5), ("continuous", 3), ("code", 14), ("capture", 14), ("undo_job", 5), ("cancel", 3), ("reset_counts", 1), ("barcode", 6), ("xml", 4), ("results", 3), ("light", 4), ("dead", 1),
                    ("drop", 9), ("comms", 3), ("line", 6), ("posted", 2), ("open", 1), ("edit", 4), ("send", 6), ("under", 4), ("scan", 4), ("read_again", 4), ("history", 1), ("remove_job", 1))
    if part == "run" and n == 0 and R.random() < .75:
        what = "barcode"
    # menus an operator has not
    if getattr(qb, "operator_mode", False) and what in ("new_app", "open", "open_folder", "import", "export", "comms", "output", "password", "posted", "source", "keys", "operator", "barcode", "xml", "results", "light"):
        return choose(R, S, part, n)
    if what == "edit":
        return edit(R, S, pid, part) + (ans,)
    if what == "boxes":
        if S.editor(pid) is None:
            return "open_editor", [pid], ans
        some = [t for t in S.editor(pid)._tools() if t["params"].get("roi") and t["params"].get("shape") != "polygon"]
        some = R.sample(some, min(len(some), R.randint(1, 4)))
        dx, dy = R.choice([(0, 0), (3, 2), (-4, 1), (7, 7)])
        return what, [pid, [[t["id"], [int(t["params"]["roi"][0]) + dx, int(t["params"]["roi"][1]) + dy] + [int(v) for v in t["params"]["roi"][2:]]] for t in some]], ans
    if what == "undo":
        return ("open_editor" if S.editor(pid) is None else R.choice(["undo", "undo", "redo"])), [pid], ans
    if what in ("advanced", "parallel"):
        return what, [R.random() < .6], ans
    if what == "exposes":
        return what, [True], ans
    if what == "lamp":
        return what, [dict(enabled=R.random() < (.65 if part == "more" else .8), port=R.choice(["COM7", "COM7", "COM7", "COM8"]) if part == "more" else "COM7", channels=1, set_brightness=R.random() < .6, brightness=[R.choice([200, 120, 64]), 255, 255, 255],
                           always_on=R.random() < .5, on_close=R.choice(["keep", "keep", "on"]), on_before_ms=10, off_after_ms=10, auto=R.random() < .3, target=R.choice(["reference", "fixed"]), target_percent=45, max_clipped=.5)], ans
    if what == "camera":
        return what, [R.choice([0, 0, 1]) if part == "more" else 0, dict(auto_exposure=R.random() < .3, exposure_ms=R.choice([10.0, 5.0, 12.5]), gain_db=R.choice([0.0, 2.0]), auto_white_balance=R.random() < .3)], ans
    if what == "shown":
        return what, [R.randint(0, 3), R.random() < .3], ans
    if what == "ai":
        which = R.choice([0, 0, 1, 2, 4, None])
        used = [p for p in pids if st.sources[p].uses_camera()]
        if used and R.random() < .6:
            pid = R.choice(used)
            return ("open_editor", [pid], ans) if S.editor(pid) is None else (what, [pid, "", which], ans)
        return what, [None, R.choice(["job from camera", "By the AI"]) if st.is_job_app() else "By the AI", which], ans
    if what in ("exports", "run", "crash", "rename_project", "operator", "leave_operator", "postable", "history", "save_all", "discard", "reset_counts", "scan", "read_again", "capture", "undo_job", "cancel"):
        return what, [], ans
    if what in ("run_job", "preview", "rename_job", "remove_job"):
        return what, [pid], ans
    if what == "source" or what == "keys":
        if S.editor(pid) is None:
            return "open_editor", [pid], ans
        if what == "keys":
            return what, [pid, R.choice([{"light_level": 40}, {"light_level": None}, {"camera_exposure_ms": 4.5, "light_level": 7}, {"nothing": None}])], ans
        return what, [pid, R.choice([{"mode": "reference"}, {"mode": "files", "paths": [os.path.join(base, "pics", "%d.png" % R.randrange(PICS)) for _ in range(R.randint(0, 3))]}, {"mode": "camera", "camera": R.randint(0, 1)},
                                     {"mode": "folder", "folder": os.path.join(base, R.choice(["in1", "in2", "gone"])), "consume": R.random() < .7}])], ans
    if what == "open":
        # as the window offers them: only what is in the projects folder
        here = [a["id"] for a in st.applications()]
        return what, [R.choice([a for a in ("alpha", "solo", st.app_id) if a in here] or here)], ans
    if what == "open_folder":
        return what, [os.path.join(base, R.choice(["elsewhere/beta", "root/alpha", "root/solo", "in1"]))], ans
    if what in ("new_app", "add_job"):
        return what, [R.choice(["Side C", "bottom", "Öl 5/3", "A&B", "Top Side ", "Side C", "job"]), R.choice([0, 1, 8, 0, "bad"])], ans
    if what == "posted":
        every = S.do_postable()
        return what, [R.sample(every, min(len(every), R.randint(0, 4)))], ans
    if what == "comms":
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        return what, [R.random() < .8, port, R.random() < .4], ans
    if what == "line":
        if qb.line is None or not qb.line.port:
            return choose(R, S, part, n)
        names = [j["name"] for j in st.jobs] + [p.split("/")[-1] for p in pids] + ["nobody"]
        some = ["TRIGGER", "TRIGGER", "T ID=7", "TRIGGER %s" % R.choice(names), "TRIGGER %s ID=a9" % R.choice(names), "STATUS", "PING", "VERSION", "CODE AB12", "CODE X", "GET %s.fixture.score" % R.choice(names).replace(" ", "_"), "what", ""]
        return what, [[t for t in R.choices(some, k=R.randint(1, 4)) if t] or ["PING"]], ans
    if what == "output":
        return what, [R.choice(["results", "", "x"]), R.random() < .5, R.random() < .5], ans
    if what == "password":
        return what, [R.choice(["geheim", ""])], ans
    if what == "export":
        return what, [R.random() < .5], ans
    if what == "import":
        return what, [R.choice(["out.vsp", "out.vsp", "pics/0.png"])], ans
    if what == "place":
        return what, [R.choice(list(range(PICS)) + [0, 1, 8, None])], ans
    if what == "continuous":
        return what, [R.randint(1, 4)], ans
    code = R.choice(["AB1", "AB2", "ab3", "AB1 ", "XY9", "AB7", "", "AB\t5"])
    if what == "code":
        return what, [code], ans
    if what in ("send", "under"):
        if S.w.scanner is None or not st.barcode.enabled:
            return choose(R, S, part, n)
        code = R.choice(["AB1", "AB2", "ab3", "XY9", "AB7"])
        return (what, [code + "\r"], ans) if what == "send" else (what, [R.choice([code, None, code])], ans)
    if what == "barcode":
        return what, [dict(enabled=R.random() < .85, prefix=R.choice(["AB", "AB", ""]), length=R.choice([0, 0, 3]), match_case=R.random() < .3, auto_run=R.random() < .7, one_job_at_a_time=R.random() < .75,
                           mode=R.choice(["manual", "manual", "auto"]), auto_trigger=R.choice(["button", "always"]), auto_port="COM1", auto_baud=9600, auto_parity="E", auto_read_ms=200, auto_gap_ms=50, auto_scan_s=R.choice([600, 600, 600, 2]),
                           folder=os.path.join(base, "codes"))], ans
    if what == "xml":
        return what, [dict(enabled=R.random() < .85, pickup_folder=R.choice([os.path.join(base, "pickup"), ""]), archive_folder=os.path.join(base, "archive"), keep_days=R.choice([5, 200]),
                           template=R.choice(["", "", "<a><c>{SerialNo}</c><r>{Result}</r><n>{JobCount}</n></a>", "{no_such"]))], ans
    if what == "results":
        return what, [dict(which=R.choice(["all", "all", "ng"]), annotated=R.random() < .85, original=R.random() < .5, marked_good=R.random() < .5, format=R.choice(["png", "jpg"]), format_v=2, folder=os.path.join(base, "saved"))], ans
    if what == "light":
        return what, [dict(enabled=R.random() < .8, port=R.choice(["COM7", "COM7", "COM8"]), set_brightness=R.random() < .4, brightness=[R.choice([200, 120]), 255, 255, 255], always_on=R.random() < .6, on_before_ms=20, off_after_ms=20,
                           auto=R.random() < .3)], ans
    if what == "dead":
        return what, [not S.w.controller.dead], ans
    if what == "drop":
        return what, [R.choice(["in1", "in2"]), [["%d.png" % R.randrange(5), R.randrange(PICS)] for _ in range(R.randint(1, 2))]], ans
    raise AssertionError(what)


def edit(R, S, pid, part):
    if S.editor(pid) is None:
        return "open_editor", [pid]
    from vision_station.core import schema
    ed = S.editor(pid)
    tools = ed._tools()
    ids = [t["id"] for t in tools]
    box = lambda: [R.randint(0, 120), R.randint(0, 90), R.randint(12, 80), R.randint(12, 60)]
    # drawn boxes come as whole pixels and an angle; polygons as they were clicked
    area = lambda: R.choice([lambda: ["rect", {"roi": box(), "angle": R.choice([0.0, 0.0, 12.5])}], lambda: ["ellipse", {"roi": box(), "angle": 0.0}],
                             lambda: ["polygon", {"points": [[R.randint(0, 199), R.randint(0, 149) + .5] for _ in range(R.randint(3, 6))]}]])()
    what = R.choices(["add", "here", "length", "delete", "move", "toggle", "rename_tool", "duplicate", "params", "box", "angle", "polygon", "lock", "group_threshold", "group_texts", "group_on", "links", "link", "unlink", "undo", "redo",
                      "save", "save_all", "discard", "reload", "reset_job", "reference", "reference_moved", "reference_file"],
                     [14, 5, 3, 5, 4, 5, 5, 4, 10, 9, 5, 4, 3, 4, 1, 3, 1, 8, 3, 16, 9, 6, 2, 1, 1, 1, 2, 3, 2])[0]
    if what == "add" or not tools:
        ty = R.choice([c[0] for c in CHECKS] + ["image_process", "find_line", "surface", "align"])
        if ty not in schema.LABELS:
            ty = "presence"
        return "add", [pid, ty, area() if R.random() < .6 else None]
    tid = R.choice(ids)
    p = ed._tool(tid)["params"]
    some = R.sample(ids, min(len(ids), R.randint(2, 3)))
    if what in ("here",):
        return what, [pid, tid, area()]
    if what == "length":
        return what, [pid, [R.randint(5, 40), R.randint(30, 70)], [R.randint(60, 120), R.randint(30, 70)], .05, R.choice([None, 2.5])]
    if what in ("delete", "duplicate"):
        return what, [pid, some if R.random() < .4 else [tid]]
    if what == "move":
        return what, [pid, tid, R.choice([-1, 1])]
    if what in ("toggle",):
        return what, [pid, tid]
    if what == "rename_tool":
        return what, [pid, tid, R.choice(["lot code", "a.b", "", ids[0], tid, "mark_%d" % R.randint(1, 9), "ä-1"])]
    if what == "params":
        new = json.loads(json.dumps(p))
        for _ in range(R.randint(0, 2)):
            k = R.choice(sorted(new) + ["min_score", "group"])
            v = new.get(k)
            new[k] = (not v if isinstance(v, bool) else round(v * .5 + .1, 4) if isinstance(v, float) else v + 1 if isinstance(v, int) else v if isinstance(v, list) else R.choice(["g1", "x"]))
        if ed._tool(tid)["type"] == "measure_length" and R.random() < .6:
            new["known_mm"] = R.choice([5.0, 2.54, 0.0])
        return what, [pid, tid, new]
    if what == "box" and p.get("roi") and p.get("shape") != "polygon":
        return what, [pid, tid, R.choice([[int(v) for v in p["roi"]], box(), box(), box()])]
    if what == "angle" and p.get("roi") and p.get("shape") != "polygon":
        return what, [pid, tid, R.choice([0.0, 15.0, -7.12345, 90.0, float(p.get("angle") or 0)])]
    if what == "polygon" and p.get("shape") == "polygon":
        return what, [pid, tid, [[a + 3, b + 2.25] for a, b in p["points"]]]
    if what == "lock":
        return what, [pid, tid, R.random() < .6]
    if what == "group_threshold":
        return what, [pid, some, R.choice([.5, .65, .8, .05])]
    if what == "group_texts":
        return what, [pid, some]
    if what == "group_on":
        return what, [pid, some, R.random() < .5]
    if what in ("link", "unlink"):
        may = S.do_links(pid)
        if not may:
            return "links", [pid]
        d, i, s, o = R.choice(may)
        if what == "unlink":
            return what, [pid, d, i]
        return what, [pid, d, i, s, o if R.random() < .9 else "nothing"]
    if what in ("save_all", "discard"):
        return what, []
    if what == "reference":
        return what, [pid, R.choice([0, 3, 7, -1])]
    if what == "reference_moved" and S.qb.station.last.get(pid) and S.qb.station.last[pid].get("tools"):
        return what, [pid]
    if what == "reference_file":
        return what, [pid, R.choice([1, 3, "bad"])]
    if what in ("links", "undo", "redo", "save", "reload", "reset_job"):
        return what, [pid]
    return "undo", [pid]


def patch(cur):
    """The window's boxes, status bar and hardware are ours. cur[0]: the session."""
    from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QInputDialog, QMessageBox, QStatusBar
    from vision_station.core import dedupe, light_tuning, part_library
    from vision_station.hardware import auto_scanner, firewall, light
    from vision_station.tools import align
    from vision_station.ui import main_window as V
    S = lambda: cur[0]
    B = QMessageBox

    def question(parent, title, text, *a, **k):
        s = S()
        s.asks.append(["ask", title, text])
        kind = "unsaved" if title == "Unsaved changes" else "draft" if title == "Recover job edits" else "board" if "is not finished (" in text else "sure"
        return {"yes": B.Yes, "no": B.No, "cancel": B.Cancel, "save": B.Save, "discard": B.Discard}[s.answers[kind]]

    def text(parent, title, label, *a, **k):
        s = S()
        secret = "assword" in label
        s.asks.append(["ask", title, label])
        t = s.answers["password" if secret else "text"]
        return (t or "", t is not None)
    B.question = staticmethod(question)
    B.information = staticmethod(lambda p, title, t, *a, **k: S().asks.append(["info", title, t]))
    B.warning = staticmethod(lambda p, title, t, *a, **k: S().asks.append(["warn", title, t]))
    QInputDialog.getText = staticmethod(text)
    QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: (S().pick, ""))
    QApplication.beep = staticmethod(lambda: setattr(S(), "beeps", S().beeps + 1))
    QStatusBar.showMessage = lambda bar, t, ms=0: S().said.append([t, ms]) if S() is not None else None
    V.QuickBuild._settings = lambda qb: S().ini if S() is not None else cur[1]
    V.QuickBuild._ask_image = lambda qb, title: S().pick
    V.JobEditor._schedule_preview = lambda ed: None
    V._new_camera_thread = lambda index, settings=None: Camera(index, S().w, settings)

    def pick(d):
        k = getattr(S(), "which", 0)
        d.index = 0 if k is None else k % len(d.candidates)
        return QDialog.Rejected if k is None else QDialog.Accepted
    V.ReferencePickerDialog.exec = pick
    dedupe.link_in_background = lambda root: None

    class Off(dict):
        """The fixture keeps what it saw on a reference under a sum of a few of
        its pixels: of these small pictures two have the same, and one session
        was given another's. On a camera's picture that does not happen."""
        def get(self, k, d=None):
            return d
    align.Align._ref_cache, align.Align._board_cache = Off(), Off()
    stats = light_tuning.ai_stats

    def looked(img):
        out = stats(img)
        if out["parts"] is None or out["text"] is None:
            print("the AI did not run: %s" % out, file=sys.stderr, flush=True)
            os._exit(1)
        return out
    light_tuning.ai_stats = looked
    firewall.should_offer = lambda: False
    part_library.FOLDER = os.path.join(cur[1 + 1], "parts")
    old = V.KpiCard.set
    V.KpiCard.said = ["", None]

    def kpi(c, t, tone=None):
        c.said = [t, tone]
        old(c, t, tone)
    V.KpiCard.set = kpi

    def opener(port, timeout):
        if port != "COM7":
            raise OSError("could not open port '%s'" % port)
        return S().w.controller
    init = light.Light.__init__
    light.Light.__init__ = lambda lt, o=None: init(lt, opener)

    class Reader(auto_scanner.AutoReader):
        def __init__(self, *a, **k):
            super().__init__(*a, **dict(k, opener=lambda port, baud, parity, timeout=.05: S().w.scanner.port((port, baud, parity) == ("COM1", 9600, "E")), ports=lambda: ["COM1"]))
    auto_scanner.AutoReader = Reader
    # the verdict and the failed checks as they are handed over, not as drawn
    build = V.QuickBuild._build_simple

    def built(qb):
        build(qb)
        cls_b, cls_f = type(qb.banner), type(qb.failedPanel)
        if not hasattr(cls_b, "vs_set"):
            cls_b.vs_set, cls_f.vs_rows = cls_b.set, cls_f.set_rows

            def bset(b, tone, word, text="", sub="", cycle_ms=None):
                S().banner = [tone, word, text, sub, cycle_ms is not None]
                return cls_b.vs_set(b, tone, word, text, sub=sub, cycle_ms=cycle_ms)

            def rows(f, rs, title=""):
                S().failed = [[list(r) for r in rs], title]
                return cls_f.vs_rows(f, rs, title=title)
            cls_b.set, cls_f.set_rows = bset, rows
    V.QuickBuild._build_simple = built


def record(part, out, R, many, put):
    if part == "ai":
        pieces = os.path.dirname(os.environ["VS_BACKBONE"])
        for n in (0, 1, 2, 3, 20):
            SCENES.append(cv2.resize(cv2.imread(os.path.join(pieces, "..", "b%d_640_0.png" % n)), (200, 150), interpolation=cv2.INTER_AREA))
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance()
    top = os.path.join(out, part)
    shutil.rmtree(top, ignore_errors=True)
    os.makedirs(top)
    # one place, for the Rust side too: a recipe holds full paths, and a draft
    # the recipe's sum. A real path: Python resolves no links
    tmp = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".check", "tmp", "station", "at", part))
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    cur = [None, QSettings(os.path.join(tmp, "nobody.ini"), QSettings.IniFormat), tmp]
    patch(cur)
    many = many or {"edit": 40, "jobs": 40, "run": 40, "more": 30, "ai": 12, "few": len(FEW)}[part]
    t0 = time.monotonic()
    try:
        for n in range(many):
            kept, base = os.path.join(top, str(n)), os.path.join(tmp, str(n))
            start_tree(R, kept, part)
            shutil.copytree(kept, base)
            fill_in(base, base)
            S = Session.__new__(Session)
            S.said, S.asks, S.ran, S.beeps, S.answers, S.pick = [], [], [], 0, {}, ""
            S.banner = S.failed = None
            S.part, S.ended = part, 0.0
            no_cameras()
            cur[0] = S
            world = World()
            world.controller, world.scanner = Controller(), Scanner()
            World.__init__ = lambda self, w=world: self.__dict__.update(w.__dict__)
            S.__init__(app, base)
            seen, steps = {}, []

            def step(name, args, answers):
                if name != "start":
                    S.said, S.asks, S.ran, S.beeps, S.answers = [], [], [], 0, answers
                told = json.loads(json.dumps(args, ensure_ascii=False).replace(base, "<base>"))
                r = S.do(name, *args) if name != "start" else None
                S.settle()
                now = S.look()
                steps.append(json.loads(json.dumps({
                    "do": name, "args": told, "answers": answers, "returns": r, "said": S.said, "asks": S.asks, "ran": S.ran, "beeps": S.beeps,
                    "now": {k: v for k, v in now.items() if seen.get(k, "?") != v}, "gone": [k for k in seen if k not in now]}, ensure_ascii=False, default=str).replace(base, "<base>")))
                seen.clear()
                seen.update(now)
            step("start", [], {})
            for name, args in FEW[n] if part == "few" else []:
                step(name, json.loads(json.dumps(args).replace("<base>", base)), {"sure": "yes", "board": "yes", "unsaved": "save", "draft": "no", "text": "x", "password": "geheim"})
            for i in range({"few": 0, "edit": 45, "jobs": 30, "run": 34, "more": 45, "ai": 8}[part]):
                step(*choose(R, S, part, i))
            step("close", [], {"unsaved": R.choice(["save", "discard"])})
            put("session", n=n, base=base, steps=steps)
            print("%s %d: %d steps, %.0f s" % (part, n, len(steps), time.monotonic() - t0), file=sys.stderr)
    finally:
        cur[0] = cur[0]
        shutil.rmtree(tmp, ignore_errors=True)
