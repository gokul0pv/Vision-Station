"""The result-only window: an HTML page (web/) in a native window, over the
station that runs the application.

Everything that runs the line is Vision Station's own code, unchanged: the
main window (ui/main_window.QuickBuild) is created HIDDEN and drives the
camera, the light, the barcode gate and scanner, one job at a time, XML,
result pictures and the line connection, exactly as in Vision Station. Its
teaching parts are never shown, so nothing can be taught. The page reads a
snapshot of the station several times a second (Bridge.state) and sends
commands (Bridge.command); a picture is fetched once per new result
(Bridge.picture), as a JPEG data URL.
"""
import json
import os
import sys
import time

from PySide6.QtCore import QObject, QSettings, QUrl, Slot
from PySide6.QtWidgets import QApplication, QFileDialog, QMainWindow, QMessageBox

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(HERE, "web")
IMAGE_PX = 1600                       # the longest side of a picture sent to the page
DETAIL_PX = 6000                      # ... once the operator zooms in: the camera's own
RECENT = 12                           # boards (or runs) listed
NL = chr(10)


def settings():
    return QSettings("VisionStation", "Result")


def _encode(img, px, quality):
    """JPEG bytes of a picture at most px on its longer side."""
    import cv2
    h, w = img.shape[:2]
    k = min(1.0, px / float(max(h, w)))
    if k < 1.0:
        img = cv2.resize(img, (max(1, int(w * k)), max(1, int(h * k))),
                         interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else None


# ================================================================ the station
class Host(QObject):
    """One opened package and the hidden Vision Station running it."""

    def __init__(self, package_path):
        super().__init__()
        from vision_station.results_app import home
        from vision_station.ui import main_window as V
        self.V = V
        self.package = os.path.abspath(package_path)
        self.root, self.app_id, self.manifest = home.unpack(self.package)
        qb = V.QuickBuild(self.root)
        qb.results_only = True
        qb.station.before_run = lambda pids: True        # never a teaching run here
        if qb.station.app_id != self.app_id:
            qb.open_application(self.app_id)
        for src in qb.station.sources.values():
            src.reference_ok = False                     # the golden picture is no source
        self.qb = qb
        self.messages = []                               # (seq, time, text)
        self._msg_seq = 0
        self.versions = {}                               # pid -> picture version
        self._jpeg = {}                                  # pid -> (version, bytes)
        # a new result's picture is made ready for the page on a thread of
        # its own: resizing and encoding a 20 MP picture on the window's
        # thread held the page (and the station) up each result
        from concurrent.futures import ThreadPoolExecutor
        self._encoder = ThreadPoolExecutor(1, thread_name_prefix="result-jpeg")
        self._pending = {}                               # (pid, detail) -> (version, future)
        self.last_pid = None
        self.last_ms = None
        self.recent = []
        self._seen_cycle = None
        qb.statusBar().messageChanged.connect(self._message)
        qb.station.jobResult.connect(self._result)
        qb.station.runError.connect(lambda pid, msg: self._message(
            "%s: %s" % (self.job_name(pid), msg)))

    # -- events -----------------------------------------------------------------
    def _message(self, text):
        if text:
            self._msg_seq += 1
            self.messages = (self.messages + [(self._msg_seq, time.time(), text)])[-20:]

    def _result(self, pid, res):
        self.last_pid = pid
        self.last_ms = res.get("total_ms")
        self.versions[pid] = self.versions.get(pid, 0) + 1
        img = res.get("input_image")
        if img is not None:
            v = self.versions[pid]
            self._pending[(pid, False)] = (v, self._encoder.submit(_encode, img, IMAGE_PX, 88))
        if not self._cycles():
            self._remember(res.get("barcode") or self.job_name(pid), res.get("verdict"),
                           self.job_name(pid))

    def _remember(self, code, verdict, what):
        self.recent = ([{"code": code, "verdict": verdict or "", "what": what,
                         "time": time.strftime("%H:%M:%S")}] + self.recent)[:RECENT]

    # -- reading ------------------------------------------------------------------
    def job_name(self, pid):
        return self.qb.job_name(pid)

    def _cycles(self):
        g = self.qb.station.barcode
        return bool(g.enabled and g.cfg.get("one_job_at_a_time", True))

    def _xml(self):
        qb = self.qb
        on = bool((getattr(qb, "xml_cfg", None) or {}).get("enabled"))
        xs = getattr(qb, "xml_status", None) or {}
        last = qb.last_cycle
        if not on:
            return {"on": False, "state": "off"}
        if qb.cycle is not None and not qb.cycle.done:
            return {"on": True, "state": "waiting"}      # this board's is not due yet
        if last is not None and xs.get("code") == last.code:
            return {"on": True, "state": xs.get("state", "off"), "error": xs.get("error", ""),
                    "file": os.path.basename((xs.get("paths") or [""])[0])}
        return {"on": True, "state": "waiting"}

    def _theme(self):
        try:
            from vision_station.ui import theme
            return "dark" if theme.is_dark() else "light"
        except Exception:
            return "light"

    def _devices(self):
        st, qb = self.qb.station, self.qb
        out = []
        cams = sorted({s.camera_index for s in st.sources.values() if s.uses_camera()})
        for i in cams:
            cam = next((s.camera for s in st.sources.values()
                        if s.uses_camera() and s.camera_index == i and s.camera), None)
            err = getattr(cam, "last_error", "") if cam is not None else ""
            ok = cam is not None and getattr(cam, "backend", None) is not None
            info = (getattr(cam, "info", None) or {}) if ok else {}
            out.append({"name": "Camera %d" % i, "state": "ok" if ok else "error" if err else "idle",
                        "text": info.get("model") or ("open" if ok else err or "opens on first run")})
        lt = st.light
        if lt.enabled:
            out.append({"name": "Light", "state": "error" if lt.error else "ok",
                        "text": lt.error or "%s%s" % (lt.cfg.get("port", ""), (
                            " · %s" % lt.sent_level) if lt.sent_level is not None else "")})
        g = st.barcode
        if g.enabled:
            sc = qb.autoScanner
            state, text = sc.state
            mode = "auto" if g.cfg.get("mode") == "auto" else "manual"
            out.append({"name": "Scanner", "state": {"ok": "ok", "error": "error"}.get(
                            state, "idle"),
                        "text": "%s · %s" % (sc.port, mode) if sc.port else text})
        if qb.line is not None:
            out.append({"name": "Line", "state": "ok",
                        "text": "TCP %s" % getattr(qb.line, "port", "")})
        if (getattr(qb, "xml_cfg", None) or {}).get("enabled"):
            out.append({"name": "XML", "state": "ok", "text": "pickup"})
        return out

    def _tools(self, res):
        tools = []
        for t in res.get("tools", []):
            if t.get("type") == "align":
                continue
            shapes = []
            for g in t.get("graphics", []):
                pts = [list(map(float, p)) for p in g.get("points") or []]
                if g.get("kind") == "rect" and len(pts) == 2:
                    (x0, y0), (x1, y1) = pts
                    pts = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
                elif g.get("kind") not in ("poly", "rect", "line") or len(pts) < 2:
                    continue
                st_ = g.get("status", t.get("status"))
                if g.get("role") == "region" or st_ != "pass" or not any(
                        x.get("role") == "region" for x in t.get("graphics", [])):
                    shapes.append({"pts": pts, "closed": g.get("kind") != "line", "status": st_})
            cap = t.get("caption") or []
            v = t.get("values") or {}
            tools.append({"id": t.get("tool_id"), "status": t.get("status"),
                          "text": cap[0] if cap else (t.get("message") or ""),
                          "message": t.get("message") or "",
                          "ai": v.get("ai_confidence"), "shapes": shapes[:6]})
        return tools

    def state(self):
        qb, st = self.qb, self.qb.station
        c = qb.cycle
        if c is None and qb.last_cycle is not None and qb.last_cycle is not self._seen_cycle \
                and qb.last_cycle.done:
            lc = qb.last_cycle
            self._seen_cycle = lc
            self._remember(lc.code, lc.verdict(), "%d jobs" % lc.total)
        jobs = []
        for j in st.jobs:
            pid = j["pid"]
            src = st.sources.get(pid)
            problem = src.location_problem() if src is not None else "no image source"
            res = st.last.get(pid)
            if problem:
                state = "notset"
            elif c is not None:
                state = {"busy": "busy", "next": "next", "waiting": "waiting",
                         "pass": "pass", "fail": "fail"}[c.state_of(pid)]
            elif pid in qb._job_errors:
                state = "error"
            elif res is not None:
                state = "pass" if res.get("verdict") == "PASS" else "fail"
            else:
                state = "waiting"
            if state not in ("notset",) and pid in qb._job_errors and state in ("next", "error"):
                state = "error"
            jobs.append({"pid": pid, "name": j["name"], "state": state, "problem": problem,
                         "error": qb._job_errors.get(pid, ""),
                         "source": src.describe() if src is not None else "",
                         "source_mode": src.mode if src is not None else "",
                         "ms": (res or {}).get("total_ms") if c is None or state in (
                             "pass", "fail") else None})
        cur = (c.capturing if c is not None and c.capturing else None) or self.last_pid
        if cur is None and c is not None and c.current():
            cur = c.current()["pid"]
        if cur is None and st.jobs:
            cur = st.jobs[0]["pid"]
        show = None
        if cur is not None:
            res = st.last.get(cur)
            p = st.projects.get(cur)
            img = (res or {}).get("input_image")
            ref = getattr(p, "reference", None) if p is not None else None
            shape = img.shape if img is not None else (ref.shape if ref is not None else None)
            show = {"pid": cur, "name": self.job_name(cur),
                    "verdict": (res or {}).get("verdict"),
                    "ms": (res or {}).get("total_ms"),
                    "tools": self._tools(res) if res else [],
                    "image": None if shape is None else {
                        "w": int(shape[1]), "h": int(shape[0]),
                        "key": "%s@%d" % (cur, self.versions.get(cur, 0)),
                        "live": img is not None}}
        board = None
        if c is not None:
            board = {"code": c.code, "taken": c.taken, "total": c.total,
                     "current": (c.current() or {}).get("pid"), "busy": c.busy,
                     "can_undo": c.can_undo()}
        last = qb.last_cycle
        last_board = ({"code": last.code, "verdict": last.verdict(), "total": last.total,
                       "passed": sum(1 for r in last.results.values()
                                     if r.get("verdict") == "PASS")}
                      if last is not None and last.done else None)
        n_ok, n_ng = st.counts.get("accept", 0), st.counts.get("reject", 0)
        g = st.barcode
        return {
            "app": {"name": qb.windowTitle().replace(" - Vision Station", ""),
                    "package": os.path.basename(self.package),
                    "created": (self.manifest or {}).get("created", "")},
            "devices": self._devices(),
            "barcode": {"on": g.enabled, "cycles": self._cycles(),
                        "auto": bool(g.cfg.get("auto_run", True)),
                        "scanner": "auto" if g.cfg.get("mode") == "auto" else "manual"},
            # where the board loop is: Read code > Take jobs > Result > Next board
            "loop": qb.scan_loop(),
            # the last board's XML: written (green), failed, off
            "xml": self._xml(),
            # Settings > General > Appearance: the page follows it
            "theme": self._theme(),
            "running": st.running, "continuous": st.continuous,
            "board": board, "last_board": last_board, "jobs": jobs, "show": show,
            "counts": {"ok": n_ok, "ng": n_ng, "total": n_ok + n_ng,
                       "yield": (100.0 * n_ok / (n_ok + n_ng)) if n_ok + n_ng else None,
                       "cycle_ms": self.last_ms},
            "recent": self.recent,
            "messages": [{"seq": s, "text": t} for s, _tm, t in self.messages[-5:]],
            "time": time.strftime("%H:%M:%S"),
        }

    def picture(self, pid, detail=False):
        """JPEG bytes of the job's last picture (or its reference picture
        before one was taken), at most IMAGE_PX on its longer side -- or
        DETAIL_PX, for a picture zoomed into."""
        import cv2
        v = self.versions.get(pid, 0)
        got = self._jpeg.get((pid, detail))
        if got is not None and got[0] == v:
            return got[1]
        pend = self._pending.pop((pid, detail), None)
        if pend is not None and pend[0] == v:
            try:
                data = pend[1].result(timeout=10)
            except Exception:
                data = None
            if data:
                self._jpeg[(pid, detail)] = (v, data)
                return data
        res = self.qb.station.last.get(pid) or {}
        img = res.get("input_image")
        if img is None:
            p = self.qb.station.projects.get(pid)
            img = getattr(p, "reference", None)
        if img is None:
            return None
        h, w = img.shape[:2]
        k = min(1.0, (DETAIL_PX if detail else IMAGE_PX) / float(max(h, w)))
        if k < 1.0:
            img = cv2.resize(img, (max(1, int(w * k)), max(1, int(h * k))),
                             interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90 if detail else 88])
        if not ok:
            return None
        data = buf.tobytes()
        self._jpeg[(pid, detail)] = (v, data)
        return data

    # -- history ---------------------------------------------------------------------
    def history(self, hours=24, limit=300):
        """Production history, as Vision Station's History page: yield per
        job, the checks rejecting parts most, and the latest runs (newest
        first) with their barcode and where their picture was saved."""
        st = self.qb.station
        hours = float(hours or 0) or None
        jobs, pareto, runs = [], [], []
        for j in st.jobs:
            lg = st.logs.get(j["pid"])
            if lg is None:
                continue
            lg.flush()
            sm = lg.summary(hours)
            jobs.append({"pid": j["pid"], "name": j["name"], "total": sm["total"],
                         "passed": sm["passed"], "failed": sm["failed"],
                         "yield": sm["yield_pct"] if sm["total"] else None,
                         "avg_ms": sm["avg_ms"] if sm["total"] else None})
            for item in lg.pareto(hours):
                pareto.append({"job": j["name"], "check": item["tool_id"],
                               "count": item["count"], "pct": item["pct_of_rejects"]})
            for r in lg.recent(limit, hours):
                path = r.get("image_path") or ""
                if path and not os.path.isabs(path):
                    path = os.path.join(lg.folder, path)
                runs.append({"ts": r.get("ts") or 0, "time": (r.get("iso") or "")[:19]
                             .replace("T", " "), "job": j["name"], "verdict": r["verdict"],
                             "ms": r["total_ms"], "barcode": r.get("barcode") or "",
                             "picture": path if path and os.path.isfile(path) else ""})
        pareto.sort(key=lambda r: -r["count"])
        runs.sort(key=lambda r: -r["ts"])
        tot = sum(j["total"] for j in jobs)
        ok = sum(j["passed"] for j in jobs)
        return {"hours": hours or 0, "jobs": jobs, "pareto": pareto[:12], "runs": runs[:limit],
                "total": tot, "passed": ok, "failed": tot - ok,
                "yield": (100.0 * ok / tot) if tot else None}

    def export_history(self, hours, window=None):
        folder = QFileDialog.getExistingDirectory(window, "Export history to folder")
        if not folder:
            return {"ok": False}
        st = self.qb.station
        out = []
        for j in st.jobs:
            lg = st.logs.get(j["pid"])
            if lg is None:
                continue
            lg.flush()
            name = "".join(c if c.isalnum() or c in "-_" else "_" for c in j["name"])
            path = os.path.join(folder, "%s_history.csv" % name)
            lg.export_csv(path, float(hours or 0) or None)
            out.append(path)
        self._message("History exported: %d file(s) in %s" % (len(out), folder))
        return {"ok": True, "files": out}

    # -- commands -------------------------------------------------------------------
    def command(self, name, arg, window=None):
        qb = self.qb
        if name == "scan_now":
            return {"ok": bool(qb.scan_now())}
        if name == "history_export":
            return self.export_history(arg, window)
        if name == "open_picture":
            if arg and os.path.isfile(arg):
                from PySide6.QtGui import QDesktopServices
                QDesktopServices.openUrl(QUrl.fromLocalFile(arg))
                return {"ok": True}
            return {"ok": False, "message": "the picture is not there any more"}
        if name == "scan":
            return {"ok": bool(qb.barcode_scanned(arg))}
        if name == "capture":
            if qb._cycle_open():
                return {"ok": bool(qb.capture_next())}
            qb.run_once()
            return {"ok": True}
        if name == "continuous":
            on = not qb.station.continuous
            qb.aRunCont.setChecked(on)
            qb.toggle_continuous()
            return {"ok": True, "on": on}
        if name == "rescan":
            return {"ok": bool(qb.read_again())}
        if name == "undo":
            return {"ok": bool(qb.undo_last_job())}
        if name == "cancel":
            return {"ok": bool(qb.cancel_board(ask=False))}
        if name == "settings":
            qb.show_settings(arg or "general")
            return {"ok": True}
        if name == "show":
            if arg in qb.station.projects:
                self.last_pid = arg
            return {"ok": True}
        if name == "source_folder":
            return self.change_source(arg, "folder", window)
        if name == "source_camera":
            pid, _, n = arg.partition("|")
            return self.change_source(pid, "camera", window, int(n or 0))
        return {"ok": False, "message": "unknown command %s" % name}

    def change_source(self, pid, kind, window=None, camera=0):
        """The job's pictures from a folder of this PC, or a camera: kept
        with this package's copy on this PC."""
        st = self.qb.station
        src, p = st.sources.get(pid), st.projects.get(pid)
        if src is None or p is None:
            return {"ok": False, "message": "no such job"}
        if kind == "folder":
            start = src.folder if os.path.isdir(src._abs(src.folder or "")) else ""
            folder = QFileDialog.getExistingDirectory(
                window, "Folder of %s's pictures" % self.job_name(pid), start)
            if not folder:
                return {"ok": False}
            # a job folder stays a job folder (each picture deleted once taken)
            consume = src.consume if src.mode == "folder" else True
            feed = False
            if consume:
                cam = src.camera_index
                feed = QMessageBox.question(
                    window, "Pictures for %s" % self.job_name(pid),
                    ("Should camera %d save its picture in this folder when you press "
                     "Capture?" % cam) + NL + NL +
                    "Yes: the camera takes the picture, it is saved in the folder and "
                    "inspected from there, then deleted." + NL +
                    "No: another program puts the pictures there; the job takes each one "
                    "as it lands.",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.Yes if (src.fed_by_camera() or src.mode != "folder")
                    else QMessageBox.No) == QMessageBox.Yes
            src.use_folder(folder, consume=consume, camera_feed=feed)
        else:
            src.stop_camera()
            src.mode, src.camera_index = "camera", int(camera)
        p.spec["image_source"] = src.to_spec()
        self.V.write_recipe_keys(p.path, {"image_source": p.spec["image_source"]})
        self.qb._job_errors.pop(pid, None)
        self._message("%s: pictures now from %s" % (self.job_name(pid), src.describe()))
        return {"ok": True}

    def close(self):
        self._encoder.shutdown(wait=False, cancel_futures=True)
        try:
            self.qb.dirty.clear()
            self.qb.close()
        except Exception as e:
            print("[result] %s" % e)


# ================================================================ the page's side
class Bridge(QObject):
    def __init__(self, window):
        super().__init__(window)
        self.window = window

    @Slot(result=str)
    def state(self):
        host = self.window.host
        if host is None:
            return json.dumps({"app": None, "error": self.window.open_error,
                               "time": time.strftime("%H:%M:%S")})
        try:
            txt = json.dumps(host.state(), default=str)
            self._last_good = txt
            return txt
        except Exception as e:
            # never blank the screen: one bad read (a run changing what was
            # being read) used to answer "no application", and the page
            # flashed its welcome card for a poll
            print("[result] state: %s" % e)
            good = getattr(self, "_last_good", None)
            return good if good else json.dumps({"app": None, "error": "state: %s" % e})

    @Slot(str, result=str)
    def history(self, hours):
        host = self.window.host
        if host is None:
            return json.dumps({"jobs": [], "runs": [], "pareto": []})
        try:
            return json.dumps(host.history(hours), default=str)
        except Exception as e:
            return json.dumps({"jobs": [], "runs": [], "pareto": [], "error": str(e)})

    @Slot(str, result=str)
    def picture(self, pid):
        """The job's picture as a data: URL ('' when it has none)."""
        return self._picture(pid, False)

    @Slot(str, result=str)
    def detail(self, pid):
        """The same at the camera's resolution: the operator zoomed in."""
        return self._picture(pid, True)

    def _picture(self, pid, detail):
        import base64
        host = self.window.host
        data = host.picture(pid, detail) if host is not None else None
        return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii") if data else ""

    @Slot(str, str, result=str)
    def command(self, name, arg):
        if name == "open":
            self.window.open_package()
            return json.dumps({"ok": True})
        if name == "fullscreen":
            w = self.window
            w.showNormal() if w.isFullScreen() else w.showFullScreen()
            return json.dumps({"ok": True})
        host = self.window.host
        if host is None:
            return json.dumps({"ok": False, "message": "no package open"})
        try:
            return json.dumps(host.command(name, arg, self.window), default=str)
        except Exception as e:
            return json.dumps({"ok": False, "message": str(e)})


class ResultWindow(QMainWindow):
    def __init__(self, package=None):
        super().__init__()
        from PySide6.QtWebChannel import QWebChannel
        from PySide6.QtWebEngineWidgets import QWebEngineView
        self.setWindowTitle("Vision Result")
        self.resize(1600, 960)
        self.host = None
        self.open_error = ""
        self.view = QWebEngineView(self)
        self.setCentralWidget(self.view)
        self.channel = QWebChannel(self.view.page())
        self.bridge = Bridge(self)
        self.channel.registerObject("vs", self.bridge)
        self.view.page().setWebChannel(self.channel)
        if package:
            self.load(package)
        self.view.setUrl(QUrl.fromLocalFile(os.path.join(WEB, "index.html")))

    def load(self, package):
        try:
            self.host = Host(package)
            settings().setValue("last_package", os.path.abspath(package))
            self.setWindowTitle("%s - Vision Result" % self.host.state()["app"]["name"])
        except Exception as e:
            self.host = None
            self.open_error = "%s could not be opened: %s" % (os.path.basename(package), e)
            print("[result] %s" % self.open_error)

    def open_package(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open application package", "",
                                              "Vision Station package (*.vsp)")
        if not path:
            return
        if self.host is not None:
            c = self.host.qb.cycle
            if c is not None and not c.done and QMessageBox.question(
                    self, "Open package", "Board %s is not finished. Open another package and "
                    "drop it?" % c.code) != QMessageBox.Yes:
                return
        self.switch_package(path)

    def switch_package(self, path):
        """The open package closed -- camera, light and scanner let go --
        and the new one opened in this window. It used to start the program
        again and close this one: the window closed and opened twice, and
        the new one asked for COM7 while the old one still held it (12-10:
        'Access is denied')."""
        old, self.host = self.host, None
        if old is not None:
            try:
                old.close()
            except Exception as e:
                print("[result] %s" % e)
        QApplication.processEvents()
        self.open_error = ""
        self.load(path)
        return self.host is not None

    def keyPressEvent(self, e):
        from PySide6.QtCore import Qt
        if e.key() == Qt.Key_F11:
            self.showNormal() if self.isFullScreen() else self.showFullScreen()
            return
        super().keyPressEvent(e)

    def closeEvent(self, e):
        if self.host is not None:
            self.host.close()
        super().closeEvent(e)


def main(argv=None):
    argv = list(sys.argv if argv is None else argv)
    try:
        from vision_station.core import system_profile
        system_profile.apply_device()
    except Exception as e:
        print("[startup] PC not profiled: %s" % e)
    from vision_station.ui.main_window import _crash_log, apply_theme
    from vision_station import paths
    paths.first_run()
    _crash_log()
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("VisionStation.Result")
        except Exception:
            pass
    app = QApplication.instance() or QApplication(argv)
    app.setApplicationName("Vision Result")
    from vision_station.results_app import logo
    app.setWindowIcon(logo.icon())
    apply_theme(app)
    package = next((a for a in argv[1:] if a.lower().endswith(".vsp")), None)
    if package is None:
        last = settings().value("last_package", "")
        package = last if last and os.path.isfile(last) else None
    w = ResultWindow(package)
    w.showMaximized()
    return app.exec()
