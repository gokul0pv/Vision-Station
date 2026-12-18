"""What the Inspect view shows, as data for Qt Quick.

StationModel: the board's state, the words and the one button for the next
step, the shift's figures and the devices. SidesModel: one row per side of
the board. FailuresModel: the failed checks, lowest margin first.

`bind(qb)` follows the window: the board cycle (`_show_cycle`), results and
runs from the station, the counts and the device timer. Every property
notifies through one `changed` signal, emitted only when something did
change -- at rest nothing is redrawn.
"""
import collections
import re
from urllib.parse import quote

from PySide6.QtCore import (Property, QAbstractListModel, QByteArray, QModelIndex, QObject,
                            QRectF, Qt, Signal, Slot)

_NUM = re.compile(r"-?\d+(?:\.\d+)?")
LAST_BOARDS = 36


class _ListModel(QAbstractListModel):
    ROLES = ()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._rows = []

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self._rows)

    def roleNames(self):
        return {Qt.UserRole + i: QByteArray(name.encode()) for i, name in enumerate(self.ROLES)}

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid() or not (0 <= index.row() < len(self._rows)):
            return None
        i = role - Qt.UserRole
        if 0 <= i < len(self.ROLES):
            return self._rows[index.row()].get(self.ROLES[i])
        return None

    def set_rows(self, rows):
        if rows == self._rows:
            return False
        if len(rows) == len(self._rows):
            self._rows = rows
            if rows:
                self.dataChanged.emit(self.index(0, 0), self.index(len(rows) - 1, 0))
        else:
            self.beginResetModel()
            self._rows = rows
            self.endResetModel()
        return True

    def rows(self):
        return list(self._rows)


class SidesModel(_ListModel):
    ROLES = ("name", "state", "sub", "timeText", "progress",
             "pid", "photoUrl", "photoWidth", "isReference")


class FailuresModel(_ListModel):
    ROLES = ("name", "where", "value", "limit", "margin", "cropUrl", "box", "pid")


class PassesModel(_ListModel):
    """The good checks where they were found, while Settings > Results >
    OK labels on every check is on."""
    ROLES = ("name", "box", "pid")


def _checks(n):
    return "%d check%s" % (n, "" if n == 1 else "s")


def _margin(value, limit):
    """How close a failed check came to passing, 0 (nowhere) to 1 (just
    missed): the measured value against its limit."""
    v, lim = _NUM.findall(value or ""), _NUM.findall(limit or "")
    if not v or not lim:
        return 0.0
    v, lim = float(v[0]), float(lim[0])
    if (limit or "").startswith("min"):
        m = v / lim if lim > 0 else 0.0
    elif (limit or "").startswith("max"):
        m = lim / v if v > 0 else 0.0
    else:
        return 0.0
    return max(0.0, min(1.0, m))


def _fault_box(tres):
    """The failed check's box in image pixels, from its drawn graphics."""
    pts = []
    for g in tres.get("graphics") or []:
        if g.get("status") in (None, "fail"):
            pts.extend(g.get("points") or [])
    if not pts:
        for g in tres.get("graphics") or []:
            pts.extend(g.get("points") or [])
    pts = [p for p in pts if isinstance(p, (list, tuple)) and len(p) >= 2]
    if not pts:
        return QRectF()
    xs, ys = [float(p[0]) for p in pts], [float(p[1]) for p in pts]
    return QRectF(min(xs), min(ys), max(1.0, max(xs) - min(xs)), max(1.0, max(ys) - min(ys)))


class StationModel(QObject):
    changed = Signal()
    faultFocus = Signal(int)

    def __init__(self, qb, parent=None):
        super().__init__(parent)
        self.qb = qb
        self.sides = SidesModel(self)
        self.failures = FailuresModel(self)
        self.passes = PassesModel(self)
        self._v = {}
        self._compact = False
        self._versions = collections.defaultdict(int)     # pid -> result number
        self._boards = collections.deque(maxlen=LAST_BOARDS)
        self._cycles = collections.deque(maxlen=LAST_BOARDS)
        self._seen_board = None
        self._meta = ""
        self._ok = self._ng = 0              # boards this shift (History counts inspections)

    # ---- properties -----------------------------------------------------
    def _p(name, kind, default, _sig=changed):
        return Property(kind, lambda self: self._v.get(name, default), notify=_sig)

    state = _p("state", str, "ready")
    boardCode = _p("boardCode", str, "")
    scanning = _p("scanning", bool, False)
    activeIndex = _p("activeIndex", int, 0)
    activeName = _p("activeName", str, "")
    activePid = _p("activePid", str, "")
    title = _p("title", str, "")
    subtitle = _p("subtitle", str, "")
    nextText = _p("nextText", str, "")
    buttonText = _p("buttonText", str, "")
    buttonKey = _p("buttonKey", str, "")
    buttonEnabled = _p("buttonEnabled", bool, True)
    progress = _p("progress", float, 0.0)
    expectedMs = _p("expectedMs", float, 0.0)
    okCount = _p("okCount", int, 0)
    ngCount = _p("ngCount", int, 0)
    yieldPct = _p("yieldPct", float, 0.0)
    avgCycleS = _p("avgCycleS", float, 0.0)
    lastBoards = _p("lastBoards", "QVariantList", [])
    devices = _p("devices", "QVariantList", [])
    engineNote = _p("engineNote", str, "")
    activeVersion = _p("activeVersion", int, 0)
    imageKind = _p("imageKind", str, "stage")
    imageW = _p("imageW", int, 0)
    imageH = _p("imageH", int, 0)
    canUndo = _p("canUndo", bool, False)
    canCancel = _p("canCancel", bool, False)
    sideCount = _p("sideCount", int, 0)
    activeFailCount = _p("activeFailCount", int, 0)
    metaText = _p("metaText", str, "")
    okTags = _p("okTags", bool, False)
    okColour = _p("okColour", str, "#1F6FFF")
    ngColour = _p("ngColour", str, "#FF2A2A")
    del _p

    def _get_compact(self):
        return self._compact

    def _set_compact(self, on):
        if bool(on) != self._compact:
            self._compact = bool(on)
            self.changed.emit()

    compact = Property(bool, _get_compact, _set_compact, notify=changed)

    def _sides_prop(self):
        return self.sides

    def _failures_prop(self):
        return self.failures

    def _passes_prop(self):
        return self.passes

    sidesModel = Property(QObject, _sides_prop, constant=True)
    failuresModel = Property(QObject, _failures_prop, constant=True)
    passesModel = Property(QObject, _passes_prop, constant=True)

    # ---- actions --------------------------------------------------------
    @Slot()
    def primary(self):
        qb, s = self.qb, self._v.get("state", "ready")
        if s == "inspecting":
            return
        if s in ("ready", "accept", "reject") and qb.station.barcode.enabled:
            qb.scan_now()
        else:
            qb.run_once()                        # the board's next side, or a run

    @Slot()
    def undo(self):
        self.qb.undo_last_job()

    @Slot()
    def cancel(self):
        self.qb.cancel_board()

    @Slot(int)
    def jumpToFault(self, i):
        self.faultFocus.emit(int(i))

    # ---- following the window --------------------------------------------
    def _result(self, pid, _res):
        self._versions[pid] += 1
        self.refresh()

    def version(self, pid):
        return self._versions[pid]

    def reset(self):
        """More > Reset counts: the shift strip starts again too."""
        self._ok = self._ng = 0
        self._boards.clear()
        self._cycles.clear()
        self.refresh()

    def bump(self, pid):
        """The side's sharp picture is ready: a new URL, so QML loads it."""
        self._versions[pid] += 1
        self.refresh()

    def _cycle_mode(self):
        qb = self.qb
        try:
            return bool(qb._cycles_on() or qb._sides_one_by_one())
        except Exception:
            return False

    def _board(self):
        """(results {pid: result}, finished cycle or None) of the last board
        or run, or (None, None)."""
        qb, st = self.qb, self.qb.station
        last = qb.last_cycle
        if last is not None and last.done:
            return dict(last.results), last
        if not self._cycle_mode() and qb.cycle is None:
            res = {j["pid"]: st.last[j["pid"]] for j in st.jobs if j["pid"] in st.last}
            if res:
                return res, None
        return None, None

    def _note_board(self, results, cycle):
        """A board just finished: its verdict and time into the strip."""
        # a run without a board cycle is known by its results themselves:
        # by version numbers, a sharp picture landing (bump) was a new board
        key = id(cycle) if cycle is not None else tuple(
            (pid, id(results[pid])) for pid in sorted(results))
        if key == self._seen_board or not results:
            return
        self._seen_board = key
        good = all(r.get("verdict") == "PASS" for r in results.values())
        self._boards.append(good)
        if good:
            self._ok += 1
        else:
            self._ng += 1
        if cycle is not None and cycle.finished:
            self._cycles.append(max(0.0, cycle.finished - cycle.started))
        else:
            self._cycles.append(max(r.get("total_ms", 0.0) for r in results.values()) / 1000.0)
        import time
        self._meta = "%s\ncycle %.1f s" % (time.strftime("%H:%M:%S"), self._cycles[-1])

    def refresh(self):
        qb, st = self.qb, self.qb.station
        jobs = list(st.jobs)
        names = [j["name"] for j in jobs]
        pids = [j["pid"] for j in jobs]
        barcode = bool(st.barcode.enabled)
        c = qb.cycle
        shown = c if c is not None else (qb.last_cycle if qb.last_cycle is not None
                                          and qb.last_cycle.done else None)
        v = {"boardCode": shown.label if shown is not None else "",
             "scanning": bool(st.barcode.enabled),
             "engineNote": getattr(st, "engine_note", "") or ""}
        first = names[0] if names else ""
        ntools = {pid: len((st.projects[pid].spec.get("tools") or []))
                  if pid in st.projects else 0 for pid in pids}
        results, done_cycle = self._board()
        side_rows, fail_rows, pass_rows = [], [], []
        # Settings > Results: OK labels on every check, and the OK / NG
        # colours every result is drawn in (the job's frame too)
        from vision_station.core import annotate as _look
        ok_tags = bool((getattr(st.result_images, "cfg", None) or {}).get("ok_tags", False))
        v.update(okTags=ok_tags, okColour=_look.STYLE["ok"], ngColour=_look.STYLE["ng"])

        if st.running:
            busy = c.capturing if c is not None and c.busy else None
            if busy is None:
                out = getattr(st, "_outstanding", {}).get(getattr(st, "_seq", 0), set())
                busy = next((p for p in pids if p in out), pids[0] if pids else None)
            idx = pids.index(busy) if busy in pids else 0
            name = names[idx] if names else ""
            v.update(state="inspecting", activeIndex=idx, activeName=name, activePid=busy or "",
                     title=name, subtitle="%s · inspecting" % _checks(ntools.get(busy, 0)),
                     nextText="Keep the board in place.",
                     buttonText="Inspecting…", buttonKey="", buttonEnabled=False,
                     expectedMs=float((st.last.get(busy) or {}).get("total_ms") or 0.0))
            if c is not None and c.index + 1 < c.total:
                v["nextText"] = ("Keep the board in place. %s is asked for when %s is done."
                                 % (names[c.index + 1], name))
        elif c is not None and not c.done:
            idx = c.index
            side = names[idx] if idx < len(names) else ""
            pid = pids[idx] if idx < len(pids) else ""
            err = qb._job_errors.get(pid) if hasattr(qb, "_job_errors") else None
            v.update(activeIndex=idx, activeName=side, activePid=pid,
                     buttonText="Capture %s" % side, buttonKey="F5", buttonEnabled=True,
                     nextText="Place %s on the fixture. The picture is taken when you press "
                              "Capture." % side)
            if err:
                v.update(state="error", title="No picture", subtitle=str(err))
            elif c.taken == 0:
                v.update(state="turn", title="Place the board",
                         subtitle="%s side up, then Capture." % side)
            else:
                v.update(state="turn", title="Turn the board",
                         subtitle="%s side up, then Capture." % side)
        elif results:
            self._note_board(results, done_cycle)
            ok = all(r.get("verdict") == "PASS" for r in results.values())
            nxt = ("Scan next board", "F6") if barcode else ("Run next board", "F5")
            # the last side's picture on the stage (a reject moves it to the
            # failed side below); with none set the stage stayed black
            v.update(activeIndex=max(0, len(pids) - 1), buttonText=nxt[0], buttonKey=nxt[1],
                     buttonEnabled=True, activePid=pids[-1] if pids else "",
                     activeName=names[-1] if names else "")
            if ok:
                k = sum(len(r.get("tools") or []) for r in results.values())
                v.update(state="accept", title="ACCEPT",
                         subtitle="Every side passed · %s" % _checks(k),
                         nextText=("Take the board away and scan the next one." if barcode else
                                   "Take the board away; press Run for the next one."))
            else:
                bad = next(p for p in pids if p in results
                           and results[p].get("verdict") != "PASS")
                side = names[pids.index(bad)]
                # every bad side named: "Front failed 4 of 78 checks, back 1 of 12"
                parts = []
                for p in pids:
                    r = results.get(p)
                    if r is None or r.get("verdict") == "PASS":
                        continue
                    ts = r.get("tools") or []
                    nf = sum(1 for t in ts if t.get("status") != "pass")
                    parts.append((names[pids.index(p)], nf, len(ts)))
                sub = "%s failed %d of %s" % (parts[0][0], parts[0][1], _checks(parts[0][2]))
                if len(parts) > 1:
                    sub += ", " + ", ".join("%s %d of %d" % q for q in parts[1:])
                v.update(state="reject", title="REJECT", activeIndex=pids.index(bad),
                         activeName=side, activePid=bad,
                         subtitle=sub,
                         nextText=("Put the board on the reject rack, then scan the next one. "
                                   "Placed wrong? Undo and capture %s again." % side))
        else:
            one_by_one = self._cycle_mode()
            if barcode:
                v.update(state="ready", title="Scan the board",
                         subtitle="Hold the label under the reader. %s is taken first." % first,
                         nextText="The board starts as soon as a valid code is read.",
                         buttonText="Scan now", buttonKey="F6", buttonEnabled=True)
            else:
                v.update(state="ready", title="Ready",
                         subtitle=("Place %s and press Run." % first if one_by_one else
                                   "Place the board and press Run."),
                         nextText="%s is taken first." % first if one_by_one else "",
                         buttonText=("Run %s" % first) if one_by_one else "Run",
                         buttonKey="F5", buttonEnabled=bool(jobs))
            v.setdefault("activeIndex", 0)
            v.setdefault("activeName", first)
            v.setdefault("activePid", pids[0] if pids else "")

        # the sides
        from vision_station.ui import simple_view as simple
        board_res = results or {}
        for i, (pid, name) in enumerate(zip(pids, names)):
            # A pending or undone side must never inherit the previous board.
            res = c.results.get(pid) if c is not None else board_res.get(pid)
            if c is not None and not c.done:
                state = {"pass": "pass", "fail": "fail", "busy": "now", "next": "turn",
                         "waiting": "wait"}[c.state_of(pid)]
            elif st.running and v.get("activePid") == pid:
                state = "now"
            elif res is not None:
                state = "pass" if res.get("verdict") == "PASS" else "fail"
            else:
                state = "wait"
            tools = (res or {}).get("tools") or []
            ms = float((res or {}).get("total_ms") or 0.0)
            sub = {"pass": ("%.1f s · " % (ms / 1000.0) if ms >= 50 else "") + _checks(len(tools)),
                   "fail": "failed %d of %d" % (sum(1 for t in tools if t.get("status") != "pass"),
                                                len(tools)),
                   "now": "inspecting", "turn": "place this side up", "wait": "waiting"}[state]
            photo = (res or {}).get("input_image")
            reference = photo is None
            if reference:
                photo = getattr(st.projects.get(pid), "reference", None)
            url = ""
            if photo is not None:
                url = "image://station/%s/%d/%s" % (
                    quote(pid, safe=""), self._versions[pid], "reference" if reference else "stage")
            side_rows.append({"name": name, "state": state, "sub": sub, "pid": pid,
                              "photoUrl": url, "isReference": reference,
                              "photoWidth": int(photo.shape[1]) if photo is not None else 0,
                              "timeText": "%.1f s" % (ms / 1000.0) if res and ms >= 50 else "",
                              "progress": 0.0})
            # its good checks, when asked for (never on the teach picture)
            if ok_tags and res is not None and not reference:
                spec_tools = (st.projects[pid].spec.get("tools") if pid in st.projects else []) or []
                byid = {t["id"]: t for t in spec_tools}
                for tres in res.get("tools") or []:
                    if tres.get("status") != "pass":
                        continue
                    box = _fault_box(tres)
                    if box.isEmpty():
                        continue
                    t = byid.get(tres.get("tool_id"))
                    cname = simple.short_name(t) if t else str(tres.get("tool_id", "?"))
                    pass_rows.append({"name": cname, "box": box, "pid": pid})
            # its failed checks
            if res is not None and res.get("verdict") != "PASS":
                spec_tools = (st.projects[pid].spec.get("tools") if pid in st.projects else []) or []
                for tres in res.get("tools") or []:
                    if tres.get("status") == "pass":
                        continue
                    row = simple.reason_rows({"tools": [tres]}, spec_tools)
                    cname, value, limit = row[0] if row else (tres.get("tool_id", "?"), "", "")
                    fail_rows.append({"name": cname, "where": name, "value": value,
                                      "limit": limit, "margin": _margin(value, limit),
                                      "box": _fault_box(tres), "pid": pid})
        fail_rows.sort(key=lambda r: r["margin"])
        for i, r in enumerate(fail_rows):
            r["cropUrl"] = "image://station/%s/%d/crop/%d" % (
                quote(r["pid"], safe=""), self._versions[r["pid"]], i)

        # the picture on the stage: the side's result, or its teach picture
        # while the board is placed for it
        ap = v.get("activePid", "")
        kind = "reference" if v.get("state") in ("ready", "turn", "error") else "stage"
        img = None if kind == "reference" else (st.last.get(ap) or {}).get("input_image")
        if img is None:
            img = getattr(st.projects.get(ap), "reference", None)
        v.update(activeVersion=self._versions[ap] if ap else 0, imageKind=kind,
                 imageW=int(img.shape[1]) if img is not None else 0,
                 imageH=int(img.shape[0]) if img is not None else 0,
                 canUndo=bool(c is not None and c.can_undo() and not st.running),
                 canCancel=bool(c is not None and not c.done and not c.busy),
                 sideCount=len(pids),
                 # the badge over the picture: this side's failures only
                 activeFailCount=sum(1 for r in fail_rows if r["pid"] == ap))
        if v.get("state") in ("accept", "reject"):
            v["metaText"] = self._meta

        # the shift
        # boards, not sides: one bad two-sided board is one NG (the station's
        # own counts, per inspection, stay in History)
        acc, rej = self._ok, self._ng
        v.update(okCount=int(acc), ngCount=int(rej),
                 yieldPct=(100.0 * acc / (acc + rej)) if acc + rej else 0.0,
                 lastBoards=list(self._boards),
                 avgCycleS=(sum(self._cycles) / len(self._cycles)) if self._cycles else 0.0)
        try:
            v["devices"] = [{"key": k, "name": label, "ok": state == "ok", "state": state,
                             "detail": detail} for k, _icon, label, state, detail
                            in qb.device_states()]
        except Exception:
            v["devices"] = []

        changed = (self.sides.set_rows(side_rows) | self.failures.set_rows(fail_rows)
                   | self.passes.set_rows(pass_rows))
        if v != self._v:
            self._v = v
            changed = True
        if changed:
            self.changed.emit()


def bind(qb):
    """A StationModel following this window."""
    m = StationModel(qb)
    st = qb.station

    def wrap(name):
        orig = getattr(qb, name)

        def wrapped(*a, **k):
            out = orig(*a, **k)
            m.refresh()
            return out
        setattr(qb, name, wrapped)
    for name in ("_show_cycle", "_refresh_counts", "_refresh_devices", "_refresh_banner"):
        if hasattr(qb, name):
            wrap(name)
    # More > Reset counts clears it (QuickBuild.reset_counts): the menu's
    # action holds the method itself, so a wrapper here would never run
    qb.inspect_model = m
    st.jobResult.connect(m._result)
    st.runFinished.connect(m.refresh)
    st.runError.connect(lambda *_a: m.refresh())
    # Settings > Results: OK labels and the OK / NG colours, shown at once
    ri = st.result_images
    orig_configure = ri.configure

    def configure(*a, **k):
        out = orig_configure(*a, **k)
        m.refresh()
        return out
    ri.configure = configure
    import weakref
    from shiboken6 import isValid
    from vision_station.core import annotate as _look
    ref = weakref.ref(m)

    def look_changed():
        mm = ref()
        if mm is None or not isValid(mm) or not isValid(mm.qb):
            return                                 # a closed window's model: nothing
        mm.refresh()
    _look.on_look_changed(look_changed)
    m.refresh()
    return m
