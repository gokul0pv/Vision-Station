"""Records what the job editor and the tool editor work out - rows, words,
order, what is enabled - for crates/vs-win-editor/tests/python.rs.

    .check/qt/bin/python tools/record_win_editor.py <Python app's folder> <out folder> [seed]

Writes sheet.jsonl (PropertySheet of every check type) and editor.jsonl (the
real windows, offscreen, on a copy of the demo project)."""
import json
import os
import random
import shutil
import sys
import tempfile

os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["VS_ENGINE"] = "thread"
os.environ["VS_INSPECT_QUICK"] = "0"
SRC, OUT = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
R = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 1223)
sys.path.insert(0, SRC)
sys.dont_write_bytecode = True
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".check", "nocamera"))
import nocamera  # noqa: F401  no camera by number is ever opened, whatever is run
import numpy as np
from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QLabel, QLineEdit,
                               QPushButton, QSpinBox)

app = QApplication([])
from vision_station.core.schema import LABELS, SCHEMA, defaults
from vision_station.ui import main_window as V
from vision_station.ui import classic_window as C

clone = lambda v: json.loads(json.dumps(v))
rows = []


def put(kind, **k):
    rows.append(json.dumps(dict(kind=kind, **k), default=str))


def flush(name):
    with open(os.path.join(OUT, name + ".jsonl"), "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")
    print(name, len(rows))
    rows.clear()


# ------------------------------------------------------------------ property sheet
def field(w):
    d = {"enabled": w.isEnabled(), "tip": w.toolTip()}
    if isinstance(w, QCheckBox):
        d.update(is_="check", text=w.text(), on=w.isChecked())
    elif isinstance(w, (QSpinBox, QDoubleSpinBox)):
        d.update(is_="number", value=w.value(), min=w.minimum(), max=w.maximum(), step=w.singleStep(),
                 decimals=w.decimals() if isinstance(w, QDoubleSpinBox) else 0)
    elif isinstance(w, QComboBox):
        d.update(is_="choice", choices=[w.itemText(i) for i in range(w.count())], index=w.currentIndex())
    elif isinstance(w, QLineEdit):
        d.update(is_="text", text=w.text(), placeholder=w.placeholderText(), bad=bool(w.property("invalid")))
    elif isinstance(w, QPushButton):
        d.update(is_="link", text=w.text())
    return d


def sheet(s):
    out = []
    f = s.form
    for i in range(f.rowCount()):
        lab, w = f.itemAt(i, f.ItemRole.LabelRole), f.itemAt(i, f.ItemRole.FieldRole)
        w = w.widget()
        if isinstance(w, QLabel):
            out[-1]["help"] = w.text()
            continue
        out.append(dict(field(w), label=lab.widget().text() if lab and lab.widget() else "", help=""))
    region = {"roi": [x.value() for x in (s.rx, s.ry, s.rw, s.rh)], "angle": s.rangle.value(), "shape": s.rshape.currentIndex(),
              "captures": [s.rcapture.itemText(i) for i in range(s.rcapture.count())], "capture": s.rcapture.currentIndex()}
    t = s.resultTab
    return {"title": s.header.text(), "about": s.desc.text(), "rows": out, "region": region,
            "readings": [[t.item(i, 0).text(), t.item(i, 1).text()] for i in range(t.rowCount())]}


def value(row):
    key, _lab, kind, dv, extra = row
    if kind == "int":
        return R.choice([dv, R.randint(int(extra[0]), int(min(extra[1], extra[0] + 5000))), int(extra[1]) + 7, int(extra[0]) - 3, float(extra[0]) + .7, None, True])
    if kind == "float":
        return R.choice([dv, R.uniform(extra[0], extra[1]), extra[1] + 5, extra[0] - 1, R.randint(0, 5), None, round(R.uniform(extra[0], extra[1]), 6)])
    if kind == "bool":
        return R.choice([True, False, 1, 0, None])
    if kind == "choice":
        return R.choice(list(extra) + ["nothing like it", None])
    if kind == "toolref":
        return R.choice(["", None, "line_1", "circle_2", "gone_3", "presence_1"])
    if kind in ("strlist", "intlist", "boollist"):
        return R.choice([[], ["red", "grün", "a\"b"], [1, 2.5, -3], [True, False], None, "text"])
    return R.choice([dv, "", None, "a b", 12, 1.5, True, "ä \"q\" \\ /", {"a": [1, "é"]}])


RECIPE = [{"id": "line_1", "type": "find_line", "params": {}}, {"id": "presence_1", "type": "presence", "params": {}},
          {"id": "circle_2", "type": "find_circle", "params": {}}, {"id": "me_1", "type": "", "params": {}},
          {"id": "line_9", "type": "find_line", "params": {}}]


def params(ty):
    p = {} if R.random() < .1 else defaults(ty)
    for row in SCHEMA.get(ty, []):
        if R.random() < .45:
            p[row[0]] = value(row)
        elif R.random() < .1:
            p.pop(row[0], None)
    if R.random() < .7:
        p["roi"] = R.choice([[R.randint(-5, 900) for _ in range(4)], [1.7, 2.2, 30, 40], [], None, [5, 6, 200000, 9]])
    if R.random() < .6:
        p["angle"] = R.choice([0, 12.345678, -190.0, 350.0, None, R.uniform(-180, 180)])
    p["shape"] = R.choice(["rect", "ellipse", "polygon", None, "", "odd"])
    p["capture"] = R.choice(["default", "image_process_1", "gone", None, ""])
    for k in ("enabled", "critical"):
        if R.random() < .3:
            p[k] = R.choice([True, False, 0, 1])
    return p


def edits(s, t, seen):
    """Entries as a person makes them; what the check holds after each."""
    out = []
    for _ in range(R.randint(2, 6)):
        fields = [(i, f) for i in range(s.form.rowCount()) for f in [s.form.itemAt(i, s.form.ItemRole.FieldRole).widget()] if not isinstance(f, QLabel)]
        n = R.randrange(len(fields) + 3)
        before = seen[0]
        if n >= len(fields):
            w = R.choice([s.rx, s.rw, s.rangle, s.rshape, s.rcapture])
            what = {s.rx: "x", s.rw: "w", s.rangle: "angle", s.rshape: "shape", s.rcapture: "capture"}[w]
            if what in ("shape", "capture"):
                v = R.randrange(max(1, w.count()))
                w.setCurrentIndex(v)
            else:
                v = R.choice([3, 40.25, 200, -7, 100001.0, 12.349])
                w.setValue(v if what == "angle" else int(v))
                v = v if what == "angle" else int(v)
            step = {"region": what, "value": v}
        else:
            at = [f for _i, f in fields].index(fields[n][1])
            w = fields[n][1]
            step = {"row": at}
            if isinstance(w, QCheckBox):
                if not w.isEnabled():
                    continue
                w.setChecked(not w.isChecked())
                step["value"] = w.isChecked()
            elif isinstance(w, (QSpinBox, QDoubleSpinBox)):
                v = R.choice([w.minimum(), w.maximum(), w.value(), w.value() + w.singleStep(), R.uniform(w.minimum(), min(w.maximum(), 1e5))])
                v = int(v) if isinstance(w, QSpinBox) else float(v)
                w.setValue(v)
                step["value"] = v
            elif isinstance(w, QComboBox):
                v = R.randrange(w.count())
                w.setCurrentIndex(v)
                step["value"] = v
            elif isinstance(w, QLineEdit):
                v = R.choice(["", " a b ", "[1, 2", "[1,2,3]", '["x", "é"]', "{\"a\":1}", "12", w.text(), "[true]", "null"])
                w.setText(v)
                w.editingFinished.emit()
                step["value"] = v
            else:
                w.click()
                step["value"] = None
        out.append(dict(step, params=clone(t["params"]), changed=seen[0] != before, sheet=sheet(s)))
    return out


def sheets():
    for ty in sorted(SCHEMA) + ["no_such"]:
        for n in range(14):
            simple, show_all = [(False, False), (True, False), (True, True)][n % 3]
            p = defaults(ty) if n < 3 else params(ty)
            t = {"id": "me_1", "type": ty, "params": p}
            s = C.PropertySheet()
            seen = [0]
            s.changed.connect(lambda: seen.__setitem__(0, seen[0] + 1))
            s.recipe = [dict(x, type=ty) if x["id"] == "me_1" else x for x in clone(RECIPE)]
            s.simple, s.show_all = simple, show_all
            caps = R.choice([["default"], ["default", "image_process_1"], []])
            if caps:
                s.set_captures(caps)
            start = clone(t)
            try:
                s.load(t)
            except (ValueError, TypeError) as e:        # a recipe Python itself cannot show
                continue
            res = None
            if n % 2:
                res = {"values": {k: R.choice([1, 2.5, "a", None, True, [], [1, "b", False], ["one"], [1, None], [[1]], {"x": 1}, 1e-7, float(3)])
                                  for k in R.sample(["lines", "score_x", "text", "codes", "box", "class", "s", "values"], 5)}}
                s.show_result(res)
            first = sheet(s)
            put("sheet", tool=start, recipe=s.recipe, simple=simple, show_all=show_all, captures=caps, result=res, first=first, edits=edits(s, t, seen))
    s = C.PropertySheet()
    s.load(None)
    put("empty", many=0, sheet=sheet(s))
    s.load(None, multi=3)
    put("empty", many=3, sheet=sheet(s))
    flush("sheet")


# ------------------------------------------------------------------ the windows
def window():
    d = tempfile.mkdtemp()
    shutil.copytree(os.path.join(SRC, "projects", "demo_led_panel"), os.path.join(d, "projects", "demo_led_panel"),
                    ignore=shutil.ignore_patterns("results", "dataset"))
    ini = os.path.join(d, "s.ini")
    V.QuickBuild._settings = lambda self: QSettings(ini, QSettings.IniFormat)
    from vision_station.core import part_library
    part_library.FOLDER = os.path.join(d, "part_library")
    w = V.QuickBuild(os.path.join(d, "projects"))
    w.resize(1400, 900)
    w.show()
    app.processEvents()
    return d, w


TYPES = sorted(LABELS)
MSG = ["match 0.07 below 0.65", "", "no region", "read 'AB' does not match /^X/", "found 3 of 4", "camera delivered no image"]


def recipe():
    out = []
    kinds = R.sample(TYPES, R.randint(1, 5)) + R.choice([[], ["presence"] * 3, ["ocv", "ocr", "ocv"], ["align"]])
    for ty in kinds:
        n = 1
        while any(t["id"] == "%s_%d" % (ty, n) for t in out):
            n += 1
        p = defaults(ty)
        p["roi"] = [R.randint(0, 90), R.randint(0, 90), R.randint(5, 60), R.randint(5, 60)]
        if R.random() < .3:
            p["enabled"] = R.choice([False, False, 0])
        if R.random() < .3:
            p["links"] = {"min_score": "presence_1.score"}
        if R.random() < .3:
            p["capture"] = R.choice([t["id"] for t in out] or ["default"])
        if R.random() < .3:
            p["fixture"] = R.choice(["auto", "none", "align_1", ""])
        for k in ("min_score", "min_confidence"):
            if k in p and R.random() < .6:
                p[k] = R.choice([.5, .6547, .7, 1, .123456])
        if R.random() < .15:
            p["group"] = "inductor"
        out.append({"id": R.choice(["%s_%d" % (ty, n)] * 4 + ["lot_%s_%d" % (ty, n), "ic%d" % n]), "type": ty, "params": p})
    seen = set()
    return [t for t in out if not (t["id"] in seen or seen.add(t["id"]))]


def result(tools, at):
    out = []
    for t in tools + ([{"id": "gone_1", "type": "ocv"}] if R.random() < .3 else []):
        if R.random() < .15:
            continue
        out.append({"tool_id": t["id"], "type": t["type"], "status": R.choice(["pass", "pass", "fail", "error"]), "message": R.choice(MSG),
                    "score": R.choice([0.0, 1.0, round(R.random(), 4)]), "ms": R.choice([0.04, 12.345, 999.96, 1000.0, 35866.0, R.uniform(0, 1500)]),
                    "caption": "", "graphics": [], "critical": True,
                    "values": R.choice([{}, {"value": 3, "length_mm": 1.23456789, "ok": True, "text": "AB", "lines": ["A", "B"], "big": 1234567.0}])})
    ok = all(t["status"] == "pass" for t in out)
    return {"verdict": "PASS" if ok else "FAIL", "total_ms": R.choice([85.4, 999.9, 35866.0]), "tools": out, "timestamp": at,
            "images": {}, "records": {}, "input_image": None}


def rgb(b):
    c = b.color() if hasattr(b, "color") else b
    return c.name()


def job_tree(ed):
    def item(it):
        t = it.data(0, V.TERM_ROLE)
        return {"text": it.text(0), "status": it.text(1), "time": it.text(2), "tip": it.toolTip(0), "id": it.data(0, Qt.UserRole),
                "type": it.data(0, Qt.UserRole + 7), "term": list(t) if t else None, "hidden": it.isHidden()}
    out = []
    for i in range(ed.tree.topLevelItemCount()):
        it = ed.tree.topLevelItem(i)
        out.append(item(it))
        out += [item(it.child(k)) for k in range(it.childCount())]
    return out


def bar(b):
    if b.isHidden():
        return None
    st = b.onBox.checkState()
    return {"title": b.title.text(), "thr": None if b.thr.isHidden() else [b.thr.value(), b.thrLabel.text()], "teach": not b.teachBtn.isHidden(),
            "scores": "" if b.scores.isHidden() else b.scores.text(), "on": 1 if st == Qt.Checked else 0 if st == Qt.Unchecked else None,
            "members": [m["id"] for m in b.members]}


def guide(g):
    return {"title": g.title.text(), "steps": [[r.text(), r.property("state")] for r in g.rows if not r.isHidden()], "hint": g.hint.text(),
            "action": None if g.action.isHidden() else [g._act_key, g.action.text()]}


def note(d):
    return [] if d.noteBar.isHidden() else [d.noteText.text(), d.noteBtn.text()]


def editors():
    d, w = window()
    pid = w.station.jobs[0]["pid"]
    st = w.station
    p = st.projects[pid]
    ref = p.reference
    h, wd = ref.shape[:2]
    ed = w.open_job_editor(pid)
    app.processEvents()
    for n in range(260):
        tools = recipe()
        # areas selected when their checks go: Python removes one twice
        ed.display.canvas.select_ids([], silent=True)
        p.spec["tools"] = tools
        simple = n % 2 == 0
        res = None if R.random() < .15 else result(tools, 100.0)
        if res:
            res["input_image"] = R.choice([ref, 255 - ref])
            for t in tools:
                if R.random() < .3:
                    res["images"][t["id"]] = np.zeros((10, 12, 3), np.uint8)
                if R.random() < .3:
                    res["records"][t["id"]] = {k: np.zeros((8, 9, 3), np.uint8) for k in R.sample(["LastRun.Mask", "LastRun.Region", "Histogram"], 2)}
        pv = None if R.random() < .4 else result(tools, 0)
        if res:
            st.last[pid] = res
        else:
            st.last.pop(pid, None)
        ed.simple = simple
        ed._apply_simple()
        ed._preview, ed._edited_at = pv, R.choice([0, 200])
        ed._preview_key = "x"
        edited = ed._edited_at
        keep, ed._schedule_preview = ed._schedule_preview, lambda: None
        dirty = R.random() < .5
        (w.dirty.add if dirty else w.dirty.discard)(pid)
        ed.checkFilter.setText(R.choice(["", "", "pres", "text 1", "ocv", "zzz", " Lot  verify "]))
        pick = R.choice([None] + [t["id"] for t in tools])
        ed.refresh()
        ed.select_tool(pick) if pick else ed.tree.setCurrentItem(ed.tree.topLevelItem(0))
        ed.refresh()
        record = R.choice(list(ed.display._records))
        ed.display.record.setCurrentText(record)
        many = R.sample([t["id"] for t in tools], min(len(tools), 3)) if R.random() < .3 else []
        ed._sync_job_regions()
        if len(many) > 1:
            many = [i for i in many if i in ed.display.canvas.regions]
        if len(many) > 1:
            ed.display.canvas.select_ids(many)
            ed._update_group_bar()
        else:
            many = []
        pick = ed.selected_tool()      # areas selected one after the other choose the first of them in the list
        light = lambda r: None if r is None else {k: ({x: 1 for x in v} if k == "images" else {x: sorted(y) for x, y in v.items()} if k == "records" else
                                                      ("same" if v is ref else "other") if k == "input_image" else v) for k, v in r.items()}
        put("job", tools=clone(tools), result=light(res), preview=light(pv), edited=edited > 100, simple=simple, dirty=dirty, filter=ed.checkFilter.text(), pick=pick,
            source=st.sources[pid].describe(), many=many, name=w.job_name(pid),
            tree=job_tree(ed), search=not ed.checkFilter.isHidden(), title=ed.windowTitle(), status=[ed.sText.text(), ed.sText.toolTip() if simple and res else ""],
            dot=ed.sDot.styleSheet(), idle=V.IDLE_C, header=ed.props.header.text(), about=ed.props.desc.text(), group=bar(ed.groupBar) if pick else None,
            guide=guide(ed.guide) if simple else None, records=[[k, len(v[1])] for k, v in ed.display._records.items()],
            record=record, regions=sorted(ed.display.canvas.regions), editable=ed._regions_editable, note=note(ed.display),
            add=[ed.addb.text(), ed.addb.toolTip()], layers=ed.layersTitle.text(), full=ed.fullEditor.text())
        ed._schedule_preview = keep
        if n % 4 == 0:
            for t in tools[:2]:
                te = V.ToolEditControl(w, pid, t["id"])
                keys = list(te.display._records)
                rec = R.choice(keys)
                te.display.record.setCurrentText(rec)
                te._sync_regions()
                g = te.results_grid()
                put("tool", tools=clone(tools), id=t["id"], result=light(res), title=te.windowTitle(), status=te.sText.text(), time=te.sTime.text(),
                    records=[[k, len(v[1])] for k, v in te.display._records.items()], record=rec, regions=list(te.display.canvas.regions), editable=te._editable,
                    note=note(te.display), train=[te.bTrain.text(), te.bTrain.isEnabled()],
                    captures=[te.props.rcapture.itemText(i) for i in range(te.props.rcapture.count())],
                    graphics={k: b.isChecked() for k, b in te.gfxBoxes.items()}, readings=sheet(te.props)["readings"],
                    grid=[[g.item(i, 0).text(), g.item(i, 1).text()] for i in range(g.rowCount())])
                mb = V.MemberBrowser(ed, t["id"])
                items = []
                for i in range(mb.params.count()):
                    mb.params.setCurrentRow(i)
                    items.append([mb.params.item(i).text(), [mb.sources.itemText(k) for k in range(mb.sources.count())], mb.why.text()])
                put("members", tools=clone(tools), id=t["id"], result=light(res), title=mb.windowTitle(), items=items)
                g.close()
                te.close()
        if n % 8 == 0:
            st.posted = [x for x in ["%s/%s.score" % (pid, tools[0]["id"]), "%s/%s.value" % (pid, tools[-1]["id"])] if R.random() < .5]
            dlg = V.PostedItemsDialog(w)
            ji = dlg.tree.topLevelItem(0)
            put("posted", tools=clone(tools), result=light(res), posted=[x.split("/")[-1] for x in st.posted], job=ji.text(0),
                rows=[[ji.child(i).text(0), ji.child(i).isExpanded(), [[ji.child(i).child(k).text(0), ji.child(i).child(k).text(1), ji.child(i).child(k).checkState(0) == Qt.Checked]
                                                                       for k in range(ji.child(i).childCount())]] for i in range(ji.childCount())])
            st.posted = []
            dlg.close()
    from vision_station.ui.simple_view import CheckPicker
    from vision_station.core.advanced import N_PICTURES
    dlg = CheckPicker(None, False)
    dlg.show()
    for text in ["", "screw", "text", "SCRATCH", "colour ", "zzz", "poly", "ocv", "length", "e", "matrix", "fixture"]:
        for adv in (False, True):
            dlg.search.setText(text)
            dlg.adv.setChecked(adv)
            dlg._filter()
            dlg.choice = None
            shown = [[g[0][0].text(), g[0][1].text(), [[k.ty, k.name, k.why] for k in g[2] if dlg._visible(k, text.strip().lower())]] for g in dlg.groups]
            dlg._choose_first()
            dlg.show()
            put("picker", text=text, advanced=adv, shown=[g for g in shown if g[2]], hint=dlg.hint.text(), first=dlg.choice)
    dlg.close()
    for _ in range(120):
        c = {"level": R.choice([0, 32, 128, 128.7, 255]), "exposure_ms": R.choice([None, 0, 5, 5.0, 12.5, 0.123456, 1e-5, 33.33333333]), "mean": R.choice([0, .125, .455, R.random()]),
             "clip": R.choice([None, 0, .0123, R.random()]), "parts_found": R.choice([None, 0, 3, 17.0])}
        put("candidate", c=c, short=[V.ReferencePickerDialog.label(c, b) for b in (False, True)], long=[V.ReferencePickerDialog.label(c, b, True) for b in (False, True)])
    s = V.ReferenceSourceDialog(None, "New application", advanced=True)
    put("source", texts=[x.text().replace("&#9662;", "\u25be") for x in s.findChildren(QLabel)], buttons=[b.text() for b in s.findChildren(QPushButton)], pictures=N_PICTURES)
    w.dirty.clear()
    w.close()
    shutil.rmtree(d, ignore_errors=True)
    flush("editor")


def pictures():
    """The real windows on the demo, run once, to lay beside the pictures of
    crates/vs-win-editor/tests/windows.rs: python-*.png."""
    from vision_station.ui import design, theme
    design.load_fonts()
    d, w = window()
    pid = w.station.jobs[0]["pid"]
    w.run_job(pid)
    import time
    t0 = time.time()
    while pid not in w.station.last and time.time() - t0 < 60:
        app.processEvents()
        time.sleep(.02)
    tools = w.station.projects[pid].spec["tools"]
    tid = next((t["id"] for t in tools if t["type"] == "presence"), tools[-1]["id"])

    def shot(win, name, size=None):
        if size:
            win.resize(*size)
        win.show()
        for _ in range(25):
            app.processEvents()
            time.sleep(.02)
        win.grab().save(os.path.join(OUT, "python-%s.png" % name))
    for look in ("light", "dark"):
        w.set_theme(look)
        for adv in (False, True):
            w.advanced = adv
            ed = V.JobEditor(w, pid)
            shot(ed, "job-%s-%s" % ("advanced" if adv else "simple", look), (1250, 780))
            ed.select_tool(tid)
            shot(ed, "job-%s-tool-%s" % ("advanced" if adv else "simple", look))
        te = V.ToolEditControl(w, pid, tid)
        shot(te, "tool-" + look, (1100, 720))
        te.props.tabs.setCurrentIndex(3)
        te.add_training("ok")
        te.add_training("ng")
        shot(te, "tool-train-" + look)
        from vision_station.ui.simple_view import CheckPicker
        shot(CheckPicker(w, False), "picker-" + look)
        shot(V.ReferenceSourceDialog(w, "New application", advanced=True), "source-" + look)
        shot(V.ImageSourceDialog(ed), "images-" + look)
        shot(V.MemberBrowser(ed, tid), "terminals-" + look)
        shot(V.PostedItemsDialog(w), "posted-" + look)
        ref = w.station.projects[pid].reference
        c = [{"image": np.clip(ref * k, 0, 255).astype(np.uint8), "level": int(128 * k), "exposure_ms": 10.0 * k, "mean": .4 * k, "clip": .01, "parts_found": 12} for k in (1, .7, 1.3)]
        shot(V.ReferencePickerDialog(w, "New application", c), "best-" + look)
    w.dirty.clear()
    os._exit(0)


if __name__ == "__main__":
    if "pictures" in sys.argv:            # ... 1223 pictures
        pictures()
    if "windows" not in sys.argv:         # ... 1223 windows: only editor.jsonl
        sheets()
    editors()
