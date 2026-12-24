"""Cases that tools/record_win_editor.py does not reach, found with planted bugs
for crates/vs-win-editor/tests/python.rs.

    .check/qt/bin/python tools/record_win_editor_more.py <Python app's folder> <out folder> [seed]

Writes more.jsonl: the job editor on rarer recipes, the reports of Tune, Train
and of NG examples like the good one, the Add Tool menu, wrong entries one after the
other in one field, every word of the checks typed into the check picker."""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import record_win_editor as E
from PySide6.QtWidgets import QApplication, QMenu

E.R = R = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 24)
V = E.V
usual, ran = E.recipe, E.result


def recipe():
    """Thresholds left out or out of range, several checks of a kind, pictures read from every kind that makes one."""
    out = usual()
    if R.random() < .5:
        have = {t["id"] for t in out}
        ty = R.choice(["presence", "ocv", "ocr", "align", "polar_unwrap", "affine_transform", "image_combine"])
        out += [{"id": "%s_%d" % (ty, n), "type": ty, "params": dict(E.defaults(ty), roi=[5 * n, 9, 20, 20])} for n in (21, 22, 23) if "%s_%d" % (ty, n) not in have]
        if R.random() < .7:
            R.shuffle(out)
    for t in out:
        for k in ("min_score", "min_confidence"):
            if k in t["params"] and R.random() < .5:
                v = R.choice([None, 1.4, -.2, .005, .015, .995, "0.7"])
                t["params"].pop(k) if v is None else t["params"].__setitem__(k, v)
    return out


def result(tools, at):
    res = ran(tools, at)
    for t in res["tools"]:
        if R.random() < .3:
            t["ms"] = R.choice([1000.0, 999.94, 999.95, 1000.04, 0.05, 59999.0, 60000.0, 125000.0])
        if R.random() < .3:
            t["score"] = R.choice([0.5, 0.5, 0.005, 0.995])       # ties, and ties of rounding
        if R.random() < .2:
            t["values"] = {"found": [{"x": 1}], "none": None, "empty": [], "deep": [[1, 2], [3]], "d": {"a": 1}, "n": -0.0, "t": True}
    return res


E.recipe, E.result = recipe, result


def reports():
    """What the tool editor says after Tune, Train and with NG examples like the good one."""
    from vision_station.tools import count
    from vision_station.ui.widgets import fill_tool_menu
    d, w = E.window()
    pid = w.station.jobs[0]["pid"]
    p = w.station.projects[pid]
    h, wd = p.reference.shape[:2]
    p.spec["tools"] = [{"id": "p_1", "type": "presence", "params": dict(E.defaults("presence"), roi=[5, 5, 30, 30])},
                       {"id": "s_1", "type": "trained_surface", "params": dict(E.defaults("trained_surface"), roi=[5, 5, 30, 30])}]
    w.reload_job = lambda *_a, **_k: None
    w.save_job = lambda *_a, **_k: True
    for tid, name in (("p_1", "tune"), ("s_1", "train")):
        te = V.ToolEditControl(w, pid, tid)
        side = te.side()
        te.side = lambda s=side: s
        for _ in range(40):
            f = lambda: R.choice([0.0, 1.0, .5, .0005, .0015, .98765, R.random()])
            if name == "tune":
                rep = {"param": R.choice(["min_score", "min_confidence"]), "new": f(), "lowest_ok": f(), "highest_ng": f(), "separates": R.random() < .5}
                side.tune_threshold = lambda _t, r=rep: r
            else:
                rep = {"real_ok": R.randint(0, 40), "augmented": R.randint(0, 300), "ng": R.randint(0, 9), "threshold": R.choice([0.5, 1.5, 2.5, R.uniform(0, 99)])}
                bad = R.choice([None, [], ["a.png"], ["a.png", "b.png"]])
                if bad is not None:
                    rep["unseparated_ng_paths"] = bad
                side.train_tool = lambda _t, r=rep: r
            te.train()
            E.put(name, report=rep, said=te.trainReport.text(), good=te.trainReport.property("tone"))
        te.close()
    te = V.ToolEditControl(w, pid, "p_1")
    count._patch_sim = lambda *_a: 1.0
    for n in (1, 2, 5):
        count.training_examples = lambda *_a, n=n: [("ng", None, None)] * n + [("ok", None, None)]
        te.trainReport.setText("")
        te._warn_examples(te.spec())
        E.put("alike", n=n, said=te.trainReport.text())
    te.close()
    w.dirty.clear()
    w.close()
    m = fill_tool_menu(QMenu(), lambda _ty: None)
    E.put("menu", groups=[[s.title(), [[a.text(), a.toolTip()] for a in s.actions()]] for s in m._subs])


def wrong_entries():
    for ty in sorted(E.SCHEMA):
        t = {"id": "me_1", "type": ty, "params": E.defaults(ty)}
        s = E.C.PropertySheet()
        seen = [0]
        s.changed.connect(lambda: seen.__setitem__(0, seen[0] + 1))
        s.recipe = []
        start = E.clone(t)
        s.load(t)
        lists = {row[1] for row in E.SCHEMA[ty] if row[2] in ("intlist", "strlist", "boollist")}
        first, steps, at = E.sheet(s), [], -1
        for i in range(s.form.rowCount()):
            lab, w = (s.form.itemAt(i, x) for x in (s.form.ItemRole.LabelRole, s.form.ItemRole.FieldRole))
            w = w.widget()
            if isinstance(w, E.QLabel):
                continue
            at += 1
            if not (lab and lab.widget() and lab.widget().text() in lists and isinstance(w, E.QLineEdit)):
                continue
            for v in ("[1, 2", "12", " x ", "[3]", "x", "{}", ""):
                before = seen[0]
                w.setText(v)
                w.editingFinished.emit()
                steps.append({"row": at, "value": v, "params": E.clone(t["params"]), "changed": seen[0] != before, "sheet": E.sheet(s)})
        if steps:
            E.put("sheet", tool=start, recipe=[], simple=False, show_all=False, captures=[], result=None, first=first, edits=steps)


def picker():
    from vision_station.ui.simple_view import CheckPicker
    dlg = CheckPicker(None, False)
    dlg.show()
    for text in sorted({w.strip(".,:;()'").lower() for v in E.LABELS.values() for x in v for w in x.split()} - {""}):
        for adv in (False, True):
            dlg.search.setText(text)
            dlg.adv.setChecked(adv)
            dlg._filter()
            dlg.choice = None
            shown = [[g[0][0].text(), g[0][1].text(), [[k.ty, k.name, k.why] for k in g[2] if dlg._visible(k, text)]] for g in dlg.groups]
            dlg._choose_first()
            dlg.show()
            E.put("picker", text=text, advanced=adv, shown=[g for g in shown if g[2]], hint=dlg.hint.text(), first=dlg.choice)
    dlg.close()


if __name__ == "__main__":
    out, E.flush = E.flush, lambda _name: None
    E.editors()
    reports()
    wrong_entries()
    picker()
    out("more")
    os._exit(0)
