"""Records cases for rules that the other recordings hardly reach, in the form
of tools/record_models.py (crates/vs-engine/tests/models.rs reads both).

    python tools/record_rules.py <Python app's folder> <out folder>

A picture is kept only when Python answers otherwise with the rule changed a
little: a wrong limit in the port is then noticed. Every rule is changed both
ways, and each change must have its cases, or this ends with an error."""
import copy
import inspect as source
import json
import os
import sys
import textwrap
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import record_models as M
import cv2
import numpy as np
from vision_station.tools import more_tools, ocr_engine, text

R = M.R
EACH, TRIES = 6, 300


def once(f):
    """The networks read a cut-out once, whatever rule is changed after them."""
    kept = {}

    def g(img, *a, **k):
        key = (img.shape, zlib.crc32(np.ascontiguousarray(img).tobytes()), repr(a), repr(k))
        if key not in kept:
            kept[key] = f(img, *a, **k)
        return copy.deepcopy(kept[key])
    return g


for _name in ("read", "read_merged", "read_single_line"):
    setattr(ocr_engine, _name, once(getattr(ocr_engine, _name)))


def changed(owner, name, old, new):
    """The function `name` with `old` replaced in its source; None: a value."""
    if old is None:
        return owner, name, new
    f = getattr(owner, name)
    src = textwrap.dedent(source.getsource(f))
    assert src.count(old) == 1, (name, old, src.count(old))
    space = {}
    exec(compile(src.replace(old, new), name, "exec"), sys.modules[f.__module__].__dict__, space)
    return owner, name, space[name]


def plate():
    dark = R.random() < .6
    img = np.full((R.choice([120, 200]), R.choice([420, 600]), 3), (60, 90, 45) if dark else (215, 220, 222), np.uint8)
    return img, (225, 230, 232) if dark else (30, 30, 34)


def beside():
    """Print with a letter or two of another size beside it."""
    img, ink = plate()
    size = R.choice([36, 48, 60])
    b = M.print_on(img, R.choice(["R15", "LOT 24A7", "AB12", "BATCH"]), 14, 20, size, 0, ink)
    M.print_on(img, R.choice(["5", "A1", "K", "72", "H"]), b[0] + b[2] + R.randint(30, 60), 24, max(9, int(size * R.uniform(.25, 1))), 0, ink)
    return M.noisy(img, 2), {"type": "ocr", "params": {"roi": [0, 0, img.shape[1], img.shape[0]], "min_confidence": .3}}


def stray():
    """Print with half a letter at its end."""
    img, ink = plate()
    t, size = R.choice(["R15", "R1", "AB12", "C01", "10uF"]), R.choice([32, 44, 60])
    b = M.print_on(img, t, 30, 24, size, 0, ink)
    faint = tuple(int(p + (i - p) * R.uniform(.12, .9)) for p, i in zip(img[0, 0].tolist(), ink))
    x = b[0] + b[2] + R.randint(-6, size // 3)
    M.print_on(img, R.choice("1I5lJS7B.T"), x, 24 + R.randint(-4, size // 2), int(size * R.uniform(.4, 1)), 0, faint)
    if R.random() < .5:
        img[:, x + R.randint(6, 6 + size // 3):] = img[0, 0]
    return M.noisy(img, R.choice([1, 4])), {"type": "ocv", "params": {"roi": [0, 0, img.shape[1], img.shape[0]], "expect_text": t, "min_confidence": R.choice([.9, .97, .99])}}


def poor(kind):
    """Print hardly readable any more, in a box round it."""
    def f():
        img, ink = plate()
        size = R.choice([20, 28, 44])
        b = M.print_on(img, R.choice(M.WORDS), 30, 24, size, 0, ink) or [30, 24, 60, 30]
        s = R.uniform(.05, .3) * size
        img = M.noisy(cv2.GaussianBlur(img, (0, 0), max(s, .3)), R.choice([2, 8, 20]))
        p = {"roi": M.region(img, b, R.choice([0, 1, 3] if kind == "ocr" else [0, 3, 12])), "min_confidence": R.choice([.2, .3, .5])}
        if kind == "ocv":
            # read once more as one line: a little surer than the first reading
            p.update(expect_regex=R.choice([".+", ".{4,}", r"[A-Z0-9/.\-]+"]), min_confidence=R.choice([.4, .5, .55]))
        return img, {"type": kind, "params": p}
    return f


def oval():
    """An ellipse some of whose few rays find no edge, and one a wrong one."""
    img = np.full((240, 300, 3), (60, 105, 45), np.uint8)
    c, ax = (R.randint(130, 170), R.randint(105, 135)), (R.randint(55, 85), R.randint(45, 75))
    cv2.ellipse(img, c, ax, R.randint(0, 90), 0, 360, (205, 205, 210), -1, cv2.LINE_AA)
    for _ in range(R.randint(0, 3)):
        a, r = R.uniform(0, 6.283), R.uniform(.8, 1.3)
        cv2.circle(img, (int(c[0] + ax[0] * r * np.cos(a)), int(c[1] + ax[1] * r * np.sin(a))), R.randint(5, 22),
                   R.choice([(60, 105, 45), (205, 205, 210)]), -1, cv2.LINE_AA)
    w, h = int(ax[0] * R.uniform(2.1, 3)), int(ax[1] * R.uniform(2.1, 3))
    return M.noisy(img, 2), {"type": "find_ellipse", "params": {
        "roi": [max(0, c[0] - w // 2), max(0, c[1] - h // 2), w, h], "num_calipers": R.choice([8, 8, 9, 10]), "min_found": 6, "min_contrast": 30,
        "polarity": R.choice(["any", "light_to_dark", "dark_to_light"]), "num_to_ignore": R.choice([1, 2, 4]), "max_rms": R.choice([1.5, 4])}}


judge = next(c for c in vars(text).values() if isinstance(c, type) and "0.6):" in source.getsource(c) and c.__name__ != "object")
judged = next(n for n, f in vars(judge).items() if source.isfunction(f) and "0.6):" in source.getsource(f))
region = next(n for n, f in vars(text).items() if source.isfunction(f) and "max(min_conf, 0.6)" in source.getsource(f))
RULES = [
    ("height", beside, [(ocr_engine, "FRAGMENT_REL_HEIGHT", None, v) for v in (.4, .62)]),
    ("stray", stray, [(text, "STRAY_CUT", None, v) for v in (.55, 2.0)]),
    ("judged", poor("ocv"), [(judge, judged, "0.6):", v) for v in ("0.0):", "0.7):")]),
    ("alone", poor("ocr"), [(text, region, "max(min_conf, 0.6)", "max(min_conf, %s)" % v) for v in ("0.0", "0.7")]),
    ("ellipse", oval, [(more_tools, "_fit_ellipse_robust", "<= 6", v) for v in ("<= 7", "<= 5")]),
]


def answer(name, img, tool):
    M.pics[name] = img
    M.inspect("rule", name, [tool])
    return M.rows.pop()


def main():
    M.networks()
    lacking = []
    for rule, make, changes in RULES:
        changes = [changed(*c) for c in changes]
        found = [0] * len(changes)
        for k in range(TRIES):
            if min(found) >= EACH:
                break
            img, tool = make()
            tool["id"], name = rule, "%s%d" % (rule, k)
            right, use = answer(name, img, tool), False
            for i, (owner, attr, other) in enumerate(changes):
                was = getattr(owner, attr)
                setattr(owner, attr, other)
                if found[i] < EACH and answer(name, img, tool)["out"] != right["out"]:
                    found[i] += 1
                    use = True
                setattr(owner, attr, was)
            del M.pics[name]
            if use:
                M.keep(name, img)
                M.rows.append(right)
        print(rule, "tries", k, "cases", found, flush=True)
        lacking += [rule] * (min(found) == 0)
    with open(os.path.join(M.OUT, "models.jsonl"), "w") as f:
        for r in M.rows:
            f.write(json.dumps(r) + "\n")
    if lacking:
        sys.exit("no case notices a change of: " + ", ".join(lacking))


main()
