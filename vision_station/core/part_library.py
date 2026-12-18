"""Parts the user has kept once, found again by their look.

The part-finding network only proposes kinds of part it was taught. A row of
five black parts on a line board was boxed by neither model (no training
picture had one labelled), while matching one of them as a picture found all
five in 0.3 s, the one turned 3 degrees too. So two things run after the
network, every time:

  complete   each kind the network found is looked for again by its best
             example's picture in the same area: R15 inductors found 4 of 5
             by the network are then 5 of 5.
  library    every kind kept in Find parts (Add checks) is remembered as a
             picture in part_library/ beside the application (it survives
             new versions of the program, as projects/ does), and found by
             its look in every later area -- turned any way. Taught once,
             never boxed by hand again.

What is found this way is a proposal like the network's: shown, kept or
dropped by the user. The library is also what a retraining of the network
starts from (labels for every part on the line's boards).
"""
import json
import os
import threading
import time

import cv2
import numpy as np

from vision_station import paths

FOLDER = os.path.join(paths.APP_DIR, "part_library")
INDEX = "index.json"
MAX_ENTRIES = 200
# matching thresholds (normalised correlation of the grey picture):
# a row of five black parts scored 0.87-0.97 against one of them; at 0.60
# two board patches came in, at 0.95 only two of the five
LIBRARY_SCORE = 0.85             # the black-part row: 0.87-0.97; round caps ~0.8
COMPLETE_SCORE = 0.85             # live, the old board: at 0.75 screw holes and cage
                                  # springs were "more of the kind"
COMPLETE_MIN_FOUND = 2            # a kind the network saw once may be its mistake
# ... unless it is big and detailed: a picture that size matches only its own
# kind. 12-16, SuperFuzz: in an area drawn round a column of three R15
# inductors (93 x 77 px) the network boxed one at 0.24 and the other two at
# 0.08-0.10 -- the kind, seen once, was never completed, and two of the three
# were missed at any sensitivity short of the one that also boxed holes.
SINGLE_MIN_SIDE = 40
SINGLE_MIN_TEXTURE = 12.0         # bare board ~3; the dim R15's grey body 14.9
# A big picture is a sure match a little lower: the third R15 of the column
# scored 0.84 against the middle one (the printed text sits a little
# differently on each); the false matches of 0.75 were small (holes, springs)
BIG_SIDE = 60
BIG_SCORE = 0.80
MIN_SIDE = 12               # smaller pictures match noise
MAX_KINDS = 16              # kinds completed per search (time)
CAP_FACTOR, CAP_MIN = 2, 4  # at most this many more of a kind than were found
LOOKS = 4                   # pictures (different looks) tried per kind

_LOCK = threading.Lock()
_CACHE = {"mtime": None, "entries": [], "pics": {}}


# ---------------------------------------------------------------- storage
def _index_path(folder=None):
    return os.path.join(folder or FOLDER, INDEX)


def entries(folder=None):
    """[{"id", "name", "file", "w", "h", "added"}], newest last."""
    p = _index_path(folder)
    try:
        m = os.path.getmtime(p)
    except OSError:
        return []
    with _LOCK:
        if folder is None and _CACHE["mtime"] == m:
            return list(_CACHE["entries"])
        try:
            with open(p, "r", encoding="utf-8") as f:
                got = list(json.load(f).get("parts") or [])
        except (OSError, ValueError):
            got = []
        if folder is None:
            _CACHE.update(mtime=m, entries=got, pics={})
        return list(got)


def picture(entry, folder=None):
    from vision_station.core import imio
    key = (folder, entry["id"])
    with _LOCK:
        if key in _CACHE["pics"]:
            return _CACHE["pics"][key]
    img = imio.imread(os.path.join(folder or FOLDER, entry["file"]))
    with _LOCK:
        _CACHE["pics"][key] = img
    return img


def _save(items, folder=None):
    from vision_station.core import atomic
    os.makedirs(folder or FOLDER, exist_ok=True)
    atomic.write_json(_index_path(folder), {"parts": items})


def _alike(a, b):
    """How alike two part pictures are (0..1), either way round."""
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) if a.ndim == 3 else a
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY) if b.ndim == 3 else b
    (ha, wa), (hb, wb) = ga.shape[:2], gb.shape[:2]
    best = 0.0
    for k in range(4):
        r = np.rot90(gb, k)
        if abs(np.log(max(1, r.shape[0]) / max(1, ha))) > 0.25 or \
                abs(np.log(max(1, r.shape[1]) / max(1, wa))) > 0.25:
            continue
        r = cv2.resize(r, (wa, ha), interpolation=cv2.INTER_AREA).astype(np.float32)
        if r.std() < 1 or ga.std() < 1:
            continue
        best = max(best, float(cv2.matchTemplate(ga.astype(np.float32), r,
                                                 cv2.TM_CCOEFF_NORMED)[0, 0]))
    return best


def _texture(pic):
    """Grey contrast of a part picture (std): a plain patch of board is ~3."""
    g = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY) if pic.ndim == 3 else pic
    return float(g.std())


def learn(image, parts, names=None, folder=None):
    """Remember the kinds among `parts` (kept in Find parts): one picture per
    kind (its surest part), unless the library already has that look.
    names: type -> name. Returns how many were added."""
    from vision_station.core import imio, part_finder as pf
    names = names or {}
    by_type = {}
    for p in parts:
        if p.get("text") is not None:
            continue                          # text lines are not parts
        t = p.get("type", 0)
        if t not in by_type or p.get("score", 0) > by_type[t].get("score", 0):
            by_type[t] = p
    items = entries(folder)
    added = 0
    for t, p in by_type.items():
        x, y, w, h = p["box"]
        if min(w, h) < MIN_SIDE:
            continue
        pic = pf._part_patch(image, p)
        if pic is None or pic.size == 0 or _texture(pic) < MIN_TEXTURE:
            continue
        name = str(names.get(t) or "").strip()
        same = None
        for e in items:
            old = picture(e, folder)
            if old is not None and _alike(pic, old) >= 0.85:
                same = e
                break
        if same is not None:
            if name and not same.get("name"):
                same["name"] = name
            continue
        eid = "p%d_%d" % (int(time.time() * 1000), len(items))
        os.makedirs(folder or FOLDER, exist_ok=True)
        if not imio.imwrite(os.path.join(folder or FOLDER, eid + ".png"), pic):
            continue
        items.append({"id": eid, "name": name, "file": eid + ".png",
                      "w": int(pic.shape[1]), "h": int(pic.shape[0]),
                      "added": time.strftime("%Y-%m-%d %H:%M:%S")})
        added += 1
    if len(items) > MAX_ENTRIES:
        items = items[-MAX_ENTRIES:]
    _save(items, folder)
    return added


def forget(entry_id, folder=None):
    items = [e for e in entries(folder) if e["id"] != entry_id]
    _save(items, folder)


# ---------------------------------------------------------------- finding
def _overlaps(p, kept):
    from vision_station.core import part_finder as pf
    rb = pf.rotated_box(p)
    for q in kept:
        rq = pf.rotated_box(q)
        if max(pf.overlap_fraction(rb, rq), pf.overlap_fraction(rq, rb)) > 0.3:
            return True
    return False


# Turns tried: on a board parts lie square to it, so near the four quarter
# turns (+-6 degrees: a board placed a little off) unless any angle is asked
# for. All 120 turns on a line job's area took 141 s and boxed pads.
NEAR = [q * 90 + d for q in range(4) for d in (-6, -3, 0, 3, 6)]
# a picture this small or this plain matches every pad pair and silkscreen
# mark: on a line job 461 such "parts" were added
COMPLETE_MIN_SIDE = 20
MIN_TEXTURE = 10.0
SMALL_SIDE = 40             # below: a stricter score
SMALL_SCORE = 0.88


def _search(image, rect, angle, template, score, cancelled, any_angle=False):
    from vision_station.core import part_finder as pf
    return pf.find_similar(image, None, rect, score, area_angle=angle or 0.0,
                           cancelled=cancelled, template=template,
                           angles=None if any_angle else NEAR)


def _on_board(image, area, found):
    """The finds that are not bare board -- the network's own test (a part
    differs from the board's colour, and has board round it)."""
    from vision_station.core import part_finder as pf
    if not found:
        return found
    H, W = image.shape[:2]
    ax, ay, aw, ah = [int(round(v)) for v in area]
    ax, ay = max(0, ax), max(0, ay)
    aw, ah = min(W - ax, aw), min(H - ay, ah)
    crop = image[ay:ay + ah, ax:ax + aw]
    if crop.size == 0:
        return []
    if crop.ndim == 2:
        crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    env = []
    for f in found:
        pts = cv2.boxPoints(pf.rotated_box(f))
        (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
        env.append([x0 - ax, y0 - ay, x1 - ax, y1 - ay])
    env = np.clip(np.float32(env), 0, [aw, ah, aw, ah])
    board, lab = pf.board_colour(crop, env)
    keep = []
    for f, e in zip(found, env):
        if pf.foreground_share(lab, e, board) >= 0.18 and                 pf.board_around(lab, e, board, delta=40.0) >= 0.08:
            keep.append(f)
    return keep


def _distinct(image, part):
    """A part big and detailed enough that its picture matches only its own
    kind: completed even when the network saw it once."""
    from vision_station.core import part_finder as pf
    if min(part["box"][2], part["box"][3]) < SINGLE_MIN_SIDE:
        return False
    tpl = pf._part_patch(image, part)
    return tpl is not None and tpl.size > 0 and _texture(tpl) >= SINGLE_MIN_TEXTURE


def _score_for(tpl, score):
    side = min(tpl.shape[:2])
    if side < SMALL_SIDE:
        return max(score, SMALL_SCORE)
    if side >= BIG_SIDE and _texture(tpl) >= SINGLE_MIN_TEXTURE:
        return min(score, BIG_SCORE)
    return score


def extras(image, parts, rect=None, angle=0.0, cancelled=None, folder=None,
           use_library=True, any_angle=False):
    """Parts the network did not box: more of each kind it found (by that
    kind's best picture), and library kinds (by their look). Each:
    {"box", "angle", "score", "type" (an existing type, or None for a library
    kind), "kind": library id, "name", "how"}."""
    from vision_station.core import part_finder as pf
    H, W = image.shape[:2]
    area = [0, 0, W, H] if rect is None else rect
    out = []
    seen = list(parts)
    by_type, counts = {}, {}
    for p in parts:
        t = p.get("type", 0)
        counts[t] = counts.get(t, 0) + 1
        if t not in by_type or p.get("score", 0) > by_type[t].get("score", 0):
            by_type[t] = p
    for t in sorted(by_type, key=lambda t: -counts[t])[:MAX_KINDS]:
        if cancelled and cancelled():
            return out
        if counts[t] < COMPLETE_MIN_FOUND and not _distinct(image, by_type[t]):
            continue
        # each look among the kind's parts: a member no earlier picture of
        # the kind matched is searched too (one R15 style's picture matched
        # only itself; the row of the other style, found by the network at
        # 0.24-0.32, was never completed)
        members = sorted([p for p in parts if p.get("type", 0) == t],
                         key=lambda p: -p.get("score", 0))
        matched, added = [], 0
        for m in members[:LOOKS]:
            if min(m["box"][2], m["box"][3]) < COMPLETE_MIN_SIDE or _overlaps(m, matched):
                continue
            tpl = pf._part_patch(image, m)
            if tpl is None or tpl.size == 0 or _texture(tpl) < MIN_TEXTURE:
                continue
            got = _search(image, area, angle, tpl, _score_for(tpl, COMPLETE_SCORE), cancelled,
                          any_angle)
            matched += got
            got = [f for f in got if not _overlaps(f, seen)]
            # never more than the kind's own count again (and a few): a flood
            # is a picture that matches the board, not a row of missed parts
            got = sorted(_on_board(image, area, got), key=lambda f: -f["score"])
            got = got[:max(0, max(CAP_MIN, CAP_FACTOR * counts[t]) - added)]
            for f in got:
                f.update(type=t, how="like %s" % pf.type_name(t))
                out.append(f)
                seen.append(f)
            added += len(got)
    if not use_library:
        return out
    for e in entries(folder):
        if cancelled and cancelled():
            return out
        tpl = picture(e, folder)
        if tpl is None or min(tpl.shape[:2]) < MIN_SIDE:
            continue
        if min(tpl.shape[:2]) > min(area[2], area[3]) * 1.5:
            continue
        got = _search(image, area, angle, tpl, _score_for(tpl, LIBRARY_SCORE), cancelled,
                      any_angle)
        got = _on_board(image, area, [f for f in got if not _overlaps(f, seen)])
        for f in got:
            f.update(type=None, kind=e["id"], name=e.get("name", ""), how="library")
            out.append(f)
            seen.append(f)
    return out


def merge(result, found):
    """The network's result with `found` added: completed parts keep their
    kind's type; each library kind becomes a type of its own, named as it was
    named when kept (result["names"])."""
    parts = list(result["parts"])
    names = dict(result.get("names") or {})
    next_t = (max([p.get("type", 0) for p in parts]) + 1) if parts else 0
    kind_type = {}
    for f in found:
        p = dict(f)
        if p.get("type") is None:
            k = p.get("kind")
            if k not in kind_type:
                kind_type[k] = next_t
                if p.get("name"):
                    names[next_t] = p["name"]
                next_t += 1
            p["type"] = kind_type[k]
        if not p.get("angle"):
            p.pop("angle", None)
        parts.append(p)
    parts.sort(key=lambda p: (p["type"], p["box"][1] // 40, p["box"][0]))
    out = dict(result, parts=parts, names=names)
    out["types"] = (max(p["type"] for p in parts) + 1) if parts else 0
    return out
