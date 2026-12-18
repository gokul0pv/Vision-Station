"""Find parts: every component in an area, found by a neural network on the
graphics card, so they do not have to be boxed one at a time.

The network is our own one-class "part" detector, trained with Vision on
Rust (models/parts/parts_general.onnx, scripts/make_part_model.py) on public
PCB pictures (FICS-PCB) and the line's own boards: 640 px tiles, box + score.
It replaced Ultralytics YOLOE-26s (AGPL-3.0), which is no longer used even
when a developer PC still has it. On a line board neither had
been taught (129 checked parts, the area round them selected, default
sensitivity): ours found 38 in 1.8 s, YOLOE 27 in 27.5 s; once that board's
checked parts were taught too, 88. It is surer of what it finds but proposes
only kinds of part it was taught: it misses the black inductors and round
capacitors YOLOE also boxed.

What turns its raw boxes into a parts list:

  tiles      The area is searched at the camera's full resolution in
             overlapping 1280-pixel tiles, so a 0402 resistor is still a dozen
             pixels and not one; and once more as a whole, scaled down, for
             parts bigger than a tile. A box cut by a tile's inner edge is
             left to the neighbouring tile or the whole-area pass.
  merging    Duplicates from overlapping passes are merged; a box that is
             really a group -- one drawn round a row of capacitors -- is
             dropped in favour of its members.
  board      A box that is mostly bare board (the same colour as the board
             round it: silkscreen, an empty pad field) is not a part.
  types      Parts are grouped by appearance (ResNet-18 features, the same
             network the Trained surface check uses) and size, so twelve
             identical inductors become "type A x 12" to name or drop at once.

Everything found is only a proposal: the user sees it, drops types or single
boxes, and only what is kept becomes "Part present" checks -- each an ordinary
check with an ordinary box to move, resize or delete.
"""
import os
import time

import cv2
import numpy as np

from vision_station import paths

OWN = paths.model("parts", "parts_general.onnx")
GENERAL = OWN
# A detector trained on the line's own board, on this PC's GPU
# (scripts/train_parts.py): one class, input 1280, box + score -- the same
# output this file reads from the general model. NOT the default: its labels
# were the parts the general model found in most pictures, and the small
# components flicker -- so it learned the tray's holes, the cages and the big
# parts, and found none of the small components round the socket (the general
# model: 35). Choosing one's own parts in an area needs the general model.
# VS_PART_MODEL=<path> picks a model.
TRAINED = paths.model("parts", "parts_trained.onnx")
MODEL = os.environ.get("VS_PART_MODEL") or GENERAL


def model_name():
    """'trained for this board' or 'general', for the window to say."""
    return "trained for this board" if os.path.abspath(MODEL) == os.path.abspath(TRAINED) \
        else "general"
SIZE = 1280              # the model's input
OVERLAP = 256            # tile overlap at full resolution


def available():
    return os.path.exists(MODEL)


def _runtime():
    from vision_station.core import inference
    return inference


def _device():
    """GPU whenever there is one, unless CPU was chosen by hand. A PC with
    many cores runs the checks on the processor (side by side, faster); Find
    parts is one big search, 2-4 times faster on the graphics card (same
    parts found on both)."""
    if os.environ.get("VS_DEVICE", "").strip().upper() == "CPU" and             not os.environ.get("VS_DEVICE_AUTO"):
        return "CPU"
    return "GPU" if _runtime().ort_gpu_providers() else "CPU"


_NET = {}


def _net():
    dev = _device()
    if dev not in _NET:
        try:
            _NET[dev] = _runtime().load(MODEL, "onnxruntime", "accuracy", dev)
        except Exception:
            if dev != "GPU":
                raise
            _NET[dev] = _runtime().load(MODEL, "onnxruntime", "accuracy", "CPU")
    return _NET[dev]


def _size():
    """The model's input side: 640 for the general model, 1280 for a board
    model trained at 1280. Tiles are cut at this size (at native zoom)."""
    try:
        d = _net().input_shape()[2]
        return int(d) if isinstance(d, int) and d >= 32 else SIZE
    except Exception:
        return SIZE


def device_name():
    try:
        return "GPU" if any(p != "CPUExecutionProvider" for p in _net().providers) else "CPU"
    except Exception:
        return "unavailable"


# ---------------------------------------------------------------- the network
def _letterbox(img, size=None):
    size = size or _size()
    h, w = img.shape[:2]
    s = min(size / float(w), size / float(h))
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    if (nw, nh) != (w, h):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[:nh, :nw] = img
    return canvas, s


# A pass keeps boxes up to this share of its input's side. Bigger ones are
# mostly the network calling the whole tile "an object" -- at full
# resolution, boxes over half a tile scored a median 0.66, above most real
# parts. A part that big is seen properly by the next, coarser pass.
MAX_SIDE = 0.45


def _infer(img, max_side=MAX_SIDE):
    """Raw candidates in img's pixels: (boxes x1y1x2y2 N x 4, scores N)."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    size = _size()
    lb, s = _letterbox(img, size)
    x = lb[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    out = _net()(x)[0][0]                      # box 4, score x N
    score = out[4]
    keep = (score >= 0.02) & (np.maximum(out[2], out[3]) <= max_side * size)
    cx, cy, w, h = out[0, keep], out[1, keep], out[2, keep], out[3, keep]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1) / s
    return boxes.astype(np.float32), score[keep].astype(np.float32)


def _nms(boxes, scores, iou=0.5):
    if len(boxes) == 0:
        return np.zeros(0, int)
    xywh = [[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])] for b in boxes]
    idx = cv2.dnn.NMSBoxes(xywh, [float(s) for s in scores], 0.0, iou)
    return np.array(idx, int).reshape(-1)


def _starts(n, tile, overlap):
    if n <= tile:
        return [0]
    step = tile - overlap
    out = list(range(0, n - tile, step))
    out.append(n - tile)
    return sorted(set(out))


# Tile passes: magnified for small parts, native, reduced for big ones. The
# own model learned parts at about half size (teaching tiles are zoomed 0.5),
# so mid-sized parts score best reduced: a row of dark moulded parts 47x74 px
# scored 0.00 at native size and 0.95 at about 0.6. The 0.4 pass added 8
# checked parts over three line jobs (areas round their checks), lost none.
ZOOMS = (2.0, 1.0, 0.6, 0.4)
TRAINED_ZOOMS = (2.0, 1.0, 0.6)   # a board model is cut at these (scripts/train_parts.py)


def _zooms():
    return TRAINED_ZOOMS if _is_trained() else ZOOMS


def candidates(img, conf=0.10, progress=None, zooms=None):
    """Every box the network proposes in img, from tiles at each zoom (2 =
    magnified twice, for parts of a few dozen pixels) and a whole-image
    pass, before any of the clean-up. (boxes, scores).

    Each tile is shown at exactly its pass's zoom, also when img is smaller
    than a tile: fitting a small area to the input instead showed the 0.6
    pass at 0.75 (or magnified it), and the parts that pass is for went."""
    h, w = img.shape[:2]
    all_b, all_s = [], []
    tiles = []
    size = _size()
    zooms = zooms or _zooms()
    for z in zooms:
        src = int(round(size / z))
        ov = int(round(OVERLAP * size / SIZE / z))
        if z <= 1.0 or max(h, w) > src * 0.75:
            tiles += [(x, y, src, z) for y in _starts(h, src, ov) for x in _starts(w, src, ov)]
    passes = len(tiles) + (1 if max(h, w) > size else 0)
    done = 0
    for x0, y0, src, z in tiles:
        tile = img[y0:y0 + src, x0:x0 + src]
        th, tw = tile.shape[:2]
        if z != 1.0:
            tile = cv2.resize(tile, (max(1, int(round(tw * z))), max(1, int(round(th * z)))),
                              interpolation=cv2.INTER_CUBIC if z > 1.0 else cv2.INTER_AREA)
        b, s = _infer(tile)
        b = b / z
        k = s >= conf
        b, s = b[k], s[k]
        # cut by an inner tile edge: another pass sees it whole
        m = 6 / z
        inner = ((b[:, 0] < m) & (x0 > 0)) | ((b[:, 1] < m) & (y0 > 0)) | \
                ((b[:, 2] > tw - m) & (x0 + tw < w)) | ((b[:, 3] > th - m) & (y0 + th < h))
        b, s = b[~inner], s[~inner]
        all_b.append(b + np.float32([x0, y0, x0, y0]))
        all_s.append(s)
        done += 1
        if progress:
            progress(done, passes)
    if max(h, w) > size:
        b, s = _infer(img, max_side=0.6)     # the coarsest pass: big parts
        k = s >= conf
        all_b.append(b[k])
        all_s.append(s[k])
        done += 1
        if progress:
            progress(done, passes)
    b = np.concatenate(all_b) if all_b else np.zeros((0, 4), np.float32)
    s = np.concatenate(all_s) if all_s else np.zeros(0, np.float32)
    b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0, w)
    b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0, h)
    return b, s


# ---------------------------------------------------------------- clean-up
def _area(b):
    return np.maximum(0, b[..., 2] - b[..., 0]) * np.maximum(0, b[..., 3] - b[..., 1])


def _inter(a, b):
    """Intersection areas, a: N x 4, b: M x 4 -> N x M."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    return np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)


def drop_groups_and_duplicates(boxes, scores, others=None, other_scores=None):
    """Indices kept. Biggest first, a box with two or more smaller boxes
    inside it is either ONE part with details -- an SFP cage, a socket, a
    connector block -- or a GROUP drawn round several parts. The network
    says which: it is surer of a real part than of any detail on it, and
    surer of the parts in a group than of the group. So the more confident
    side wins: the container's details are dropped, or the container is.
    (Telling them apart by colour -- does board show inside? -- failed on a
    real board: its green is lighter in the middle than at the edges.)
    A box mostly inside another of about its size is a duplicate.
    `others` are weaker candidates that count as a group's members when the
    container is weaker than they are, but are never kept themselves."""
    n = len(boxes)
    if n == 0:
        return np.zeros(0, int)
    area = _area(boxes)
    inter = _inter(boxes, boxes)
    np.fill_diagonal(inter, 0)
    inside = inter / np.maximum(area[:, None], 1e-6)          # [i, j]: share of i inside j
    keep = np.ones(n, bool)
    have_others = others is not None and len(others)
    if have_others:
        oarea = _area(others)
        o_in = _inter(others, boxes) / np.maximum(oarea[:, None], 1e-6)   # [k, i]
    order = np.argsort(-area)                                 # biggest first
    for i in order:
        if not keep[i]:
            continue
        inner = (inside[:, i] > 0.85) & (area < area[i] * 0.5) & keep
        members = np.where(inner)[0]
        cover = area[members].sum()
        count = len(members)
        best = float(scores[members].max()) if count else 0.0
        if have_others:
            om = (o_in[:, i] > 0.85) & (oarea < area[i] * 0.5)
            if om.any():
                # union-ish coverage: the members' boxes painted on a grid
                count = max(count, int(om.sum()))
                cover = max(cover, _coverage(boxes[i], others[om]))
                if other_scores is not None:
                    best = max(best, float(other_scores[om].max()))
        if count < 2 or cover <= 0.30 * area[i]:
            continue
        if scores[i] > best:
            keep[inner] = False                               # details of one part
        else:
            keep[i] = False                                   # a group: keep its parts
    for i in np.argsort(scores):                              # weakest first
        if not keep[i]:
            continue
        twin = (inside[i] > 0.75) & (area >= area[i] * 0.6) & (area <= area[i] / 0.6) & keep
        twin[i] = False
        if twin.any() and scores[twin].max() >= scores[i]:
            keep[i] = False
    return np.where(keep)[0]


def _coverage(box, members, grid=64):
    """Area of `box` covered by the union of member boxes (approximate)."""
    x1, y1, x2, y2 = [float(v) for v in box]
    w, h = max(1e-6, x2 - x1), max(1e-6, y2 - y1)
    m = np.zeros((grid, grid), bool)
    for b in members:
        a = int(np.clip((b[0] - x1) / w * grid, 0, grid))
        c = int(np.clip(np.ceil((b[2] - x1) / w * grid), 0, grid))
        d = int(np.clip((b[1] - y1) / h * grid, 0, grid))
        e = int(np.clip(np.ceil((b[3] - y1) / h * grid), 0, grid))
        m[d:e, a:c] = True
    return float(m.mean()) * w * h


def board_colour(img, boxes):
    """The board's colour in Lab: the most common colour among the pixels no
    box covers. The most common, not the median: a selection that takes in
    some of the black fixture round the board must not drag the 'board'
    colour towards black.

    With many boxes (a whole picture) it is taken from a thin ring round each
    box instead, every box counting alike, and by hue first (a, b), lightness
    after: there the fixture can outnumber the board, and a board's green
    spreads over many lightness steps (lighter in the middle) while the black
    tray and white cages each fill one -- the tray won, every part's ring was
    'not board', and a line board's 31 proposed checked parts all went.
    Parts sit on the board, so the board is what is round them."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    H, W = img.shape[:2]
    if len(boxes) >= 8:
        rng = np.random.default_rng(0)
        cover = np.zeros(img.shape[:2], bool)
        for b in boxes.astype(int):
            cover[max(0, b[1]):max(0, b[3]), max(0, b[0]):max(0, b[2])] = True
        ring = []
        for b in boxes.astype(int):
            x1, y1, x2, y2 = (int(v) for v in b)
            m = max(4, int(0.25 * min(x2 - x1, y2 - y1)))
            X1, Y1, X2, Y2 = max(0, x1 - m), max(0, y1 - m), min(W, x2 + m), min(H, y2 + m)
            if X2 <= X1 or Y2 <= Y1:
                continue
            free = ~cover[Y1:Y2, X1:X2]
            px = lab[Y1:Y2, X1:X2][free]
            if len(px) > 64:
                px = px[rng.choice(len(px), 64, replace=False)]
            ring.append(px)
        pts = np.concatenate(ring).reshape(-1, 3) if ring else np.zeros((0, 3), np.uint8)
        # blown-out pixels carry no colour: never the board
        pts = pts[pts[:, 0] < 250]
        if len(pts) >= 100:
            # the most common hue counted with its neighbouring bins: a board's
            # green spreads over several bins, white or grey sits in one, and
            # by single bins a white socket area won on a board turned 30 deg
            q = (pts[:, 1:] // 6).astype(np.int32)
            hist = np.zeros((44, 44), np.float32)
            np.add.at(hist, (q[:, 0], q[:, 1]), 1.0)
            near = cv2.boxFilter(hist, -1, (3, 3), normalize=False,
                                 borderType=cv2.BORDER_CONSTANT)
            ia, ib = np.unravel_index(int(np.argmax(near)), near.shape)
            top = pts[(np.abs(q[:, 0] - ia) <= 1) & (np.abs(q[:, 1] - ib) <= 1)]
            return np.median(top, axis=0).astype(np.float32), lab
    step = max(1, int(np.sqrt(img.shape[0] * img.shape[1] / 250000.0)))
    mask = np.ones(img.shape[:2], bool)
    for b in boxes.astype(int):
        mask[b[1]:b[3], b[0]:b[2]] = False
    pts = lab[::step, ::step][mask[::step, ::step]]
    if len(pts) < 100:
        pts = lab[::step, ::step].reshape(-1, 3)
    pts = pts.reshape(-1, 3)
    q = (pts // 12).astype(np.int32)
    key = q[:, 0] * 10000 + q[:, 1] * 100 + q[:, 2]
    vals, counts = np.unique(key, return_counts=True)
    top = vals[np.argmax(counts)]
    return np.median(pts[key == top], axis=0).astype(np.float32), lab


def _differs(lab, board, x1, y1, x2, y2, delta, budget=4000):
    patch = lab[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
    if patch.size == 0:
        return None
    step = max(1, int(np.sqrt(patch.shape[0] * patch.shape[1] / float(budget))))
    p = patch[::step, ::step].reshape(-1, 3).astype(np.float32)
    return np.sqrt(((p - board) ** 2).sum(axis=1)) > delta


def foreground_share(lab, box, board, delta=22.0):
    """Share of a box's pixels that are not board."""
    x1, y1, x2, y2 = [int(v) for v in box]
    d = _differs(lab, board, x1, y1, x2, y2, delta)
    return 0.0 if d is None else float(d.mean())


def board_around(lab, box, board, delta=22.0):
    """Share of a ring round the box that is board: about none for a hole
    in the fixture beside the board, plenty for anything mounted on it."""
    x1, y1, x2, y2 = [int(v) for v in box]
    m = max(4, int(0.25 * min(x2 - x1, y2 - y1)))
    H, W = lab.shape[:2]
    parts = []
    for a, b, c, d in ((x1 - m, y1 - m, x2 + m, y1), (x1 - m, y2, x2 + m, y2 + m),
                       (x1 - m, y1, x1, y2), (x2, y1, x2 + m, y2)):
        r = _differs(lab, board, max(0, a), max(0, b), min(W, c), min(H, d), delta, 1000)
        if r is not None and r.size:
            parts.append(r)
    if not parts:
        return 1.0
    return float(1.0 - np.concatenate(parts).mean())


# ---------------------------------------------------------------- types
def _embed(img, boxes, patches=None):
    """One appearance vector per box (unit length): ResNet-18 features pooled
    over the patch, plus its colour. None when the backbone is missing.
    patches: the parts' pictures already cut out (upright to each part) --
    then img and boxes are not used."""
    try:
        from vision_station.tools import deep_surface as ds
        if not ds.available():
            return None
        net = ds._net()
    except Exception:
        return None
    mean = np.float32([0.485, 0.456, 0.406]) * 255.0
    std = np.float32([0.229, 0.224, 0.225]) * 255.0
    out = []
    batch = []

    def flush():
        if not batch:
            return
        x = np.stack(batch)
        f2, f3 = net(x)[:2]
        v = np.concatenate([f2.mean(axis=(2, 3)), f3.mean(axis=(2, 3))], 1)
        out.extend(list(v))
        batch.clear()

    if patches is None:
        patches = [img[b[1]:b[3], b[0]:b[2]] for b in boxes.astype(int)]
    for p in patches:
        if p.size == 0:
            p = np.zeros((8, 8, 3), np.uint8)
        # orientation-free: a part turned 90 degrees is the same part
        if p.shape[0] > p.shape[1] * 1.15:
            p = cv2.rotate(p, cv2.ROTATE_90_CLOCKWISE)
        p = cv2.resize(p, (96, 64), interpolation=cv2.INTER_AREA)
        batch.append(((p[:, :, ::-1].astype(np.float32) - mean) / std).transpose(2, 0, 1))
        if len(batch) == 32:
            flush()
    flush()
    v = np.array(out, np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-6
    return v


def group_types(img, boxes, similarity=0.86, size_tol=0.30, patches=None):
    """A type number per box, 0 for the most common type. Parts are one type
    when they look alike and are about the same size (either way round).
    patches: each part's picture, upright to the part (parts found at an
    angle); boxes then only give the sizes."""
    n = len(boxes)
    if n == 0:
        return np.zeros(0, int)
    vec = _embed(img, boxes, patches)
    wh = np.stack([boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]], 1)
    long_ = wh.max(1)
    short = wh.min(1)
    if vec is None:                            # no backbone: mean colour only
        if patches is None:
            patches = [img[int(b[1]):int(b[3]), int(b[0]):int(b[2])] for b in boxes]
        vec = np.array([cv2.mean(p)[:3] if p.size else (0, 0, 0) for p in patches],
                       np.float32)
        vec /= np.linalg.norm(vec, axis=1, keepdims=True) + 1e-6
        similarity = max(similarity, 0.995)
    sim = vec @ vec.T
    same_size = (np.abs(np.log(long_[:, None] / long_[None, :])) < size_tol) & \
                (np.abs(np.log(short[:, None] / short[None, :])) < size_tol)
    link = (sim >= similarity) & same_size
    # connected groups, but each joined through its most typical member: a
    # chain of slightly-different parts must not end up as one type
    label = -np.ones(n, int)
    order = np.argsort(-link.sum(1))
    t = 0
    for i in order:
        if label[i] >= 0:
            continue
        members = np.where(link[i] & (label < 0))[0]
        label[members] = t
        label[i] = t
        t += 1
    counts = np.bincount(label)
    rank = np.argsort(-counts, kind="stable")
    remap = np.empty_like(rank)
    remap[rank] = np.arange(len(rank))
    return remap[label]


def type_name(k):
    """0 -> 'A', 25 -> 'Z', 26 -> 'AA'."""
    s = ""
    k += 1
    while k:
        k, r = divmod(k - 1, 26)
        s = chr(65 + r) + s
    return s


# ---------------------------------------------------------------- the whole job
# The model trained for one board (scripts/train_parts.py) learned it in the
# tiles it was cut into -- always at the same places of the picture. Tiles cut
# from an area start elsewhere, and there it found next to nothing: 5
# candidates where the general model had 567, one part in an area of dozens.
# So for an area it looks at the whole picture, cut as it was taught, and the
# finds inside the area are kept. The whole picture's finds are kept for the
# next area of the same picture.
_WHOLE = {}


def _is_trained():
    return os.path.abspath(MODEL) == os.path.abspath(TRAINED)


def _area_from_whole(image, rect, progress=None):
    rx, ry, rw, rh = rect
    key = (os.path.abspath(MODEL), image.shape, image.ctypes.data,
           int(image[::97, ::89].sum()))
    if _WHOLE.get("key") != key:
        img = image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        _WHOLE.clear()
        _WHOLE["raw"] = candidates(img, conf=0.05, progress=progress)
        _WHOLE["key"] = key
    return _inside(*_WHOLE["raw"], rect)


def _inside(b, s, rect):
    """Boxes (image coordinates) with at least 80 % inside rect, moved into
    the area's coordinates and clipped to it."""
    rx, ry, rw, rh = rect
    if not len(b):
        return b, s
    ix = np.clip(np.minimum(b[:, 2], rx + rw) - np.maximum(b[:, 0], rx), 0, None)
    iy = np.clip(np.minimum(b[:, 3], ry + rh) - np.maximum(b[:, 1], ry), 0, None)
    k = ix * iy >= 0.8 * _area(b)
    out = b[k] - np.float32([rx, ry, rx, ry])
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0, rw)
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0, rh)
    return out, s[k]


def _area_with_context(image, rect, progress=None):
    """Candidates for an area seen with the board round it: the area is
    grown (centred, kept inside the picture) to the coarsest tile's source
    size, so every zoom sees it as it would in a whole picture. A thin strip
    selected over a row of 16 dark moulded parts found 3 of them on its own and
    all 16 grown."""
    rx, ry, rw, rh = rect
    H, W = image.shape[:2]
    m = int(round(_size() / min(_zooms())))
    ew, eh = min(W, max(rw, m)), min(H, max(rh, m))
    ex = int(min(max(0, rx - (ew - rw) // 2), W - ew))
    ey = int(min(max(0, ry - (eh - rh) // 2), H - eh))
    crop = image[ey:ey + eh, ex:ex + ew]
    if crop.ndim == 2:
        crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    b, s = candidates(crop, conf=0.05, progress=progress)
    return _inside(b + np.float32([ex, ey, ex, ey]), s, rect)


def find_parts(image, rect=None, sensitivity=0.5, progress=None, raw=None):
    """Parts inside rect ([x, y, w, h], None = whole image), in image
    coordinates. sensitivity 0..1: higher finds fainter parts and more
    clutter. Returns {"parts": [{"box": [x, y, w, h], "score", "type"}],
    "types": n, "ms", "device", "candidates": (boxes, scores)} -- pass the
    candidates back as `raw` to refilter at another sensitivity without
    running the network again."""
    if is_obb():
        return _find_parts_obb(image, rect, sensitivity, progress, raw)
    t0 = time.perf_counter()
    H, W = image.shape[:2]
    if rect is None:
        rx, ry, rw, rh = 0, 0, W, H
    else:
        rx, ry, rw, rh = [int(round(v)) for v in rect]
        rx, ry = max(0, rx), max(0, ry)
        rw, rh = min(W - rx, rw), min(H - ry, rh)
    crop = image[ry:ry + rh, rx:rx + rw]
    if crop.size == 0:
        return {"parts": [], "types": 0, "ms": 0.0, "device": "", "candidates": None}
    if crop.ndim == 2:
        crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)

    if raw is None:
        if rect is not None and _is_trained():
            raw = _area_from_whole(image, (rx, ry, rw, rh), progress)
        elif rect is not None:
            raw = _area_with_context(image, (rx, ry, rw, rh), progress)
        else:
            raw = candidates(crop, conf=0.05, progress=progress)
    boxes, scores = raw
    sens = float(min(1.0, max(0.0, sensitivity)))
    conf = 0.40 - 0.34 * sens                # 0 -> 0.40, 0.5 -> 0.23, 1 -> 0.06
    k = scores >= conf
    b, s = boxes[k], scores[k]

    # size limits: nothing smaller than a few pixels, nothing that is most
    # of the area (that is the board, or the selection itself)
    wh = np.stack([b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1) if len(b) else np.zeros((0, 2))
    ok = (wh.min(1) >= 6) & (_area(b) <= 0.25 * rw * rh) if len(b) else np.zeros(0, bool)
    b, s = b[ok], s[ok]
    keep = _nms(b, s, 0.55)
    b, s = b[keep], s[keep]

    if len(b):
        # bare board (silkscreen, empty pads) is not a part; nor is anything
        # with no board round it at all (the fixture beside the board)
        board, lab = board_colour(crop, b)
        fg = np.array([foreground_share(lab, x, board) for x in b])
        ring = np.array([board_around(lab, x, board, delta=40.0) for x in b])
        ok = (fg >= 0.18) & (ring >= 0.08)
        b, s = b[ok], s[ok]
        wk = (scores >= 0.06) & (_area(boxes) <= 0.25 * rw * rh)
        weak, wsc = boxes[wk], scores[wk]
        if len(weak):
            k = _nms(weak, wsc, 0.6)
            weak, wsc = weak[k], wsc[k]
        keep = drop_groups_and_duplicates(b, s, others=weak, other_scores=wsc)
        b, s = b[keep], s[keep]

    types = group_types(crop, b) if len(b) else np.zeros(0, int)
    parts = []
    for box, sc, ty in zip(b, s, types):
        x1, y1, x2, y2 = [float(v) for v in box]
        parts.append({"box": [int(round(x1)) + rx, int(round(y1)) + ry,
                              max(1, int(round(x2 - x1))), max(1, int(round(y2 - y1)))],
                      "score": round(float(sc), 3), "type": int(ty)})
    parts.sort(key=lambda p: (p["type"], p["box"][1] // 40, p["box"][0]))
    return {"parts": parts, "types": int(types.max()) + 1 if len(types) else 0,
            "ms": (time.perf_counter() - t0) * 1000.0, "device": device_name(),
            "candidates": raw}


# ---------------------------------------------------------------- rotated boxes
# A rotated-box ("OBB") model -- Ultralytics YOLO11-OBB trained on the part
# tiles turned to every angle -- gives each part its own box and angle in one
# pass, so a part or a board at any angle needs no turned copies. Known by
# the "task: obb" Ultralytics writes into the ONNX file. Output (1, 4+nc+1, N):
# cx, cy, w, h, scores, angle (radians, clockwise on screen).
def is_obb():
    try:
        return str(_net().metadata().get("task", "")).strip().lower() == "obb"
    except Exception:
        return False


def _infer_obb(img, max_side=MAX_SIDE):
    """(rboxes N x 5: cx, cy, w, h, angle degrees -- in img's pixels, scores)."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    size = _size()
    lb, s = _letterbox(img, size)
    x = lb[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    out = _net()(x)[0][0]
    score = out[4:-1].max(0)
    keep = (score >= 0.02) & (np.maximum(out[2], out[3]) <= max_side * size)
    rb = np.stack([out[0, keep] / s, out[1, keep] / s, out[2, keep] / s, out[3, keep] / s,
                   np.degrees(out[-1, keep])], 1)
    return rb.astype(np.float32), score[keep].astype(np.float32)


def _envelope(rb):
    """Upright boxes x1y1x2y2 round rotated ones."""
    if not len(rb):
        return np.zeros((0, 4), np.float32)
    a = np.radians(rb[:, 4])
    c, s = np.abs(np.cos(a)), np.abs(np.sin(a))
    hw = (rb[:, 2] * c + rb[:, 3] * s) / 2
    hh = (rb[:, 2] * s + rb[:, 3] * c) / 2
    return np.stack([rb[:, 0] - hw, rb[:, 1] - hh, rb[:, 0] + hw, rb[:, 1] + hh], 1)


def candidates_obb(img, conf=0.05, progress=None, zooms=None):
    """As candidates(), for a rotated-box model: (rboxes N x 5, scores)."""
    h, w = img.shape[:2]
    size = _size()
    zooms = zooms or _zooms()
    tiles = []
    for z in zooms:
        src = int(round(size / z))
        ov = int(round(OVERLAP * size / SIZE / z))
        if z <= 1.0 or max(h, w) > src * 0.75:
            tiles += [(x, y, src, z) for y in _starts(h, src, ov) for x in _starts(w, src, ov)]
    passes = len(tiles) + (1 if max(h, w) > size else 0)
    all_r, all_s = [], []
    for done, (x0, y0, src, z) in enumerate(tiles, 1):
        tile = img[y0:y0 + src, x0:x0 + src]
        th, tw = tile.shape[:2]
        if z != 1.0:
            tile = cv2.resize(tile, (max(1, int(round(tw * z))), max(1, int(round(th * z)))),
                              interpolation=cv2.INTER_CUBIC if z > 1.0 else cv2.INTER_AREA)
        rb, sc = _infer_obb(tile)
        rb[:, :4] /= z
        k = sc >= conf
        rb, sc = rb[k], sc[k]
        e = _envelope(rb)
        m = 6 / z
        inner = ((e[:, 0] < m) & (x0 > 0)) | ((e[:, 1] < m) & (y0 > 0)) | \
                ((e[:, 2] > tw - m) & (x0 + tw < w)) | ((e[:, 3] > th - m) & (y0 + th < h))
        rb, sc = rb[~inner], sc[~inner]
        rb[:, 0] += x0
        rb[:, 1] += y0
        all_r.append(rb)
        all_s.append(sc)
        if progress:
            progress(done, passes)
    if max(h, w) > size:
        rb, sc = _infer_obb(img, max_side=0.6)
        k = sc >= conf
        all_r.append(rb[k])
        all_s.append(sc[k])
        if progress:
            progress(passes, passes)
    rb = np.concatenate(all_r) if all_r else np.zeros((0, 5), np.float32)
    sc = np.concatenate(all_s) if all_s else np.zeros(0, np.float32)
    return rb, sc


def _fold(w, h, a):
    """(w, h, angle) of the same rotated box with the angle in (-45, 45]:
    a part at 80 degrees is the same box as one at -10 with w and h swapped."""
    a = (float(a) + 90.0) % 180.0 - 90.0           # [-90, 90)
    if a > 45.0:
        return h, w, a - 90.0
    if a <= -45.0:
        return h, w, a + 90.0
    return w, h, a


SNAP_DEG = 3.0


def _find_parts_obb(image, rect=None, sensitivity=0.5, progress=None, raw=None):
    """find_parts with a rotated-box model: the same clean-up on each part's
    upright envelope, parts returned with their own "angle"."""
    t0 = time.perf_counter()
    H, W = image.shape[:2]
    if rect is None:
        rx, ry, rw, rh = 0, 0, W, H
    else:
        rx, ry, rw, rh = [int(round(v)) for v in rect]
        rx, ry = max(0, rx), max(0, ry)
        rw, rh = min(W - rx, rw), min(H - ry, rh)
    crop = image[ry:ry + rh, rx:rx + rw]
    if crop.size == 0:
        return {"parts": [], "types": 0, "ms": 0.0, "device": "", "candidates": None}
    if crop.ndim == 2:
        crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    if raw is None:
        # the area seen with the board round it, as for the upright model
        m = int(round(_size() / min(_zooms())))
        ew, eh = min(W, max(rw, m)), min(H, max(rh, m))
        ex = int(min(max(0, rx - (ew - rw) // 2), W - ew))
        ey = int(min(max(0, ry - (eh - rh) // 2), H - eh))
        big = image[ey:ey + eh, ex:ex + ew]
        if big.ndim == 2:
            big = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)
        rb, sc = candidates_obb(big, conf=0.05, progress=progress)
        rb[:, 0] += ex - rx
        rb[:, 1] += ey - ry
        inside = (rb[:, 0] >= 0) & (rb[:, 0] < rw) & (rb[:, 1] >= 0) & (rb[:, 1] < rh)
        raw = (rb[inside], sc[inside])
    rb, sc = raw
    sens = float(min(1.0, max(0.0, sensitivity)))
    conf = 0.40 - 0.34 * sens
    k = sc >= conf
    rb, sc = rb[k], sc[k]
    if len(rb):
        ok = (rb[:, 2:4].min(1) >= 6) & (rb[:, 2] * rb[:, 3] <= 0.25 * rw * rh)
        rb, sc = rb[ok], sc[ok]
    if len(rb):
        idx = cv2.dnn.NMSBoxesRotated(
            [((float(r[0]), float(r[1])), (float(r[2]), float(r[3])), float(r[4])) for r in rb],
            [float(v) for v in sc], 0.0, 0.55)
        idx = np.array(idx, int).reshape(-1)
        rb, sc = rb[idx], sc[idx]
    if len(rb):
        env = _envelope(rb)
        board, lab = board_colour(crop, env)
        fg = np.array([foreground_share(lab, x, board) for x in env])
        ring = np.array([board_around(lab, x, board, delta=40.0) for x in env])
        ok = (fg >= 0.18) & (ring >= 0.08)
        rb, sc, env = rb[ok], sc[ok], env[ok]
        keep = drop_groups_and_duplicates(env, sc)
        rb, sc = rb[keep], sc[keep]
    parts = []
    for r, s_ in zip(rb, sc):
        cx, cy, w, h, a = [float(v) for v in r]
        w, h, a = _fold(w, h, a)
        # straight parts read 1-3 degrees off on a straight board: kept straight
        if abs(a) < SNAP_DEG:
            a = 0.0
        p = {"box": [int(round(cx - w / 2)) + rx, int(round(cy - h / 2)) + ry,
                     max(1, int(round(w))), max(1, int(round(h)))],
             "score": round(float(s_), 3)}
        if a:
            p["angle"] = round(a, 2)
        parts.append(p)
    if parts:
        boxes = np.float32([[0, 0, p["box"][2], p["box"][3]] for p in parts])
        types = group_types(image, boxes, patches=[_part_patch(image, p) for p in parts])
        for p, t in zip(parts, types):
            p["type"] = int(t)
    parts.sort(key=lambda p: (p["type"], p["box"][1] // 40, p["box"][0]))
    return {"parts": parts, "types": (max(p["type"] for p in parts) + 1) if parts else 0,
            "ms": (time.perf_counter() - t0) * 1000.0, "device": device_name(),
            "candidates": raw}


# ---------------------------------------------------------------- any angle
# The network only knows parts square to the picture (every board it was
# taught lay straight): in a picture turned 30 or 45 degrees it proposed
# nothing at all -- not one raw box. So a turned area is never searched as a
# turned copy alone. The picture is searched as it is, and once more turned
# by the area's angle (parts the area was turned to fit), and for "any angle"
# at every 15 degrees: a part tilted 0..7 degrees off a pass still scores.
# Turning by 90 is the same pass (parts lie both ways round on a board), so
# angles are taken modulo 90.
TURN_STEP = 22.5


def turn_angles(area_angle=0.0, any_angle=False):
    """The picture turns searched, degrees in (-45, 45], 0 first."""
    out = [0.0]

    def add(a):
        a = (float(a) + 45.0) % 90.0 - 45.0
        a = 45.0 if a == -45.0 else a
        if all(abs((a - b + 45.0) % 90.0 - 45.0) > 3.0 for b in out):
            out.append(round(a, 2))
    add(area_angle)
    if any_angle:
        k = 1
        while k * TURN_STEP <= 45.0 + 1e-6:
            add(k * TURN_STEP)
            add(-k * TURN_STEP)
            k += 1
    return out


def _corners(rect, angle):
    x, y, w, h = [float(v) for v in rect]
    c = ((x + w / 2.0, y + h / 2.0), (w, h), float(angle))
    return cv2.boxPoints(c).astype(np.float32)


def _turn_view(image, area, area_angle, turn):
    """(crop, inner, back) for one pass: the picture round the area turned by
    `turn`, big enough to hold the area and the board round it (as a plain
    area is grown for context); inner = the area's upright bounding box in the
    crop; back(part) puts a part found in the crop onto the picture."""
    import math
    x, y, w, h = [float(v) for v in area]
    cx, cy = x + w / 2.0, y + h / 2.0
    rel = math.radians(float(area_angle) - float(turn))
    c, s = abs(math.cos(rel)), abs(math.sin(rel))
    iw, ih = w * c + h * s, w * s + h * c          # the area seen in the turned crop
    m = _size() / min(_zooms())
    cw, ch = int(round(max(iw, m))), int(round(max(ih, m)))
    crop, back = turned_area(image, [cx - cw / 2.0, cy - ch / 2.0, cw, ch], turn)
    inner = [int(round((cw - iw) / 2.0)), int(round((ch - ih) / 2.0)),
             int(round(iw)), int(round(ih))]
    return crop, inner, back


def edge_angle(patch):
    """(angle, coherence) of a picture's straight edges, modulo 90 degrees,
    clockwise on screen, in (-45, 45]: a part's body and leads run square to
    each other, so a part turned 20 degrees gives 20. coherence 0..1: how
    much the edges agree (a round part, or noise, is near 0)."""
    import math
    g = patch if patch.ndim == 2 else cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    if min(g.shape[:2]) < 5:
        return 0.0, 0.0
    g = cv2.GaussianBlur(g.astype(np.float32), (3, 3), 0)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    w = gx * gx + gy * gy
    tot = float(w.sum())
    if tot <= 1e-6:
        return 0.0, 0.0
    t = np.arctan2(gy, gx) * 4.0
    re, im = float((w * np.cos(t)).sum()), float((w * np.sin(t)).sum())
    a = math.degrees(math.atan2(im, re)) / 4.0
    return (45.0 if a <= -45.0 else a), math.hypot(re, im) / tot


# A find of a turned pass is kept only when its own edges clearly agree that
# it is turned (10 degrees or more; less, the straight pass sees it): in a
# turned copy the network also boxed parts and empty pads that lie square to
# the picture -- tilted boxes that fit nothing (32 on a line board, on bare
# pads and MOSFETs; their edges agreed 0.10-0.35, a turned board's parts more).
MIN_TILT = 10.0
MIN_AGREE = 0.3


def _tilted(image, p):
    """The part's angle from its own edges when it is turned, else None."""
    a, coh = edge_angle(_part_patch(image, p))
    turn = float(p.get("angle", 0.0) or 0.0)
    real = (turn + a + 45.0) % 90.0 - 45.0
    if coh < MIN_AGREE or abs(real) < MIN_TILT:
        return None
    return turn + a


def _wrap90(a):
    return (float(a) + 45.0) % 90.0 - 45.0


def _nearer_turn(image, p):
    """For the area's own turn: the part's edges lie nearer that turn than
    square to the picture. The network still boxes straight parts in a copy
    turned 15-20 degrees (a straight board, the area turned 20: 41 tilted
    boxes on pads and straight parts); a part turned with the area keeps."""
    a, _coh = edge_angle(_part_patch(image, p))
    turn = float(p.get("angle", 0.0) or 0.0)
    return abs(_wrap90(a)) <= abs(_wrap90(turn + a))


def _part_patch(image, p):
    x, y, w, h = p["box"]
    a = float(p.get("angle", 0.0) or 0.0)
    if a:
        return turned_area(image, [x, y, w, h], a)[0]
    H, W = image.shape[:2]
    return image[max(0, y):min(H, y + h), max(0, x):min(W, x + w)]


def find_parts_turned(image, rect=None, angle=0.0, sensitivity=0.5, any_angle=False,
                      progress=None, raw=None, extra=True, cancelled=None):
    """What Find parts shows: the network's parts (_find_parts_net), then
    more of each kind it found and the parts library's kinds, found by
    their look (core/part_library.py). The extra finds are kept with the
    candidates (raw["_extra"]), by the network's parts they were found from:
    moving the sensitivity searches again only when the network's parts
    changed (12-16: they were worked out once, at the first sensitivity --
    raised, the network found more parts but none of their copies)."""
    r = _find_parts_net(image, rect, angle, sensitivity, any_angle, progress, raw)
    if not extra:
        return r
    from vision_station.core import part_library
    cand = r["candidates"] if isinstance(r.get("candidates"), dict) else {0.0: r["candidates"]}
    store = cand.get("_extra") if isinstance(raw, dict) else None
    store = store if isinstance(store, dict) else {}
    key = extras_key(r["parts"])
    found = store.get(key)
    if found is None:
        t0 = time.perf_counter()
        try:
            found = part_library.extras(image, r["parts"], rect, angle, cancelled=cancelled,
                                        any_angle=any_angle)
        except Exception as e:                   # never lose the network's parts
            print("[part library] %s" % e)
            found = []
        r["ms"] += (time.perf_counter() - t0) * 1000.0
    if key not in store and len(store) >= 12:
        store.pop(next(iter(store)))          # the oldest: a few sensitivities kept
    store[key] = found
    cand["_extra"] = store
    r["candidates"] = cand
    r = part_library.merge(r, [f for f in found if not _covered(f, r["parts"])])
    r["extra"] = len([p for p in r["parts"] if p.get("how")])
    return r


def extras_key(parts):
    """The network's parts, as the key of the copies found from them."""
    return tuple(sorted((tuple(int(v) for v in p["box"]), int(p.get("type", 0)),
                         round(float(p.get("angle", 0.0) or 0.0), 1)) for p in parts))


def extras_known(raw, parts):
    """True when the copies of these network parts were already looked for."""
    store = raw.get("_extra") if isinstance(raw, dict) else None
    return isinstance(store, dict) and extras_key(parts) in store


def _covered(f, parts):
    rb = rotated_box(f)
    return any(max(overlap_fraction(rb, rotated_box(q)), overlap_fraction(rotated_box(q), rb)) > 0.3
               for q in parts)


def _find_parts_net(image, rect=None, angle=0.0, sensitivity=0.5, any_angle=False,
                    progress=None, raw=None):
    """find_parts for an area turned by `angle` degrees (as the area box is
    drawn), and with any_angle for parts lying at any angle in it. Parts
    carry "angle" (degrees, as rotated_box) when found turned. Same result as
    find_parts; "candidates" holds every pass's, to give back as `raw`."""
    t0 = time.perf_counter()
    H, W = image.shape[:2]
    area = [0, 0, W, H] if rect is None else [float(v) for v in rect]
    angle = float(angle or 0.0)
    # a rotated-box model gives every part its own angle: no turned copies
    turns = [0.0] if is_obb() else turn_angles(angle, any_angle)
    upright = abs((angle + 180.0) % 360.0 - 180.0) < 1e-6
    if turns == [0.0] and upright:                 # the plain search, unchanged
        r = find_parts(image, rect, sensitivity, progress,
                       raw=raw.get(0.0) if isinstance(raw, dict) else raw)
        r["candidates"] = {0.0: r["candidates"]}
        return r
    raw = dict(raw) if isinstance(raw, dict) else {}
    poly = _corners(area, angle)
    found = []
    for k, turn in enumerate(turns):
        def step(i, n, k=k):
            if progress:
                progress(k * 100 + int(100 * i / max(1, n)), 100 * len(turns))
        if turn == 0.0:
            bx, by = np.floor(poly.min(0)), np.ceil(poly.max(0))
            r = find_parts(image, [bx[0], bx[1], by[0] - bx[0], by[1] - bx[1]], sensitivity,
                           step, raw=raw.get(turn))
            parts = r["parts"]
        else:
            crop, inner, back = _turn_view(image, area, angle, turn)
            r = find_parts(crop, inner, sensitivity, step, raw=raw.get(turn))
            # the area's own turn is the user's word for how its parts lie;
            # the other turns ("any angle") must show it in the parts' edges
            own = k == 1 and turns[1] == turn_angles(angle)[-1] and len(turn_angles(angle)) > 1
            parts = [q for q in (back(p) for p in r["parts"])
                     if (_nearer_turn(image, q) if own else _tilted(image, q) is not None)]
        raw[turn] = r["candidates"]
        for p in parts:
            x, y, w, h = p["box"]
            if cv2.pointPolygonTest(poly, (x + w / 2.0, y + h / 2.0), False) >= 0:
                # a part square to the picture wins a near tie: a 15-degree
                # pass also sees it, a little less sure
                found.append((p["score"] + (0.03 if turn == 0.0 else 0.0), p))
    found.sort(key=lambda t: -t[0])
    kept = []
    for _sc, p in found:
        rb = rotated_box(p)
        if all(max(overlap_fraction(rb, rotated_box(q)), overlap_fraction(rotated_box(q), rb))
               < 0.5 for q in kept):
            kept.append(p)
    if kept:
        boxes = np.float32([[0, 0, p["box"][2], p["box"][3]] for p in kept])
        types = group_types(image, boxes, patches=[_part_patch(image, p) for p in kept])
        for p, t in zip(kept, types):
            p["type"] = int(t)
    kept.sort(key=lambda p: (p["type"], p["box"][1] // 40, p["box"][0]))
    return {"parts": kept, "types": (max(p["type"] for p in kept) + 1) if kept else 0,
            "ms": (time.perf_counter() - t0) * 1000.0, "device": device_name(),
            "candidates": raw}


def rotated_box(part):
    x, y, w, h = part["box"]
    return ((x + w / 2, y + h / 2), (w, h), part.get("angle", 0.0))


def overlap_fraction(box, other):
    """Fraction of the first rotated rectangle covered by the second."""
    (cx, cy), (w, h), _ = box
    (ox, oy), (ow, oh), _ = other
    if abs(cx - ox) + abs(cy - oy) > w + h + ow + oh:
        return 0.0
    _, poly = cv2.rotatedRectangleIntersection(box, other)
    return cv2.contourArea(poly) / (w * h) if poly is not None else 0.0


def find_similar(image, example, rect=None, min_score=0.70, turns=True, max_found=500,
                 area_angle=0.0, cancelled=None, template=None, step=3, angles=None):
    """Find repeated appearances at in-plane angles inside the selected
    rectangle. template: the part's picture (grey or colour) to look for
    instead of the example box -- a part remembered from another picture."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if template is not None:
        template = template if template.ndim == 2 else cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
    else:
        ex, ey, ew, eh = map(round, example)
        template = gray[max(0, ey):max(0, ey + eh), max(0, ex):max(0, ex + ew)]
    if min(template.shape) < 4 or template.std() < 1:
        return []
    if rect is not None and area_angle:
        area, back = turned_area(gray, rect, area_angle)
        rx = ry = 0
    else:
        rx, ry, rw, rh = map(round, rect if rect is not None else (0, 0, w, h))
        area = gray[max(0, ry):max(0, ry + rh), max(0, rx):max(0, rx + rw)]
        rx, ry = max(0, rx), max(0, ry)
        back = lambda part: part
    if not area.size:
        return []
    scale = min(1.0, 32.0 / min(template.shape))

    def scaled(im):
        return cv2.resize(im, (max(1, round(im.shape[1] * scale)),
                               max(1, round(im.shape[0] * scale))), interpolation=cv2.INTER_AREA)

    small = scaled(area).astype(np.float32)
    squared = small * small
    base = scaled(template)
    found = []
    # Sample a full revolution. Keep quarter turns lossless and express the
    # remaining tilt relative to that box for the editor and generated checks.
    for degrees in (sorted(int(a) % 360 for a in angles) if angles is not None
                    else range(0, 360 if turns else 1, int(step))):
        if cancelled and cancelled():
            return []
        quarter = (degrees + 45) // 90
        tilt = degrees - quarter * 90
        t = np.ascontiguousarray(np.rot90(base, -quarter))
        th, tw = t.shape
        if tilt:
            matrix = cv2.getRotationMatrix2D(((tw - 1) / 2, (th - 1) / 2), -tilt, 1)
            bw, bh = np.ceil(np.abs(matrix[:, :2]) @ [tw, th]).astype(int)
            if bh > small.shape[0] or bw > small.shape[1]:
                continue
            matrix[:, 2] += [(bw - tw) / 2, (bh - th) / 2]
            mask = cv2.warpAffine(np.ones_like(t, dtype=np.float32), matrix, (bw, bh))
            mask = (mask >= 0.999).astype(np.float32)
            sample = cv2.warpAffine(t, matrix, (bw, bh)).astype(np.float32)
            count = mask.sum()
            if count < 8:
                continue
            kernel = (sample - (sample * mask).sum() / count) * mask
            energy = (kernel * kernel).sum()
            if energy < count:
                continue
            # Ignore the padded triangles. A variance floor also eliminates
            # spurious peaks on flat board where normalized scores are undefined.
            total = cv2.matchTemplate(small, mask, cv2.TM_CCORR)
            var = cv2.matchTemplate(squared, mask, cv2.TM_CCORR) - total * total / count
            corr = cv2.matchTemplate(small, kernel, cv2.TM_CCORR)
            res = np.where(var >= count, corr / np.sqrt(np.maximum(var, 1) * energy), 0)
        else:
            bh, bw = t.shape
            if bh > small.shape[0] or bw > small.shape[1] or t.std() < 1:
                continue
            res = cv2.matchTemplate(small, t.astype(np.float32), cv2.TM_CCOEFF_NORMED)
        k = max(3, (min(th, tw) // 2) | 1)
        peaks = (res >= min_score) & (res >= cv2.dilate(res, np.ones((k, k), np.uint8)))
        ys, xs = np.nonzero(peaks)
        if len(xs):
            fw, fh = template.shape if quarter % 2 else template.shape[::-1]
            for y, x in zip(ys, xs):
                cx, cy = rx + (x + bw / 2) / scale, ry + (y + bh / 2) / scale
                found.append((float(res[y, x]), (float(cx), float(cy)),
                              (int(fw), int(fh)), float(tilt)))
    kept = []
    parts = []
    for score, center, size, tilt in sorted(found, reverse=True):
        box = (center, size, tilt)
        if any(overlap_fraction(box, prev) > 0.2 for prev in kept):
            continue
        kept.append(box)
        cx, cy = center
        fw, fh = size
        parts.append(back({"box": [round(cx - fw / 2), round(cy - fh / 2), fw, fh],
                           "angle": tilt, "score": round(min(1.0, score), 3)}))
        if len(parts) >= max_found:
            break
    return parts


def turned_area(image, rect, angle):
    """(upright copy, back) of an area [x, y, w, h] turned by `angle` degrees
    about its centre. Parts and text are found in the copy, upright to the
    area; back(part) puts one into the picture -- the same size, turned with
    the area (part["angle"]), so a row of parts at an angle gets boxes that
    fit them instead of loose upright ones."""
    import math
    x, y, w, h = [float(v) for v in rect]
    w, h = max(1, int(round(w))), max(1, int(round(h)))
    a = math.radians(float(angle))
    ca, sa = math.cos(a), math.sin(a)
    cx, cy = x + w / 2.0, y + h / 2.0
    M = np.float32([[ca, -sa, cx - ca * w / 2.0 + sa * h / 2.0],
                    [sa, ca, cy - sa * w / 2.0 - ca * h / 2.0]])
    crop = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)
    signed = float(angle) % 360.0
    signed = signed - 360.0 if signed > 180.0 else signed

    def back(p):
        bx, by, bw, bh = p["box"]
        u, v = bx + bw / 2.0 - w / 2.0, by + bh / 2.0 - h / 2.0
        px, py = cx + ca * u - sa * v, cy + sa * u + ca * v
        q = dict(p)
        q["box"] = [int(round(px - bw / 2.0)), int(round(py - bh / 2.0)), int(bw), int(bh)]
        q["angle"] = round((signed + p.get("angle", 0.0) + 180) % 360 - 180, 2)
        return q
    return crop, back


def _place(x, y, w, h, mx, my, angle, image_size):
    """A check's region round a box, with margins: clipped to the picture
    when upright (a turned one keeps its shape -- clipping it upright would
    move its centre and so the turn)."""
    x0, y0, x1, y1 = x - mx, y - my, x + w + mx, y + h + my
    if image_size and not angle:
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(int(image_size[0]), x1), min(int(image_size[1]), y1)
    return [x0, y0, x1 - x0, y1 - y0]


def presence_tools(parts, names, existing_ids, pad=0.08, image_size=None, thresholds=None,
                   seated=False):
    """'Part present' check specs for the kept parts. names: type -> base
    name ('inductor'); ids are numbered per type and never collide with
    existing ones. The box gets a small margin of board round the part --
    what the check compares includes the part's outline -- and stays inside
    the image when image_size (w, h) is given. thresholds: type -> the
    accept threshold for that kind of part (default 0.65). Each check
    carries its group -- the base name -- so a kind of part can be adjusted
    together later."""
    thresholds = thresholds or {}
    used = set(existing_ids)
    out = []
    count = {}
    for p in parts:
        base = (names.get(p["type"]) or "part_%s" % type_name(p["type"]).lower())
        base = "".join(c if c.isalnum() or c in "-_" else "_" for c in base.strip()) or "part"
        n = count.get(base, 0)
        while True:
            n += 1
            tid = "%s_%02d" % (base, n)
            if tid not in used:
                break
        count[base] = n
        used.add(tid)
        x, y, w, h = p["box"]
        mx, my = int(round(w * pad)) + 2, int(round(h * pad)) + 2
        ang = float(p.get("angle", 0.0) or 0.0)
        params = {"roi": _place(x, y, w, h, mx, my, ang, image_size),
                  "min_score": round(float(thresholds.get(p["type"], 0.65)), 3),
                  "search_pad": int(min(60, max(8, 0.15 * max(w, h)))),
                  "group": base}
        if ang:
            params["angle"] = ang
        if seated:
            params["check_seated"] = True
        out.append({"id": tid, "type": "presence", "params": params})
    return out


# ---------------------------------------------------------------- text
def _clip(image, box):
    H, W = image.shape[:2]
    x, y, w, h = [int(round(v)) for v in box]
    x0, y0 = max(0, x), max(0, y)
    return x0, y0, max(0, min(W, x + w) - x0), max(0, min(H, y + h) - y0)


def find_text(image, rect=None, progress=None):
    """Every line of text inside rect (None = whole image), read by the
    application's own text reader (on the graphics card when there is one).
    Same shape as find_parts: {"parts": [{"box", "text", "score", "type": 0}],
    "types", "ms", "device"}; boxes in image coordinates."""
    from vision_station.tools import ocr_engine
    t0 = time.perf_counter()
    rx, ry, rw, rh = _clip(image, rect or [0, 0, image.shape[1], image.shape[0]])
    crop = image[ry:ry + rh, rx:rx + rw]
    if crop.size == 0:
        return {"parts": [], "types": 0, "ms": 0.0, "device": ""}
    if progress:
        progress(0, 1)
    lines = ocr_engine.read(crop) or []
    parts = []
    for ln in lines:
        text = str(ln.get("text") or "").strip()
        if not text:
            continue
        x, y, w, h = [int(v) for v in ln["box"]]
        parts.append({"box": [x + rx, y + ry, w, h], "text": text,
                      "score": round(float(ln.get("confidence") or 0.0), 3), "type": 0})
    parts.sort(key=lambda p: (p["box"][1] // max(8, p["box"][3]), p["box"][0]))
    if progress:
        progress(1, 1)
    return {"parts": parts, "types": 1 if parts else 0,
            "ms": (time.perf_counter() - t0) * 1000.0,
            "device": ocr_engine.status().get("device") or ""}


def read_box(image, box, margin=0.15, angle=0.0):
    """The text inside one box (with a little margin), as (text, confidence):
    for a text box the user has just moved, resized or turned (read upright
    to the box)."""
    from vision_station.tools import ocr_engine
    x, y, w, h = box
    m = int(round(max(w, h) * margin)) + 2
    if angle:
        crop, _back = turned_area(image, [x - m, y - m, w + 2 * m, h + 2 * m], angle)
    else:
        cx, cy, cw, ch = _clip(image, [x - m, y - m, w + 2 * m, h + 2 * m])
        crop = image[cy:cy + ch, cx:cx + cw]
    if crop.size == 0:
        return "", 0.0
    lines = [ln for ln in (ocr_engine.read(crop) or []) if str(ln.get("text") or "").strip()]
    if not lines:
        return "", 0.0
    lines.sort(key=lambda ln: (ln["box"][1], ln["box"][0]))
    text = " ".join(str(ln["text"]).strip() for ln in lines)
    conf = min(float(ln.get("confidence") or 0.0) for ln in lines)
    return text, round(conf, 3)


def text_tools(items, kind, existing_ids, image_size=None, base="text", min_confidence=None):
    """Text checks for the kept text boxes. kind "ocv": Verify text, which
    expects exactly the text shown (as corrected by the user); "ocr": Read
    text, which reads it. items: [{"box", "text", "name"?}]. The region gets
    a margin of background round the text -- a reader needs it."""
    from vision_station.core.schema import defaults
    kind = "ocv" if kind == "ocv" else "ocr"
    used = set(existing_ids)
    count = {}
    out = []
    for it in items:
        name = (it.get("name") or base).strip()
        name = "".join(c if c.isalnum() or c in "-_" else "_" for c in name) or base
        n = count.get(name, 0)
        while True:
            n += 1
            tid = "%s_%02d" % (name, n)
            if tid not in used:
                break
        count[name] = n
        used.add(tid)
        x, y, w, h = it["box"]
        # A thin margin: enough background for the reader, not the edges of
        # whatever the text is printed on -- a wider one took in an
        # inductor's body and "R15" was read as "IR15".
        mx, my = int(round(0.15 * h)) + 2, int(round(0.22 * h)) + 2
        ang = float(it.get("angle", 0.0) or 0.0)
        params = dict(defaults(kind))
        params["roi"] = _place(x, y, w, h, mx, my, ang, image_size)
        params["angle"] = ang
        params["group"] = name
        if min_confidence is not None:
            params["min_confidence"] = round(float(min_confidence), 3)
        if kind == "ocv":
            params["expect_text"] = str(it.get("text") or "")
        elif it.get("text"):
            # A Read text check made from a line it read on a good part
            # expects that line: on its own it passes whatever can be read,
            # and a marker scribble read as "D" or a wrong "R16" read as
            # "R1" passed. Cleared in the panel, it reads anything.
            params["expect_contains"] = str(it["text"])
        out.append({"id": tid, "type": kind, "params": params})
    return out


# ---------------------------------------------------------------- one select: parts, text, damage
TEXT_MIN_SIDE = 20        # px: a part smaller than this carries no readable marking
TEXT_RESCUE_SIDE = 30     # px: from this size, faint print is tried again


def read_part_text(image, parts, progress=None, cancelled=None, threads=8):
    """The markings on each part, read from the part's own crop (upright to
    it, a quarter of its size round it) -- [{"box", "text", "score",
    "angle"}] in picture coordinates. Read over the whole area instead, the
    reader saw a 20 MP board's small print at 1:1 and lost it: an inductor
    row's sideways "R15" read 2 of 8 in 26 s; part by part, 8 of 8 in 6 s."""
    from concurrent.futures import ThreadPoolExecutor
    from vision_station.tools import ocr_engine
    todo = [p for p in parts if min(p["box"][2], p["box"][3]) >= TEXT_MIN_SIDE]
    done = [0]

    def one(p):
        if cancelled and cancelled():
            return []
        x, y, w, h = p["box"]
        m = int(0.25 * max(w, h)) + 4
        crop, back = turned_area(image, [x - m, y - m, w + 2 * m, h + 2 * m],
                                 p.get("angle", 0.0))
        out = []
        for ln in ocr_engine.read(crop, rescue=min(w, h) >= TEXT_RESCUE_SIDE) or []:
            text = str(ln.get("text") or "").strip()
            bx, by, bw, bh = ln["box"]
            cx, cy = bx + bw / 2.0, by + bh / 2.0
            # on the part, not the board round it
            if not text or not (m / 2.0 <= cx <= crop.shape[1] - m / 2.0 and
                                m / 2.0 <= cy <= crop.shape[0] - m / 2.0):
                continue
            out.append(back({"box": [int(v) for v in ln["box"]], "text": text,
                             "score": round(float(ln.get("confidence") or 0.0), 3),
                             "type": 0}))
        done[0] += 1
        if progress:
            progress(done[0], len(todo))
        return out
    with ThreadPoolExecutor(max(1, threads)) as ex:
        return [ln for got in ex.map(one, todo) for ln in got]


def attach_text(parts, lines):
    """Each text line goes to the smallest part whose box holds its centre:
    part["text_lines"] = [line, ...] (markings printed on the part). Lines
    on bare board (silkscreen) are left out -- they are not a part's."""
    for p in parts:
        p["text_lines"] = []
    for ln in lines:
        x, y, w, h = ln["box"]
        c = (x + w / 2.0, y + h / 2.0)
        best = None
        for p in parts:
            poly = cv2.boxPoints(rotated_box(p)).astype(np.float32)
            if cv2.pointPolygonTest(poly, c, False) >= 0:
                if best is None or p["box"][2] * p["box"][3] < best["box"][2] * best["box"][3]:
                    best = p
        if best is not None:
            best["text_lines"].append(ln)
    return parts


def damage_tools(parts, names, existing_ids, image_size=None):
    """'Dents and scratches' checks over each kept part's body, compared with
    the reference part where it is found (search_pad): a cracked, chipped or
    burnt part fails; a part a few pixels off does not. Small marks are
    ignored in proportion to the part, so a changed date code on a chip is
    not a defect."""
    used = set(existing_ids)
    out, count = [], {}
    for p in parts:
        base = (names.get(p["type"]) or "part_%s" % type_name(p["type"]).lower())
        base = "".join(c if c.isalnum() or c in "-_" else "_" for c in base.strip()) or "part"
        base += "_damage"
        n = count.get(base, 0)
        while True:
            n += 1
            tid = "%s_%02d" % (base, n)
            if tid not in used:
                break
        count[base] = n
        used.add(tid)
        x, y, w, h = p["box"]
        ang = float(p.get("angle", 0.0) or 0.0)
        if ang:                                    # the check's box is upright
            pts = cv2.boxPoints(rotated_box(p))
            (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
            x, y, w, h = int(x0), int(y0), int(round(x1 - x0)), int(round(y1 - y0))
        roi = _place(x, y, w, h, 0, 0, 0.0, image_size)
        params = {"roi": roi, "threshold": 30,
                  "min_area": int(max(25, 0.015 * w * h)),
                  "search_pad": int(min(60, max(8, 0.15 * max(w, h)))),
                  "group": base}
        out.append({"id": tid, "type": "defect_diff", "params": params})
    return out


def part_text_items(parts, names, min_confidence=0.5):
    """Verify-text items for the markings read on kept parts: one per line,
    named after the part kind (inductor_text_01...)."""
    items = []
    for p in parts:
        base = (names.get(p["type"]) or "part_%s" % type_name(p["type"]).lower())
        for ln in p.get("text_lines") or []:
            t = str(ln.get("text") or "").strip()
            if len(t) < 2 or float(ln.get("score", 0)) < min_confidence:
                continue
            items.append({"box": ln["box"], "text": t, "angle": ln.get("angle", 0.0),
                          "name": base + "_text"})
    return items


def passing_on(image, tools):
    """The checks that pass on the good picture. A text check made from a
    line read in the whole area was read again in its own small box, and on
    a line board 19 of 24 then read something else ("B7" as "HH") or nothing:
    silkscreen under a big part, doubtful reads. A check that fails the good
    part only stops the line, so it is not added."""
    from vision_station.core.engine import Context
    from vision_station.tools.base import make_tool
    # and on the good picture nudged 2 px each way: a board never lies
    # exactly where it was taught, and tiny print that reads only in place
    # failed 3 of 5 such checks at a 3 px shift
    h, w = image.shape[:2]
    views = [image] + [cv2.warpAffine(image, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h),
                                      borderMode=cv2.BORDER_REPLICATE)
                       for dx, dy in ((2, 2), (-2, -2), (2, -2), (-2, 2))]
    out = []
    for t in tools:
        try:
            tool = make_tool(dict(t))
            ok = all(tool.run(v, Context(reference=image)).status == "pass" for v in views)
        except Exception:
            ok = False
        if ok:
            out.append(t)
    return out


def inspect_tools(parts, names, existing_ids, image_size=None, thresholds=None, seated=True,
                  text_confidence=0.5, image=None):
    """All checks for kept parts in one step: Part present (+ sits right),
    Dents and scratches, and Verify text for the markings read on them --
    with image (the good picture), only text checks that read their text
    back on it."""
    new = presence_tools(parts, names, existing_ids, image_size=image_size,
                         thresholds=thresholds, seated=seated)
    ids = list(existing_ids) + [t["id"] for t in new]
    dmg = damage_tools(parts, names, ids, image_size=image_size)
    ids += [t["id"] for t in dmg]
    txt = text_tools(part_text_items(parts, names, text_confidence), "ocv", ids,
                     image_size=image_size, min_confidence=text_confidence)
    if image is not None:
        txt = passing_on(image, txt)
    return new + dmg + txt
