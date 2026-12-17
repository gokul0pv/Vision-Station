"""Clearer colour for a job's camera pictures.

Why the AI reference image looked dull: the camera is run in its raw Bayer
format (hardware/camera.py _use_lean_pixel_format -- the YUV format did not
fit the GigE link), and a Basler applies its colour matrix only in its
processed formats. The pylon converter only demosaics, so every picture came
out flat and grey-ish, and the AI's light choice, which keeps shiny metal
from burning out, left the brightest board areas well below white.

The fix is one fixed colour transform per job, measured once from the
picture the AI reference image chose: black and white points from that
picture (where it has headroom -- shiny metal at white leaves none) and a
colour lift the AI reads the board best at (choose). It is kept in the
job's image source ("colour") and applied to every camera picture of that
job, so the reference and every run are treated the same. It is never
measured again per picture: a stretch that changed with each board would
change what the checks compare. Jobs without "colour" are unchanged.

One cv2.transform pass: about 17 ms on a 20-megapixel picture.
"""
import cv2
import numpy as np

SATURATION = 1.35          # colour lift; 1.0 = none
LOW_PCT, HIGH_PCT = 0.3, 99.7
MAX_BLACK = 40             # never take more than this off the dark end
MIN_WHITE = 170            # nor stretch a white below this to 255 (noise)
# BT.601 luma weights, in OpenCV's B, G, R order
_LUMA = np.array([0.114, 0.587, 0.299], np.float32)


def measure(img, saturation=SATURATION):
    """The transform for this picture: {"black", "white", "saturation"}.
    None for a picture that is not colour."""
    if img is None or img.ndim != 3 or img.shape[2] != 3:
        return None
    small = cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA) \
        if max(img.shape[:2]) > 1600 else img
    # the black point from the darkest channel, the white point from the
    # brightest: neither end pushed past what any channel reaches
    lo = float(np.percentile(small.min(axis=2), LOW_PCT))
    hi = float(np.percentile(small.max(axis=2), HIGH_PCT))
    black = int(round(min(max(lo, 0.0), MAX_BLACK)))
    white = int(round(max(hi, MIN_WHITE, black + 64)))
    white = min(white, 255)
    return {"black": black, "white": white, "saturation": round(float(saturation), 3)}


def matrix(params):
    """The 3x4 matrix cv2.transform applies: levels, then saturation."""
    b = float(params.get("black", 0))
    w = float(params.get("white", 255))
    s = float(params.get("saturation", 1.0))
    k = 255.0 / max(w - b, 1.0)
    sat = (1.0 - s) * np.tile(_LUMA, (3, 1)) + s * np.eye(3, dtype=np.float32)
    m = np.zeros((3, 4), np.float32)
    m[:, :3] = sat * k
    # every row of `sat` sums to 1, so the black point moves every channel alike
    m[:, 3] = -b * k
    return m


def is_identity(params):
    return (not params or (int(params.get("black", 0)) == 0
                           and int(params.get("white", 255)) == 255
                           and abs(float(params.get("saturation", 1.0)) - 1.0) < 1e-3))


def apply(img, params):
    """The picture with the job's transform; as it is when there is none."""
    if img is None or is_identity(params) or img.ndim != 3 or img.shape[2] != 3:
        return img
    return cv2.transform(img, matrix(params))


OPTIONS = (1.0, 1.2, 1.35, 1.5)
# 12-17 live, a green PCB on the acA5472-5gc at light 37: the AI's
# reading of the board by colour lift -- raw 224 parts / text 222.7, x1.35
# 225 / 223.7, x1.5 227 / 198.4, x1.7 222 / 194.9; a contrast curve (S,
# gain 4) 197 / 150.7: it washed the chip markings out. So a colour lift
# only, judged by the AI, and no contrast curve.
WEIGHTS = {"text": 0.6, "parts": 0.4}
# Two live runs on the same board read x1.0 / x1.35 as 0.991 / 0.976 and the
# other way round: the AI's run-to-run noise is a few per cent. Within it the
# stronger colour is taken (as light_tuning takes the brighter level).
TOLERANCE = 0.03


def choose(img, judge, options=OPTIONS, stop=None):
    """The colour lift the AI reads the picture best at: each of `options`
    applied with the picture's levels and judged (judge(img) ->
    {"parts", "text"}, as light_tuning.ai_stats). Of those within
    TOLERANCE of the best, the strongest lift. (params, rows); params None when the
    picture is not colour, the default lift when the AI gave nothing."""
    base = measure(img)
    if base is None:
        return None, []
    rows = []
    for s in options:
        if stop is not None and stop():
            break
        p = dict(base, saturation=float(s))
        try:
            got = judge(apply(img, p)) or {}
        except Exception as e:
            got = {"error": str(e)}
        rows.append(dict(saturation=float(s), parts=got.get("parts"),
                         parts_found=got.get("parts_found"), text=got.get("text")))
    tops = {k: max([r[k] for r in rows if r.get(k) is not None] or [0.0]) for k in WEIGHTS}
    used = {k: w for k, w in WEIGHTS.items() if tops[k] > 0}
    if not used:
        return base, rows
    total = sum(used.values())
    for r in rows:
        r["score"] = sum(w * (r.get(k) or 0.0) / tops[k] for k, w in used.items()) / total
    best = max(r["score"] for r in rows)
    pick = max((r for r in rows if r["score"] >= best * (1.0 - TOLERANCE)),
               key=lambda r: r["saturation"])
    return dict(base, saturation=pick["saturation"]), rows


def clean(params):
    """Params as saved in a recipe, or None."""
    if not isinstance(params, dict):
        return None
    try:
        out = {"black": int(params.get("black", 0)), "white": int(params.get("white", 255)),
               "saturation": float(params.get("saturation", 1.0))}
    except (TypeError, ValueError):
        return None
    return None if is_identity(out) else out
