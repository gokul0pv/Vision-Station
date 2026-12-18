"""Pixel to millimetre (12-17).

The scale of a job is millimetres per pixel at the plane of the part. It is
set once from something of known length lying where the part lies: a line
is drawn across it, its two ends snap to the edges with sub-pixel accuracy,
and the known length divided by that span is the scale. Every length check
of the job then reads in millimetres.

The scale belongs to the picture size it was set on. A camera set to another
resolution (binning, a smaller area) sees the same millimetres in fewer
pixels, and the scale follows by itself: mm/px x (set width / frame width).

Exactness: the edges are found on the profile across a band of pixels
either side of the line (averaged, so noise cancels) and placed with a
parabola fit on the gradient peak -- about 1/10 pixel on a clean edge.
On a 5472 px camera seeing 100 mm, 1 px is 0.018 mm and the repeatability
about 0.002 mm. A lens that bends lines needs Lens calibration first:
the scale is only one number for the whole picture.
"""
import math

import cv2
import numpy as np

from vision_station.tools.measure import _profile, end_edges

BAND = 12               # pixels either side of the line averaged into the profile


def window_for(length_px):
    """How far from each drawn end an edge is looked for."""
    return int(max(8, min(80, round(0.12 * float(length_px)))))


def strip(img, p0, p1, band=BAND, margin=0):
    """The picture along the line p0 -> p1, straightened: columns run along
    the line (column `margin` is p0), rows across it."""
    (x0, y0), (x1, y1) = p0, p1
    L = math.hypot(x1 - x0, y1 - y0)
    if L < 1e-6:
        return None, (1.0, 0.0)
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    nx, ny = -uy, ux
    w, h = int(round(L + 2 * margin)) + 1, 2 * int(band) + 1
    # destination (u, v) -> source (x, y)
    M = np.float32([[ux, nx, x0 - margin * ux - band * nx],
                    [uy, ny, y0 - margin * uy - band * ny]])
    patch = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_REPLICATE)
    return patch, (ux, uy)


def measure_line(img, p0, p1, snap=True, polarity="any", min_contrast=4.0, band=BAND):
    """The length of a drawn line in pixels. With snap, each end moves to
    the strongest edge near it; without, or when no edge is near an end,
    the line as drawn. Returns dict(px, a, b, snapped, drawn_px)."""
    p0 = (float(p0[0]), float(p0[1]))
    p1 = (float(p1[0]), float(p1[1]))
    drawn = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    out = {"px": drawn, "a": p0, "b": p1, "snapped": False, "drawn_px": drawn}
    if not snap or img is None or drawn < 4:
        return out
    win = window_for(drawn)
    patch, (ux, uy) = strip(img, p0, p1, band, margin=win)
    if patch is None:
        return out
    cand = _profile(patch, "x", polarity)
    edges = end_edges(cand, 2 * win, min_contrast)
    if len(edges) != 2:
        return out
    ea, eb = edges[0][0] - win, edges[1][0] - win      # along the line, from p0
    a = (p0[0] + ea * ux, p0[1] + ea * uy)
    b = (p0[0] + eb * ux, p0[1] + eb * uy)
    out.update(px=abs(eb - ea), a=a, b=b, snapped=True)
    return out


def check_region(p0, p1, band=BAND):
    """A length check's region along a drawn line: a turned box from just
    outside one end to just outside the other (params for measure_length,
    pick "ends")."""
    (x0, y0), (x1, y1) = p0, p1
    L = math.hypot(x1 - x0, y1 - y0)
    win = window_for(L)
    w, h = L + 2 * win, 2 * band + 1
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    ang = math.degrees(math.atan2(y1 - y0, x1 - x0))
    return {"roi": [int(round(cx - w / 2.0)), int(round(cy - h / 2.0)),
                    int(round(w)), int(h)],
            "angle": round(ang, 4), "shape": "rect", "axis": "x", "pick": "ends",
            "end_window": 2 * win}


def job_scale(spec):
    """(mm per px, picture width it was set on) of a job; (0, 0) unset."""
    try:
        mm = float((spec or {}).get("mm_per_px", 0.0) or 0.0)
    except (TypeError, ValueError):
        mm = 0.0
    size = ((spec or {}).get("scale") or {}).get("image_size") or [0, 0]
    return mm, int(size[0] or 0)


def for_frame(spec, cal, frame):
    """The mm per pixel for this frame: the job's scale (or the lens
    calibration's), following the frame's width when it differs from the
    width the scale was set on."""
    mm, width = job_scale(spec)
    if not mm and cal is not None:
        mm = float(cal.get("mm_per_px", 0.0) or 0.0)
        width = int((cal.get("image_size") or [0, 0])[0] or 0)
    if mm and width and frame is not None and frame.shape[1] != width:
        mm *= width / float(frame.shape[1])
    return mm


def describe(mm_per_px):
    if not mm_per_px:
        return "Not set - lengths are in pixels"
    return "1 px = %.6f mm   (%.3f px per mm)" % (mm_per_px, 1.0 / mm_per_px)
