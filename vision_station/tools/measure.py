"""Measurement. A caliper projects the ROI along one axis, differentiates the
profile, and fits a parabola to the derivative peak — that parabola fit is what
gives you subpixel repeatability, typically 1/10 pixel on a clean edge. Without
it your measurement quantises to whole pixels and your Gage R&R will fail."""
import time
import cv2
import numpy as np
from .base import Tool, ToolResult, Graphic, register


def _subpixel_peak(prof, i):
    if i <= 0 or i >= len(prof) - 1:
        return float(i)
    a, b, c = float(prof[i - 1]), float(prof[i]), float(prof[i + 1])
    d = a - 2 * b + c
    return float(i) if abs(d) < 1e-9 else float(i) - 0.5 * (c - a) / d


def _profile(crop, axis, polarity):
    """The edge strength along the region: the picture averaged across it,
    then differentiated. Positive is an edge of the asked polarity."""
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    g = cv2.GaussianBlur(g, (3, 3), 0)
    prof = g.mean(axis=0 if axis == "x" else 1).astype(np.float32)
    d = np.gradient(prof)
    if polarity == "dark_to_light":
        return d
    if polarity == "light_to_dark":
        return -d
    return np.abs(d)


def _peaks(cand, min_contrast, lo=0, hi=None):
    hi = len(cand) - 1 if hi is None else min(int(hi), len(cand) - 1)
    return [i for i in range(max(1, int(lo)), hi)
            if cand[i] >= cand[i - 1] and cand[i] > cand[i + 1] and cand[i] >= min_contrast]


def _edges(crop, axis, polarity, n, min_contrast):
    cand = _profile(crop, axis, polarity)
    idx = _peaks(cand, min_contrast)
    idx.sort(key=lambda i: -cand[i])
    idx = sorted(idx[:n])
    return [(_subpixel_peak(cand, i), float(cand[i])) for i in idx]


def edge_near(cand, lo, hi, min_contrast):
    """The strongest edge between lo and hi (sub-pixel), or None."""
    idx = _peaks(cand, min_contrast, lo, hi)
    if not idx:
        return None
    i = max(idx, key=lambda k: cand[k])
    return (_subpixel_peak(cand, i), float(cand[i]))


def end_edges(cand, window, min_contrast):
    """12-17: one edge near each end of the region -- the strongest in the
    first and in the last `window` pixels. A line drawn across a part from
    just outside one side to just outside the other measures that part,
    whatever edges (print, pads) lie in between."""
    n = len(cand)
    w = max(3, min(int(window), n // 2))
    a = edge_near(cand, 0, w, min_contrast)
    b = edge_near(cand, n - w, n, min_contrast)
    return [e for e in (a, b) if e is not None]


@register("measure_length")
class MeasureLength(Tool):
    """Distance between the first and last edge across the ROI.
    axis: x (horizontal measurement) or y (vertical).
    pick: "strongest" -- the strongest edges in the region; "ends" -- the
    strongest edge near each end (end_window px), as drawn with Measure.
    The length is taken between the two edge points in the picture itself,
    so a turned region (or a fixture) measures exactly, not the deskewed
    patch. A nominal of 0 is not set: the length is reported, not judged."""

    def _at(self, u, v, ox, oy):
        if self._crop_M is not None:
            q = cv2.perspectiveTransform(np.float32([[[u, v]]]), self._crop_M)[0, 0]
            return float(q[0]), float(q[1])
        return ox + u, oy + v

    def run(self, image, ctx):
        t0 = time.perf_counter()
        crop, (ox, oy) = self.crop(image, ctx)
        axis = self.p.get("axis", "x")
        if self.p.get("pick") == "ends":
            edges = end_edges(_profile(crop, axis, self.p.get("polarity", "any")),
                              int(self.p.get("end_window", 20)),
                              float(self.p.get("min_contrast", 2.0)))
        else:
            edges = _edges(crop, axis, self.p.get("polarity", "any"),
                           int(self.p.get("max_edges", 2)),
                           float(self.p.get("min_contrast", 2.0)))
        if getattr(ctx, "want_records", False):
            # drawn from the edges the tool itself found -- a second search
            # with its own settings could disagree with the measurement
            from .plots import profile_plot
            gg = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
            prof = cv2.GaussianBlur(gg, (3, 3), 0).mean(axis=0 if axis == "x" else 1)
            self.record(ctx, "LastRun.Projection", profile_plot(
                prof, np.gradient(prof.astype(np.float32)),
                [(p, "pass", "") for p, _c in edges],
                [(edges[0][0], edges[-1][0], "pass")] if len(edges) >= 2 else [],
                title="%s - %d edges along %s" % (self.id, len(edges), axis)))
        if len(edges) < 2:
            return ToolResult(self.id, self.type_name, "fail", 0.0,
                              {"edges_found": len(edges)},
                              self.roi_graphic(ctx, "fail"),
                              "fewer than two edges found — check contrast or polarity",
                              (time.perf_counter() - t0) * 1000)

        p0, p1 = edges[0][0], edges[-1][0]
        ch, cw = crop.shape[:2]
        if axis == "x":
            a, b = self._at(p0, (ch - 1) / 2.0, ox, oy), self._at(p1, (ch - 1) / 2.0, ox, oy)
        else:
            a, b = self._at((cw - 1) / 2.0, p0, ox, oy), self._at((cw - 1) / 2.0, p1, ox, oy)
        px = float(np.hypot(b[0] - a[0], b[1] - a[1]))
        mm_px = float(self.p.get("mm_per_px", 0) or 0) or float(ctx.mm_per_px or 0)
        mm = px * mm_px if mm_px else None

        nom, tol = self.p.get("nominal_mm"), self.p.get("tolerance_mm")
        if nom is not None and float(nom) <= 0:
            nom = None                         # not set: measured, not judged
        ok, why = True, ""
        if nom is not None and mm is not None:
            t = float(tol if tol is not None else 0.05)
            ok = abs(mm - float(nom)) <= t
            why = "" if ok else f"{mm:.4f} mm outside {nom} ±{t}"

        r = self.mapped_roi(ctx)
        g = self.roi_graphic(ctx, "pass" if ok else "fail")
        if axis == "x":
            g += [Graphic("line", [(ox + p0, oy), (ox + p0, oy + r[3])], "pass", ""),
                  Graphic("line", [(ox + p1, oy), (ox + p1, oy + r[3])], "pass", ""),
                  Graphic("text", [(ox + (p0 + p1) / 2, oy - 6)], "pass" if ok else "fail",
                          f"{mm:.4f} mm" if mm else f"{px:.2f} px")]
        else:
            g += [Graphic("line", [(ox, oy + p0), (ox + r[2], oy + p0)], "pass", ""),
                  Graphic("line", [(ox, oy + p1), (ox + r[2], oy + p1)], "pass", ""),
                  Graphic("text", [(ox + r[2] / 2, oy + (p0 + p1) / 2)], "pass" if ok else "fail",
                          f"{mm:.4f} mm" if mm else f"{px:.2f} px")]

        vals = {"length_px": round(px, 3), "edges_found": len(edges),
                "edge_a": [round(a[0], 3), round(a[1], 3)],
                "edge_b": [round(b[0], 3), round(b[1], 3)]}
        if mm is not None:
            vals.update(length_mm=round(mm, 4), nominal_mm=nom, tolerance_mm=tol,
                        deviation_mm=round(mm - float(nom), 4) if nom is not None else None)
        return ToolResult(self.id, self.type_name, "pass" if ok else "fail", 1.0 if ok else 0.0,
                          vals, g, why, (time.perf_counter() - t0) * 1000)


@register("calibrate_scale")
class CalibrateScale(Tool):
    """Set mm-per-pixel for the whole job from one known feature. Put this early
    in the tool order and every downstream measurement inherits real units."""

    def run(self, image, ctx):
        t0 = time.perf_counter()
        known = float(self.p.get("known_mm", 0))
        crop, _ = self.crop(image, ctx)
        edges = _edges(crop, self.p.get("axis", "x"), self.p.get("polarity", "any"), 2,
                       float(self.p.get("min_contrast", 2.0)))
        if len(edges) < 2 or known <= 0:
            return ToolResult(self.id, self.type_name, "error",
                              message="need two edges and a positive known_mm")
        px = abs(edges[-1][0] - edges[0][0])
        ctx.mm_per_px = known / px
        return ToolResult(self.id, self.type_name, "pass", 1.0,
                          {"mm_per_px": round(ctx.mm_per_px, 6), "span_px": round(px, 3)},
                          self.roi_graphic(ctx), "", (time.perf_counter() - t0) * 1000)
