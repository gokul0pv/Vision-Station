"""Pictures for the Qt Quick Inspect view: image://station/<pid>/<n>/<kind>.

    <pid>/<n>/stage      the side's last picture (its teach picture before one)
    <pid>/<n>/reference  the side's teach picture (the outline to place it by)
    <pid>/<n>/crop/<i>   the i-th failed check's region, from FailuresModel

<n> is the side's result number: a new result is a new URL, so QML loads
it again. Pictures are made at device pixels: the requested size (points)
times `dpr`, the window's display scaling.

Qt asks on the window's thread. The 20 MP reduction itself runs on the
preview threads (ui/previews.py); until it lands a coarse sample of the
pixels (about 1 ms) is handed back at the right size, and when the sharp
picture is ready the side's number goes up so QML asks again and gets it.
Qt's own loader threads are not used: Python code running there while the
window thread built the view deadlocked on Python's lock (the view hung in
setSource with a rejected board's crops to load).
"""
from urllib.parse import unquote

import cv2
from PySide6.QtCore import QSize
from PySide6.QtGui import QImage
from PySide6.QtQuick import QQuickImageProvider

from vision_station.ui import previews


def coarse(img, tw, th):
    """img at tw x th from a sparse sample of its pixels: about 1 ms for 20 MP."""
    h, w = img.shape[:2]
    k = max(1, int(min(w / float(tw), h / float(th))))
    small = img[::k, ::k]
    if (small.shape[1], small.shape[0]) != (tw, th):
        small = cv2.resize(small, (tw, th), interpolation=cv2.INTER_LINEAR)
    return small


class StationImages(QQuickImageProvider):
    def __init__(self, qb, model):
        super().__init__(QQuickImageProvider.Image)
        self.qb = qb
        self.model = model
        self.dpr = 1.0
        self._pending = {}                       # preview key -> pid
        self._pc = previews.cache()
        self._pc.ready.connect(self._landed)

    def _landed(self, key, _image):
        pid = self._pending.pop(key, None)
        if pid is not None and hasattr(self.model, "bump"):
            self.model.bump(pid)                 # a new URL: QML asks again, gets it sharp

    def _frame(self, pid, kind):
        st = self.qb.station
        if kind != "reference":
            cycle = self.qb.cycle or self.qb.last_cycle
            res = (cycle.results if cycle is not None else st.last).get(pid) or {}
            img = res.get("input_image")
            if img is not None:
                return img
        p = st.projects.get(pid)
        return getattr(p, "reference", None) if p is not None else None

    def _make(self, pid, kind, extra, rw, rh, dpr):
        box_w, box_h = int(round(rw * dpr)), int(round(rh * dpr))
        if kind == "crop":
            rows = self.model.failures.rows()
            i = int(extra) if extra.isdigit() else -1
            if not (0 <= i < len(rows)):
                return QImage()
            row = rows[i]
            img = self._frame(row["pid"], "stage")
            r = row["box"]
            if img is None or r.isEmpty():
                return QImage()
            box = (r.x(), r.y(), r.width(), r.height())
            key = "inspect/%s/crop/%d" % (row["pid"], id(img))
            got = self._pc.crop(key, img, box, QSize(rw, rh), 0.35, dpr)
            if got is not None:
                return got
            self._pending[key] = row["pid"]
            x, y, w, h = box
            m = 0.35 * max(w, h)
            H, W = img.shape[:2]
            part = img[int(max(0, y - m)):int(min(H, y + h + m)),
                       int(max(0, x - m)):int(min(W, x + w + m))]
            if part.size == 0:
                return QImage()
            tw, th = previews.fit_size(part.shape[1], part.shape[0], box_w, box_h)
            return previews.to_qimage(coarse(part, tw, th))
        img = self._frame(pid, kind)
        if img is None:
            return QImage()
        key = "inspect/%s/%s/%d" % (pid, kind, id(img))
        got = self._pc.request(key, img, QSize(rw, rh), dpr)
        if got is not None:
            return got
        self._pending[key] = pid
        tw, th = previews.fit_size(img.shape[1], img.shape[0], box_w, box_h)
        return previews.to_qimage(coarse(img, tw, th))

    def requestImage(self, ident, size, requested):
        parts = ident.split("/")
        if len(parts) < 3:
            return QImage()
        pid, kind = unquote(parts[0]), parts[2]
        extra = parts[3] if len(parts) > 3 else ""
        dpr = float(self.dpr or 1.0)
        rw = requested.width() if requested.width() > 0 else 1600
        rh = requested.height() if requested.height() > 0 else 1200
        try:
            hit = self._make(pid, kind, extra, rw, rh, dpr)
        except Exception as e:                   # a picture must never stop the view
            print("[inspect] picture %s: %s" % (ident, e))
            hit = QImage()
        if not hit.isNull():
            hit.setDevicePixelRatio(dpr)
        if size is not None and not hit.isNull():
            size.setWidth(hit.width())
            size.setHeight(hit.height())
        return hit
