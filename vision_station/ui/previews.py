"""Pictures reduced for the screen off the window's thread.

A 20-megapixel camera frame reduced with area averaging takes 25-40 ms. Done
on the window's thread for every result, every saved picture opened and
every resize, it was most of what made the station feel heavy. Here it is
done on a small pool of threads (OpenCV releases Python's lock while it
works), kept in a small cache, and handed back to the window as a QImage
through `ready` -- the window only ever wraps a finished picture.

    cache().request(key, frame, QSize(w, h), dpr)   -> QImage now, or None
    cache().ready.connect(lambda key, image: ...)    # when it is ready

The picture fits inside size x dpr device pixels, keeps its aspect ratio
and is never enlarged; its devicePixelRatio is dpr, so a 400 x 200 request
at 200 % is an 800 x 400 picture drawn in 400 x 200 points.
"""
import collections
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PySide6.QtCore import QObject, QSize, Qt, Signal, Slot
from PySide6.QtGui import QImage

CACHE_SIZE = 64


def to_qimage(img):
    """A QImage owning its pixels, from a grey, BGR or BGRA array."""
    if img is None:
        return QImage()
    img = np.ascontiguousarray(img)
    h, w = img.shape[:2]
    if img.ndim == 2:
        if img.dtype != np.uint8:
            img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        return QImage(img.data, w, h, img.strides[0], QImage.Format_Grayscale8).copy()
    if img.shape[2] == 4:
        rgba = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
        return QImage(rgba.data, w, h, rgba.strides[0], QImage.Format_RGBA8888).copy()
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888).copy()


def fit_size(w, h, box_w, box_h):
    """(width, height) of a w x h picture fitted inside box_w x box_h,
    never enlarged."""
    s = min(box_w / float(w), box_h / float(h), 1.0)
    return max(1, int(round(w * s))), max(1, int(round(h * s)))


def reduce(img, tw, th):
    if (img.shape[1], img.shape[0]) == (tw, th):
        return img
    return cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)


class PreviewCache(QObject):
    ready = Signal(str, QImage)
    decoded = Signal(str, object)                # key, ndarray (or None)
    _done = Signal(object, str, QImage)          # cache key, request key, picture

    def __init__(self, workers=None):
        super().__init__()
        n = workers or max(1, (os.cpu_count() or 4) // 4)
        self._pool = ThreadPoolExecutor(max_workers=n, thread_name_prefix="preview")
        self._lock = threading.Lock()
        self._cache = collections.OrderedDict()   # (key, w, h, dpr) -> QImage
        self._busy = set()
        self._done.connect(self._landed, Qt.QueuedConnection)

    # ---- asking ---------------------------------------------------------
    def request(self, key, img, size, dpr=1.0):
        """The picture reduced to fit size (points) x dpr; None when it is
        being made -- `ready(key, image)` follows."""
        if img is None:
            return None
        h, w = img.shape[:2]
        tw, th = fit_size(w, h, size.width() * dpr, size.height() * dpr)
        return self._ask((key, tw, th, float(dpr)), key,
                         lambda: self._finish(reduce(img, tw, th), dpr))

    def request_file(self, key, path, size, dpr=1.0):
        """A picture file, read and reduced off the window thread."""
        ck = (key, size.width(), size.height(), float(dpr), "file")

        def work():
            from vision_station.core import imio
            img = imio.imread(path)
            if img is None:
                return QImage()
            h, w = img.shape[:2]
            tw, th = fit_size(w, h, size.width() * dpr, size.height() * dpr)
            return self._finish(reduce(img, tw, th), dpr)
        return self._ask(ck, key, work)

    def crop(self, key, img, box, size, pad=0.35, dpr=1.0):
        """box (x, y, w, h) in image pixels, with pad x its longer side
        round it, fitted inside size x dpr."""
        if img is None:
            return None
        x, y, bw, bh = [int(round(v)) for v in box]
        m = int(round(pad * max(bw, bh)))
        H, W = img.shape[:2]
        x0, y0 = max(0, x - m), max(0, y - m)
        x1, y1 = min(W, x + bw + m), min(H, y + bh + m)
        ck = (key, x0, y0, x1, y1, size.width(), size.height(), float(dpr), "crop")

        def work():
            part = img[y0:y1, x0:x1]
            if part.size == 0:
                return QImage()
            tw, th = fit_size(part.shape[1], part.shape[0], size.width() * dpr,
                              size.height() * dpr)
            if (tw, th) == (part.shape[1], part.shape[0]):
                # a small fault region is enlarged for the crop: it is read
                # by eye, so sharp edges matter more than smoothness
                s = min(size.width() * dpr / part.shape[1], size.height() * dpr / part.shape[0])
                tw, th = max(1, int(round(part.shape[1] * s))), max(1, int(round(part.shape[0] * s)))
                out = cv2.resize(part, (tw, th), interpolation=cv2.INTER_CUBIC)
            else:
                out = reduce(part, tw, th)
            return self._finish(out, dpr)
        return self._ask(ck, key, work)

    def decode(self, key, data, size=None):
        """Encoded picture bytes (a queue row's JPEG) decoded off the window
        thread and, given size (w, h), enlarged back to it by nearest pixel
        so full-frame coordinates fit; `decoded(key, array)` follows."""
        def run():
            img = None
            try:
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if img is not None and size and (img.shape[1], img.shape[0]) != tuple(size):
                    img = cv2.resize(img, tuple(size), interpolation=cv2.INTER_NEAREST)
            except Exception as e:
                print("[previews] %s: %s" % (key, e))
            try:
                self.decoded.emit(key, img)
            except RuntimeError:
                pass
        self._pool.submit(run)

    def forget(self, prefix):
        """Drop every cached picture whose key starts with prefix."""
        with self._lock:
            for ck in [k for k in self._cache if str(k[0]).startswith(prefix)]:
                del self._cache[ck]

    # ---- inside ---------------------------------------------------------
    @staticmethod
    def _finish(img, dpr):
        q = to_qimage(img)
        q.setDevicePixelRatio(dpr)
        return q

    def _ask(self, ck, key, work):
        with self._lock:
            hit = self._cache.get(ck)
            if hit is not None:
                self._cache.move_to_end(ck)
                return hit
            if ck in self._busy:
                return None
            self._busy.add(ck)

        def run():
            try:
                q = work()
            except Exception as e:                # a bad picture must not stop the pool
                print("[previews] %s: %s" % (key, e))
                q = QImage()
            try:
                self._done.emit(ck, key, q)
            except RuntimeError:
                pass                              # closed meanwhile
        self._pool.submit(run)
        return None

    @Slot(object, str, QImage)
    def _landed(self, ck, key, q):
        with self._lock:
            self._busy.discard(ck)
            if not q.isNull():
                self._cache[ck] = q
                self._cache.move_to_end(ck)
                while len(self._cache) > CACHE_SIZE:
                    self._cache.popitem(last=False)
        self.ready.emit(key, q)


_CACHE = None


def cache():
    """The one PreviewCache of this process (made on first use, on the
    window's thread)."""
    global _CACHE
    if _CACHE is None:
        _CACHE = PreviewCache()
    return _CACHE
