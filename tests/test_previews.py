"""Pictures are reduced for the screen off the window's thread
(vision_station/ui/previews.py): a 20-megapixel frame reduced on the window
thread cost 25-40 ms each time it was shown, and the station shows several
per board."""
import os
import sys
import threading
import time

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QSize                            # noqa: E402
from PySide6.QtWidgets import QApplication                  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _wait(qapp, got, timeout=5.0):
    t0 = time.perf_counter()
    while not got and time.perf_counter() - t0 < timeout:
        qapp.processEvents()
        time.sleep(0.005)
    return got


def _big(shape=(3648, 5472, 3)):
    rng = np.random.default_rng(1)
    return rng.integers(0, 255, size=shape, dtype=np.uint8)


def test_a_20mp_picture_is_scaled_off_the_window_thread(qapp, monkeypatch):
    from vision_station.ui import previews
    import cv2
    real = cv2.resize
    where = []

    def spy(*a, **k):
        where.append(threading.current_thread() is threading.main_thread())
        return real(*a, **k)
    monkeypatch.setattr(previews.cv2, "resize", spy)
    c = previews.PreviewCache()
    got = []
    c.ready.connect(lambda key, img: got.append((key, img)))
    img = _big()
    t0 = time.perf_counter()
    first = c.request("a", img, QSize(800, 533), 1.0)
    assert first is None
    assert (time.perf_counter() - t0) * 1000 < 5.0
    assert _wait(qapp, got)
    key, q = got[0]
    assert key == "a" and abs(q.width() - 800) <= 1 and abs(q.height() - 533) <= 1
    assert where and not any(where), "reduced on the window's thread"


def test_the_second_request_is_served_from_cache(qapp):
    from vision_station.ui import previews
    c = previews.PreviewCache()
    got = []
    c.ready.connect(lambda key, img: got.append(img))
    img = _big((1200, 1600, 3))
    assert c.request("b", img, QSize(400, 300), 1.0) is None
    assert _wait(qapp, got)
    again = c.request("b", img, QSize(400, 300), 1.0)
    assert again is not None and (again.width(), again.height()) == (400, 300)


def test_grey_and_odd_width_pictures(qapp):
    from vision_station.ui import previews
    c = previews.PreviewCache()
    got = []
    c.ready.connect(lambda key, img: got.append(img))
    img = _big((3647, 5471))
    c.request("g", img, QSize(800, 800), 1.0)
    assert _wait(qapp, got)
    q = got[0]
    assert abs(q.width() / q.height() - 5471 / 3647) < 0.01
    assert q.width() <= 800 and q.height() <= 800


def test_device_pixel_ratio_doubles_the_pixels(qapp):
    from vision_station.ui import previews
    c = previews.PreviewCache()
    got = []
    c.ready.connect(lambda key, img: got.append(img))
    c.request("d", _big((1000, 2000, 3)), QSize(400, 200), 2.0)
    assert _wait(qapp, got)
    assert (got[0].width(), got[0].height()) == (800, 400)
    assert got[0].devicePixelRatio() == 2.0


def test_forget_drops_cached_pictures(qapp):
    from vision_station.ui import previews
    c = previews.PreviewCache()
    got = []
    c.ready.connect(lambda key, img: got.append(img))
    img = _big((600, 800, 3))
    c.request("job1/x", img, QSize(200, 150), 1.0)
    assert _wait(qapp, got)
    c.forget("job1/")
    assert c.request("job1/x", img, QSize(200, 150), 1.0) is None


def test_a_canvas_shows_a_20mp_frame_without_reducing_it_on_the_window_thread(qapp, monkeypatch):
    from vision_station.ui import canvas, previews
    import cv2
    real = cv2.resize
    on_main = []

    def spy(*a, **k):
        if threading.current_thread() is threading.main_thread():
            on_main.append(a[0].shape)
        return real(*a, **k)
    monkeypatch.setattr(canvas.cv2, "resize", spy)
    monkeypatch.setattr(previews.cv2, "resize", spy)
    cv = canvas.ImageCanvas()
    cv.resize(900, 600)
    cv.show()
    qapp.processEvents()
    img = _big()
    t0 = time.perf_counter()
    cv.set_image(img)
    ms = (time.perf_counter() - t0) * 1000
    assert not on_main, "reduced on the window thread: %s" % on_main
    assert ms < 15.0, "set_image held the window %.0f ms" % ms
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 5 and cv._detail_pending is not None:
        qapp.processEvents()
        time.sleep(0.005)
    assert cv._detail_pending is None, "the sharp picture never came"
    need = cv._needed_scale(cv.transform().m11())
    assert abs(cv._pix_scale - need) <= 0.02 * need + 1e-3, (cv._pix_scale, need)
    assert not on_main
    cv.close()
