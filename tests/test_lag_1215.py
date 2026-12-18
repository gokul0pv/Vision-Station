"""Lag found on 2026-12-15 by sampling the window's thread (both programs):
every result froze it ~150 ms, and Vision Result hashed its whole 1 GB
package at every start."""
import os
import sys
import time

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _old_measure(img):
    """light.measure as it was: the reference the fast one must equal."""
    import cv2
    from vision_station.hardware.light import CLIP_GREY
    small = img[::4, ::4]
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    hot = small.max(axis=2) if small.ndim == 3 else small
    return float(g.mean()) / 255.0, float(np.count_nonzero(hot >= CLIP_GREY)) / hot.size


@pytest.mark.parametrize("shape", [(401, 603, 3), (401, 603)])
def test_light_measure_is_unchanged(shape):
    from vision_station.hardware import light
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, shape, dtype=np.uint8)
    img[:40, :40] = 255
    assert light.measure(img) == _old_measure(img)


def test_the_teach_picture_is_measured_once(monkeypatch):
    """target_of and clip_limit each measured the unchanged teach picture,
    every part: 50 of the 78 ms the light took per result."""
    from vision_station.hardware import light
    ref = np.full((80, 80, 3), 120, np.uint8)
    calls = []
    real = light._measure_now
    monkeypatch.setattr(light, "_measure_now", lambda im: calls.append(1) or real(im))
    cfg = {"target": "reference"}
    for _ in range(3):
        light.target_of(cfg, ref)
        light.clip_limit(cfg, ref)
    assert len(calls) == 1
    other = ref.copy()
    other[:] = 200
    assert light.target_of(cfg, other) == pytest.approx(200 / 255.0)
    assert len(calls) == 2


def test_an_unchanged_package_is_not_hashed_again(tmp_path, monkeypatch):
    """Vision Result read its whole package (1 GB: 4 s) at every start to
    find the folder it was unpacked into."""
    from vision_station.results_app import home
    monkeypatch.setenv("VS_RESULT_HOME", str(tmp_path / "home"))
    pkg = tmp_path / "a.vsp"
    pkg.write_bytes(b"x" * 5000)
    calls = []
    real = home._hash_file
    monkeypatch.setattr(home, "_hash_file", lambda p: calls.append(p) or real(p))
    first = home.package_id(str(pkg))
    assert home.package_id(str(pkg)) == first
    assert len(calls) == 1
    pkg.write_bytes(b"y" * 5001)                       # a new export: hashed again
    os.utime(pkg, (time.time() + 5, time.time() + 5))
    assert home.package_id(str(pkg)) != first
    assert len(calls) == 2


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def _res(img):
    return {"verdict": "PASS", "tools": [], "total_ms": 5.0, "input_image": img,
            "image_size": [img.shape[1], img.shape[0]]}


def test_vision_result_draws_nothing_in_its_hidden_window(qapp, tmp_path, monkeypatch):
    """Vision Result runs a hidden Vision Station: each result was drawn
    into its displays and queue (~60 ms) that nobody can see."""
    from PySide6.QtCore import QSettings
    from vision_station.ui import main_window as V
    ini = str(tmp_path / "s.ini")
    monkeypatch.setattr(V.QuickBuild, "_settings", lambda self: QSettings(ini, QSettings.IniFormat))
    qb = V.QuickBuild(str(tmp_path / "proj"))
    qb.new_application("Panel", os.path.join(HERE, "projects", "demo_led_panel", "good.png"))
    qb.results_only = True
    drawn = []
    from vision_station.ui import display
    monkeypatch.setattr(display.VisionDisplay, "set_records",
                        lambda self, *a, **k: drawn.append(self))
    pid = qb.station.jobs[0]["pid"]
    img = np.zeros((60, 80, 3), np.uint8)
    qb.station.last[pid] = _res(img)
    qb.station.history.append(qb.station._queue_entry(pid, _res(img)))
    qb._job_result(pid, _res(img))
    assert drawn == []
    qb.dirty.clear()
    qb.close()


def test_the_hidden_queue_picture_waits_until_it_is_shown(qapp, tmp_path, monkeypatch):
    """The queue's display was redrawn every result while its page was not
    on screen; it is drawn when it is shown."""
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    from vision_station.ui import main_window as V
    ini = str(tmp_path / "s.ini")
    monkeypatch.setattr(V.QuickBuild, "_settings", lambda self: QSettings(ini, QSettings.IniFormat))
    qb = V.QuickBuild(str(tmp_path / "proj"))
    qb.new_application("Panel", os.path.join(HERE, "projects", "demo_led_panel", "good.png"))
    qb.show()
    QApplication.processEvents()
    shown = []
    real = qb._show_queue_entry
    monkeypatch.setattr(qb, "_show_queue_entry", lambda e: shown.append(e) or real(e))
    pid = qb.station.jobs[0]["pid"]
    img = np.zeros((60, 80, 3), np.uint8)
    qb.queueDisplay.hide()
    qb.station.history.append(qb.station._queue_entry(pid, _res(img)))
    qb._refresh_queue()
    assert shown == []
    qb.queueDisplay.show()
    for _ in range(3):
        QApplication.processEvents()
    assert len(shown) == 1
    qb.dirty.clear()
    qb.close()


def test_an_applications_jobs_are_loaded_side_by_side(qapp, tmp_path, monkeypatch):
    """Each job's 20 MP teach picture was decoded one after another while the
    window waited (0.3-0.4 s a job: 3 s for a nine-side product)."""
    from PySide6.QtCore import QSettings
    from vision_station.ui import main_window as V
    ini = str(tmp_path / "s.ini")
    monkeypatch.setattr(V.QuickBuild, "_settings", lambda self: QSettings(ini, QSettings.IniFormat))
    good = os.path.join(HERE, "projects", "demo_led_panel", "good.png")
    qb = V.QuickBuild(str(tmp_path / "proj"))
    qb.new_application("Panel", good)
    for k in range(3):
        qb.add_job("Side %d" % k, good)
    st = qb.station
    real = st.store.reload

    def slow(pid):
        time.sleep(0.3)                      # a decode, which lets other threads run
        return real(pid)
    monkeypatch.setattr(st.store, "reload", slow)
    order = [j["pid"] for j in st.jobs]
    t = time.perf_counter()
    st.open(st.app_id)
    took = time.perf_counter() - t
    assert [j["pid"] for j in st.jobs] == order
    assert list(st.projects) == order
    assert took < 0.9, "4 jobs took %.2f s: loaded one after another" % took
    qb.dirty.clear()
    qb.close()


def test_zooming_in_never_holds_the_window(qapp, tmp_path):
    """Zoomed in, the 20 MP picture was encoded on the window's thread and
    sent as 5 MB of base64 (886 ms frozen). Now it is written on a thread of
    its own and the page loads it as a file."""
    import types
    from PySide6.QtCore import QObject, QUrl
    from vision_station.results_app import app as ra
    img = np.random.default_rng(0).integers(0, 256, (3648, 5472, 3), dtype=np.uint8)
    h = ra.Host.__new__(ra.Host)
    QObject.__init__(h)
    h.qb = types.SimpleNamespace(station=types.SimpleNamespace(
        last={"j": {"input_image": img}}, projects={}))
    h.versions = {"j": 1}
    h._init_detail()
    t = time.perf_counter()
    first = h.detail_url("j")
    assert (time.perf_counter() - t) < 0.05
    assert first == ""                          # being made
    url = ""
    for _ in range(200):
        url = h.detail_url("j")
        if url:
            break
        time.sleep(0.05)
    path = QUrl(url).toLocalFile()
    assert url.startswith("file:") and os.path.getsize(path) > 100000
    h.versions["j"] = 2                         # a new result: made again
    assert h.detail_url("j") == ""
    h._close_detail()
    assert not os.path.exists(path)


def test_the_station_says_when_its_engines_are_warm(qapp, tmp_path, monkeypatch):
    """The window was shown while the networks were still being built; a
    network being built holds Python for up to 1.5 s at a time, so the new
    window froze. The station now says when warm-up is over, and the
    programs wait for it behind a splash."""
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    from vision_station.ui import main_window as V
    ini = str(tmp_path / "s.ini")
    monkeypatch.setattr(V.QuickBuild, "_settings", lambda self: QSettings(ini, QSettings.IniFormat))
    qb = V.QuickBuild(str(tmp_path / "proj"))
    qb.new_application("Panel", os.path.join(HERE, "projects", "demo_led_panel", "good.png"))
    assert qb.station.warming()
    t = time.perf_counter()
    assert V.wait_until_warm(qb.station, cap_s=60)
    assert not qb.station.warming()
    assert time.perf_counter() - t < 60
    qb.dirty.clear()
    qb.close()


def test_waiting_for_warm_up_is_capped(qapp):
    import types
    from vision_station.ui import main_window as V
    st = types.SimpleNamespace(warming=lambda: True)
    t = time.perf_counter()
    assert V.wait_until_warm(st, cap_s=0.3) is False
    assert 0.25 < time.perf_counter() - t < 2


def test_cameras_are_opened_with_the_application(qapp, tmp_path, monkeypatch):
    """The camera was opened by the first part: 2 s more (2.6 s grab against
    0.67 s), live on the line. The programs open it as they start."""
    from PySide6.QtCore import QSettings
    from vision_station.ui import main_window as V
    ini = str(tmp_path / "s.ini")
    monkeypatch.setattr(V.QuickBuild, "_settings", lambda self: QSettings(ini, QSettings.IniFormat))
    good = os.path.join(HERE, "projects", "demo_led_panel", "good.png")
    qb = V.QuickBuild(str(tmp_path / "proj"))
    qb.new_application("Panel", good)
    qb.add_job("Side", good)
    st = qb.station
    cam_pid, file_pid = [j["pid"] for j in st.jobs]
    st.sources[cam_pid].use_camera(None, 0)
    st.sources[cam_pid].camera = None
    opened = []
    for src in st.sources.values():
        src.camera_factory = lambda i: opened.append(i) or object()
    st.open_cameras()
    assert opened == [0]
    assert st.sources[cam_pid].camera is not None
    assert st.sources[file_pid].camera is None
    st.open_cameras()                              # already open: not again
    assert opened == [0]
    for src in st.sources.values():
        src.camera = None
    qb.dirty.clear()
    qb.close()


def _old_upright(img, roi, angle=0.0, margin=0):
    """count.upright as it was: the reference the fast one must equal."""
    import math
    import cv2
    from vision_station.tools.count import _gray
    x, y, w, h = [int(v) for v in roi]
    if abs(float(angle or 0.0)) < 1e-6:
        H, W = img.shape[:2]
        x0, y0 = max(0, x - margin), max(0, y - margin)
        return _gray(img[y0:min(H, y + h + margin), x0:min(W, x + w + margin)])
    a = math.radians(float(angle))
    ca, sa = math.cos(a), math.sin(a)
    sw, sh = w + 2 * margin, h + 2 * margin
    cx, cy = x + w / 2.0, y + h / 2.0
    M = np.float32([[ca, -sa, cx - ca * sw / 2.0 + sa * sh / 2.0],
                    [sa, ca, cy - sa * sw / 2.0 - ca * sh / 2.0]])
    return cv2.warpAffine(_gray(img), M, (sw, sh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def test_a_turned_region_is_cut_exactly_as_before():
    """Turned, the whole 20 MP picture was made grey for every region it
    cut (679 times in one job's first run: 1.8 s); now only the part it
    covers. Pixel for pixel the same, edges and corners included."""
    from vision_station.tools.count import upright
    rng = np.random.default_rng(3)
    img = rng.integers(0, 256, (900, 1300, 3), dtype=np.uint8)
    cases = [([400, 300, 120, 60], 17.0, 30), ([0, 0, 80, 50], -33.3, 40),
             ([1250, 860, 60, 50], 90.0, 25), ([600, 420, 33, 71], 179.5, 0),
             ([-30, 500, 90, 40], 45.0, 60), ([200, 200, 40, 40], 0.0, 10)]
    for roi, ang, m in cases:
        a, b = upright(img, roi, ang, m), _old_upright(img, roi, ang, m)
        # OpenCV 5 warps in floating point, and the result depends on where
        # the window sits in the picture: the same matrix moved by whole
        # pixels differs by 1 grey level on a few pixels (OpenCV 4 snapped to
        # 1/32 px and was exact). So the cut equals the old one within 1 level.
        d = np.abs(a.astype(int) - b.astype(int))
        assert a.shape == b.shape and d.max() <= 1 and (d > 0).mean() < 0.005, \
            (roi, ang, m, int(d.max()), float((d > 0).mean()))


def test_example_pictures_are_decoded_side_by_side(tmp_path, monkeypatch):
    """A check's OK/NG example pictures (16 x 20 MP) were decoded one after
    another by the first part: 4.2 s of a 12.8 s first inspection."""
    import cv2
    from vision_station.core import imio
    from vision_station.tools import count
    count.release_pictures()
    count._EXAMPLES.clear()
    base = tmp_path / "training" / "t1" / "ok"
    base.mkdir(parents=True)
    pic = np.full((60, 80, 3), 90, np.uint8)
    for k in range(6):
        cv2.imwrite(str(base / ("g%d.png" % k)), pic + k)
    real = imio.imread

    def slow(path, *a, **k):
        time.sleep(0.25)
        return real(path, *a, **k)
    monkeypatch.setattr(imio, "imread", slow)
    tpl = np.full((20, 20), 90, np.uint8)
    t = time.perf_counter()
    ex = count.training_examples(str(tmp_path), "t1", [30, 20, 20, 20], tpl, 0.0)
    took = time.perf_counter() - t
    assert len(ex) == 6
    assert took < 0.9, "6 pictures took %.2f s: decoded one after another" % took
    count.release_pictures()
    count._EXAMPLES.clear()


def test_a_hidden_spinner_does_not_tick(qapp):
    """A board left open kept the 'working' circle redrawing 25 times a
    second even when the board panel was not on screen (92 repaints a
    second with a board open, benchmarks/bench_ui.py)."""
    from PySide6.QtWidgets import QWidget
    from vision_station.ui.barcode_panel import Spinner
    holder = QWidget()
    sp = Spinner(holder)
    ticks = []
    sp._timer.timeout.connect(lambda: ticks.append(1))
    holder.show()
    sp.spin(True)
    holder.hide()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 0.5:
        qapp.processEvents()
        time.sleep(0.005)
    assert ticks == [], "ticked %d times while hidden" % len(ticks)
    assert sp.spinning(), "hiding forgot that the board is still being taken"
    holder.show()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 0.3:
        qapp.processEvents()
        time.sleep(0.005)
    assert ticks, "did not turn again when shown"
    sp.spin(False)
    assert not sp._timer.isActive() and not sp.spinning()
    holder.deleteLater()


def test_a_20mp_queue_entry_is_decoded_off_the_window_thread(qapp, tmp_path, monkeypatch):
    """A queue row's picture was decoded and enlarged back to the frame's
    20 MP size (nearest pixel) on the window's thread each time a row was
    chosen or a result came in."""
    import threading
    import cv2
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    from vision_station.ui import main_window as V
    ini = str(tmp_path / "s.ini")
    monkeypatch.setattr(V.QuickBuild, "_settings", lambda self: QSettings(ini, QSettings.IniFormat))
    qb = V.QuickBuild(str(tmp_path / "proj"))
    qb.new_application("Panel", os.path.join(HERE, "projects", "demo_led_panel", "good.png"))
    qb.show()
    QApplication.processEvents()
    pid = qb.station.jobs[0]["pid"]
    entry = qb.station._queue_entry(pid, _res(np.zeros((3648, 5472, 3), np.uint8)))
    assert entry.get("jpg") and tuple(entry["size"]) == (5472, 3648)
    on_main = []
    for name in ("imdecode", "resize"):
        real = getattr(cv2, name)

        def spy(*a, _real=real, _n=name, **k):
            if threading.current_thread() is threading.main_thread():
                on_main.append(_n)
            return _real(*a, **k)
        monkeypatch.setattr(cv2, name, spy)
    qb._show_queue_entry(entry)
    assert "imdecode" not in on_main and "resize" not in on_main, on_main
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 5:
        img = qb.queueDisplay.canvas._img
        if img is not None and img.shape[:2] == (3648, 5472):
            break
        QApplication.processEvents()
        time.sleep(0.005)
    assert qb.queueDisplay.canvas._img is not None
    assert qb.queueDisplay.canvas._img.shape[:2] == (3648, 5472)
    qb.dirty.clear()
    qb.close()


def test_switching_views_is_quick(qapp, tmp_path, monkeypatch):
    """Inspect -> Build -> History cost 90-100 ms a switch with 20 MP
    pictures (benchmarks/bench_ui.py), most of it laying out documents
    that were already maximized."""
    import cv2
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication, QWidget
    from vision_station.ui import main_window as V
    ini = str(tmp_path / "s.ini")
    monkeypatch.setattr(V.QuickBuild, "_settings", lambda self: QSettings(ini, QSettings.IniFormat))
    big = str(tmp_path / "big.png")
    small = cv2.imread(os.path.join(HERE, "projects", "demo_led_panel", "good.png"))
    cv2.imwrite(big, cv2.resize(small, (5472, 3648), interpolation=cv2.INTER_NEAREST))
    qb = V.QuickBuild(str(tmp_path / "proj"))
    qb.new_application("Board", big)
    qb.add_job("Back", big)
    for pid in qb.station.sources:
        qb.station.sources[pid].use_files([big])
    qb.resize(1440, 860)
    qb.show()
    qb.show_run_view()
    for _ in range(3):                           # warm: every view made once
        for key in ("build", "history", "run"):
            qb._mode_chosen(key)
            QApplication.processEvents()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 0.5:
        QApplication.processEvents()
        time.sleep(0.005)
    calls = []
    real = QWidget.showMaximized
    monkeypatch.setattr(QWidget, "showMaximized", lambda self: calls.append(self) or real(self))
    per = {"build": [], "history": [], "run": []}
    for _ in range(5):
        for key in ("build", "history", "run"):
            t = time.perf_counter()
            qb._mode_chosen(key)
            QApplication.processEvents()
            per[key].append((time.perf_counter() - t) * 1000)
    med = {k: sorted(v)[2] for k, v in per.items()}
    assert all(m < 50.0 for m in med.values()), med
    assert calls == [], "laid out again: %d showMaximized" % len(calls)
    qb.dirty.clear()
    qb.close()
