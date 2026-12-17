"""How smooth the station window is: the figures the Inspect redesign is
judged by (docs/superpowers/specs/2026-12-15-inspect-qtquick-design.md).

    python benchmarks/bench_ui.py [--image big.png] [--glass] [--rounds 3]

A temporary copy of the demo project with two jobs (a front and a back),
file sources, a temporary INI; no camera, light or scanner. --image feeds
both jobs a picture of your choice (a 20 MP one shows the real cost).
Prints one JSON line and appends it to build/bench-ui.jsonl.
"""
import json
import os
import shutil
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


class _PaintCounter:
    def __init__(self):
        from PySide6.QtCore import QEvent, QObject

        class F(QObject):
            n = 0

            def eventFilter(self, _o, e):
                if e.type() == QEvent.Paint:
                    F.n += 1
                return False
        self.f = F()

    @property
    def n(self):
        return type(self.f).n

    def reset(self):
        type(self.f).n = 0


def _pump(app, seconds):
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        app.processEvents()
        time.sleep(0.002)


def _median(xs):
    xs = sorted(xs)
    return float(xs[len(xs) // 2])


def measure(image=None, glass=False, rounds=3, idle_s=4.0, quick=True):
    """Medians over `rounds`: idle_cpu_pct, board_open_paints_per_s (widget
    paints plus Qt Quick frames), switch_ms (one view switch), resize_ms,
    board_ms (a two-side board, inspections included). quick: the Qt Quick
    Inspect view (the application's default) or the widget run page."""
    os.environ["VS_INSPECT_QUICK"] = "1" if quick else "0"
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication, QMessageBox
    app = QApplication.instance() or QApplication([])
    from vision_station.ui import main_window as V
    from vision_station.ui import glass as G

    tmp = tempfile.mkdtemp(prefix="vs-bench-")
    shutil.copytree(os.path.join(ROOT, "projects", "demo_led_panel"),
                    os.path.join(tmp, "projects", "demo_led_panel"),
                    ignore=shutil.ignore_patterns("results", "dataset"))
    pic = image or os.path.join(ROOT, "projects", "demo_led_panel", "good.png")
    ini = os.path.join(tmp, "settings.ini")
    saved = (V.QuickBuild._settings, QMessageBox.question)
    V.QuickBuild._settings = lambda self: QSettings(ini, QSettings.IniFormat)
    QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)
    counter = _PaintCounter()
    app.installEventFilter(counter.f)
    w = None
    try:
        if glass:
            G.set_enabled(True, app)
        w = V.QuickBuild(os.path.join(tmp, "projects"))
        w.new_application("Board", pic)
        w.add_job("Back", pic)
        # one camera takes both sides, as on the line: a stand-in camera
        # puts its picture in each job's folder (Capture takes it)
        from vision_station.core import imio
        frame = imio.imread(pic)

        class _Cam:
            taken = 0

            def get_frame(self):
                _Cam.taken += 1
                return frame.copy()
        cam = _Cam()
        for i, pid in enumerate(w.station.sources, 1):
            f = os.path.join(tmp, "side%d" % i)
            os.makedirs(f)
            src = w.station.sources[pid]
            src.use_folder(f, consume=True, camera_feed=True)
            src.camera_factory = lambda _i: cam
        w.apply_barcode({"enabled": False, "one_job_at_a_time": True})
        w.resize(1440, 860)
        w.show()
        w.show_run_view()
        _pump(app, 0.6)
        frames = [0]
        if getattr(w, "_inspect_view", None) is not None:
            w._inspect_view.frameSwapped.connect(lambda: frames.__setitem__(0, frames[0] + 1))

        out = {}
        t0, c0 = time.perf_counter(), time.process_time()
        _pump(app, idle_s)
        out["idle_cpu_pct"] = 100.0 * (time.process_time() - c0) / (time.perf_counter() - t0)

        w.run_once()                         # the front: the board stays open
        w.station.wait(60)
        _pump(app, 0.2)
        counter.reset()
        frames[0] = 0
        _pump(app, idle_s)
        out["board_open_paints_per_s"] = (counter.n + frames[0]) / idle_s
        out["quick_frames_per_s"] = frames[0] / idle_s
        w.cancel_board(ask=False)

        sw = []
        for _ in range(rounds):
            for key in ("build", "history", "run"):
                t = time.perf_counter()
                w._mode_chosen(key)
                app.processEvents()
                sw.append((time.perf_counter() - t) * 1000)
        out["switch_ms"] = _median(sw)

        rs = []
        for i in range(rounds * 2):
            t = time.perf_counter()
            w.resize(*((980, 620) if i % 2 == 0 else (1440, 860)))
            app.processEvents()
            rs.append((time.perf_counter() - t) * 1000)
        out["resize_ms"] = _median(rs)

        bd = []
        for _ in range(rounds):
            t = time.perf_counter()
            for _side in range(2):
                w.run_once()
                w.station.wait(60)
                app.processEvents()
            bd.append((time.perf_counter() - t) * 1000)
        out["board_ms"] = _median(bd)
        out["inspections"] = float(sum(w.station.counts.values()))
        return out
    finally:
        app.removeEventFilter(counter.f)
        if w is not None:
            w.cycle = w.last_cycle = None
            w.dirty.clear()
            w.close()
            app.processEvents()
        if glass:
            G.set_enabled(False, app)
        V.QuickBuild._settings, QMessageBox.question = saved
        shutil.rmtree(tmp, ignore_errors=True)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--image")
    ap.add_argument("--glass", action="store_true")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--widgets", action="store_true", help="the widget run page, not Qt Quick")
    a = ap.parse_args(argv)
    m = measure(a.image, a.glass, a.rounds, quick=not a.widgets)
    m.update(image=os.path.basename(a.image) if a.image else "demo", glass=a.glass,
             view="widgets" if a.widgets else "quick",
             when=time.strftime("%Y-%m-%d %H:%M:%S"))
    line = json.dumps(m)
    print(line)
    os.makedirs(os.path.join(ROOT, "build"), exist_ok=True)
    with open(os.path.join(ROOT, "build", "bench-ui.jsonl"), "a", encoding="utf-8") as f:
        f.write(line + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
