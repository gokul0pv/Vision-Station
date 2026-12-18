"""Live test of a job's AI model, right after its teaching run.

The job's camera picture, inspected again and again: every check found or
missed, and how sure the AI is of each, so the board can be moved and tilted
by hand and watched to hold. Nothing is saved and nothing is counted -- it is
not a run of the line.

    LiveTestDialog(parent, job_name, grab, inspect, records_for).exec()

grab     () -> picture (BGR) or None
inspect  picture -> the job's result (core.engine Project.inspect, kept images)
"""
import threading
import time

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QDialog, QHBoxLayout, QHeaderView, QLabel, QPushButton,
                               QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout)

from vision_station.ui import theme
from vision_station.ui.display import VisionDisplay

POLL_MS = 100


class LiveTestDialog(QDialog):
    def __init__(self, parent, job_name, grab, inspect, records_for):
        super().__init__(parent)
        self.setObjectName("liveTest")
        self.setWindowTitle("Live test - %s" % job_name)
        self.resize(1250, 800)
        self._grab, self._inspect, self._records_for = grab, inspect, records_for
        self._lock = threading.Lock()
        self._latest = None                  # (result, seconds) not shown yet
        self._error = ""
        self._stop = threading.Event()
        self._paused = threading.Event()
        self.frames = 0
        self.passed = 0
        # per check: times looked for, times found, least AI confidence
        self.stats = {}

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        self.head = QLabel("Starting the camera...")
        f = self.head.font()
        f.setPointSizeF(f.pointSizeF() * 1.25)
        f.setBold(True)
        self.head.setFont(f)
        lay.addWidget(self.head)
        help_ = QLabel("Move and tilt the board as it can lie on the line. Each check shows "
                       "whether it passes now, the AI's confidence now, and the lowest it "
                       "has been since the test started. Nothing is saved.")
        help_.setWordWrap(True)
        help_.setObjectName("rowHelp")
        lay.addWidget(help_)
        split = QSplitter(Qt.Horizontal)
        self.display = VisionDisplay(records=True, toolbar=False)
        split.addWidget(self.display)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Check", "Now", "AI now", "AI lowest"])
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.NoSelection)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.Stretch)
        for c in (1, 2, 3):
            hh.setSectionResizeMode(c, QHeaderView.ResizeToContents)
        split.addWidget(self.table)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        lay.addWidget(split, 1)
        row = QHBoxLayout()
        self.status = QLabel("")
        self.status.setObjectName("rowHelp")
        row.addWidget(self.status, 1)
        self.resetBtn = QPushButton("Reset lowest")
        self.resetBtn.clicked.connect(self.reset)
        self.pauseBtn = QPushButton("Pause")
        self.pauseBtn.setCheckable(True)
        self.pauseBtn.toggled.connect(self._pause)
        close = QPushButton("Close")
        close.setObjectName("primaryButton")
        close.clicked.connect(self.accept)
        for b in (self.resetBtn, self.pauseBtn, close):
            row.addWidget(b)
        lay.addLayout(row)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self._thread = threading.Thread(target=self._loop, name="live-test", daemon=True)

    # -- the worker ---------------------------------------------------------
    def start(self):
        self._thread.start()
        self.timer.start(POLL_MS)
        return self

    def _loop(self):
        while not self._stop.is_set():
            if self._paused.is_set():
                time.sleep(0.05)
                continue
            t0 = time.time()
            try:
                img = self._grab()
                if img is None:
                    raise RuntimeError("the camera gave no picture")
                res = self._inspect(img)
                with self._lock:
                    self._latest = (res, time.time() - t0)
                    self._error = ""
            except Exception as e:
                with self._lock:
                    self._error = str(e)
                time.sleep(0.5)

    def _pause(self, on):
        (self._paused.set if on else self._paused.clear)()
        self.pauseBtn.setText("Resume" if on else "Pause")

    def reset(self):
        self.stats.clear()
        self.frames = self.passed = 0

    # -- showing ------------------------------------------------------------
    def poll(self):
        with self._lock:
            got, self._latest = self._latest, None
            err = self._error
        if err:
            self.status.setText("Not inspected: %s" % err)
        if got is None:
            return
        res, secs = got
        self.show_result(res, secs)

    def show_result(self, res, secs=0.0):
        self.frames += 1
        ok = res.get("verdict") == "PASS"
        self.passed += ok
        tools = [t for t in res.get("tools", []) if t.get("tool_type", t.get("type")) != "align"]
        n_ok = sum(1 for t in tools if t.get("status") == "pass")
        self.head.setText("%s   %d of %d checks pass" % ("PASS" if ok else "FAIL", n_ok,
                                                         len(tools)))
        self.head.setStyleSheet("color: %s;" % theme.tone_text("pass" if ok else "fail"))
        self.status.setText("%d pictures, %d passed  -  %.1f s each" % (
            self.frames, self.passed, secs))
        try:
            self.display.canvas.fit_mode = True
            self.display.set_records(self._records_for(res))
        except Exception as e:                    # the table still tells the story
            self.status.setText("%s  (picture not shown: %s)" % (self.status.text(), e))
        self._fill(tools)

    def _fill(self, tools):
        self.table.setRowCount(len(tools))
        # failing checks first: those are the ones to look at
        tools = sorted(tools, key=lambda t: (t.get("status") == "pass", t.get("tool_id", "")))
        for i, t in enumerate(tools):
            tid = t.get("tool_id", "")
            v = t.get("values") or {}
            conf = v.get("ai_confidence")
            s = self.stats.setdefault(tid, {"seen": 0, "found": 0, "low": None})
            if conf is not None:
                s["seen"] += 1
                s["found"] += bool(v.get("ai_found"))
                s["low"] = conf if s["low"] is None else min(s["low"], conf)
            status = t.get("status", "")
            cells = [tid, "OK" if status == "pass" else status.upper() or "-",
                     "-" if conf is None else "%.2f" % conf,
                     "-" if s["low"] is None else "%.2f" % s["low"]]
            for c, text in enumerate(cells):
                it = QTableWidgetItem(text)
                if c == 1:
                    it.setForeground(QColor(theme.tone_text("pass" if status == "pass"
                                                            else "fail")))
                if c == 0 and t.get("message"):
                    it.setToolTip(t["message"])
                self.table.setItem(i, c, it)

    def done(self, r):
        self._stop.set()
        self.timer.stop()
        self._thread.join(timeout=10)
        super().done(r)
