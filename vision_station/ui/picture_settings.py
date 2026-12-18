"""Picture settings for one job: everything that makes its camera picture
-- the light level, the camera's exposure and gain, and the picture's black
point, white point and colour (core/picture_colour.py).

A panel in the Job Editor, in the place of Layers and Properties while it is
open (12-17: a window of its own covered the picture). The camera's live
picture is shown in the editor's own display as the "Live camera" picture,
at full size: it zooms and pans as any picture there, and the job's check
regions are drawn on it.

The AI reference image fills these in; here they can be seen and changed.
They are the job's own (its recipe: light_level, camera_exposure_ms,
camera_gain, image_source.colour) and every run of the job takes its
picture with them; other jobs on the same camera keep theirs.

The camera's picture is taken on a thread of its own: a 20-megapixel frame
at a long exposure takes up to a second, and the sliders must not wait for
it. The colour sliders work on the last frame at once; exposure, gain and
light take effect on the next frame. While an inspection runs, the panel
takes no pictures.
"""
import threading
import time

from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtWidgets import (QCheckBox, QDoubleSpinBox, QFormLayout, QFrame,
                               QHBoxLayout, QLabel, QMessageBox, QPushButton,
                               QScrollArea, QSlider, QSpinBox, QVBoxLayout, QWidget)

from vision_station.core import picture_colour

LIVE = "Live camera"           # the display's record while the panel is open


class _Grabber(QObject):
    """Frames from the camera, one after another, at the settings asked for."""
    frame = Signal(object)               # full-size raw picture
    failed = Signal(str)

    def __init__(self, cam, paused=None):
        super().__init__()
        self.cam = cam
        self.paused = paused or (lambda: False)
        self.want = {"ms": None, "gain": None}
        self.lock = threading.Lock()
        self.stop = False
        self.busy = threading.Event()        # a frame waiting to be shown

    @Slot()
    def run(self):
        while not self.stop:
            if self.paused() or self.busy.is_set():
                time.sleep(0.1)              # an inspection runs, or the last frame is not shown yet
                continue
            with self.lock:
                ms, gain = self.want["ms"], self.want["gain"]
            try:
                kw = {"gain": gain} if gain is not None else {}
                at = getattr(self.cam, "frame_at_exposure", None)
                img = (at(ms, settle=2, timeout_s=4.0, **kw) if callable(at)
                       else self.cam.frame_after(None, settle=2, timeout_s=4.0))
            except Exception as e:
                img = None
                self.failed.emit(str(e))
            if self.stop:
                break
            if img is None:
                self.failed.emit(getattr(self.cam, "last_error", "") or
                                 "the camera gave no picture")
                time.sleep(0.3)
                continue
            self.busy.set()
            self.frame.emit(img)
            time.sleep(0.05)


def _slider(lo, hi, val):
    s = QSlider(Qt.Horizontal)
    s.setRange(lo, hi)
    s.setValue(int(val))
    s.setMinimumWidth(110)
    return s


def _row(*ws):
    w = QWidget()
    h = QHBoxLayout(w)
    h.setContentsMargins(0, 0, 0, 0)
    h.setSpacing(6)
    for x in ws:
        h.addWidget(x)
    return w


def _quiet(w, v):
    w.blockSignals(True)
    w.setValue(v)
    w.blockSignals(False)


def _hint(text):
    lab = QLabel(text)
    lab.setObjectName("hint")
    lab.setWordWrap(True)
    return lab


class PictureSettingsPanel(QWidget):
    """closed: emitted when the panel has let the camera and light go."""
    closed = Signal()

    def __init__(self, editor):
        super().__init__(editor)
        self.setObjectName("pictureSettingsPanel")
        self.editor, self.qb, self.pid = editor, editor.qb, editor.pid
        st = self.qb.station
        self.src = st.sources.get(self.pid)
        self.p = st.projects.get(self.pid)
        self.light = st.light
        self._full = None
        self._thread = self._grabber = self._cam = None
        self._held = False
        self._open = True

        from vision_station.ui.settings_dialog import load_camera_settings
        idx = self.src.camera_index if self.src is not None else 0
        base = load_camera_settings(self.qb._settings(), idx)
        self.base_ms = float(base.exposure_ms) if base is not None and base.exposure_ms else 10.0
        self.base_gain = float(base.gain_db or 0) if base is not None else 0.0
        spec = self.p.spec if self.p is not None else {}
        colour = (self.src.colour if self.src is not None else None) or {}
        self.start = {
            "level": spec.get("light_level"),
            "ms": spec.get("camera_exposure_ms"),
            "gain": spec.get("camera_gain"),
            "colour": dict(colour) if colour else None}

        title = QLabel("Picture settings")
        title.setObjectName("sectionTitle")
        f = title.font()
        f.setBold(True)
        title.setFont(f)
        self.stats = QLabel("Starting the camera...")
        self.stats.setObjectName("hint")
        self.stats.setWordWrap(True)

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        self.level = QSpinBox()
        self.level.setRange(0, 255)
        self.levelS = _slider(0, 255, 0)
        lv = spec.get("light_level")
        if lv is None:
            lv = self.light.level() if self.light.enabled else 128
        self.level.setValue(int(lv))
        self.levelS.setValue(int(lv))
        self.levelS.valueChanged.connect(self.level.setValue)
        self.level.valueChanged.connect(lambda x: _quiet(self.levelS, x))
        lrow = _row(self.levelS, self.level)
        form.addRow("Light", lrow)
        if not self.light.enabled:
            lrow.setEnabled(False)
            lrow.setToolTip("The light is not controlled by Vision Station (Settings > Light)")

        self.ms = QDoubleSpinBox()
        self.ms.setRange(0.1, 200.0)
        self.ms.setDecimals(2)
        self.ms.setSuffix(" ms")
        self.ms.setSingleStep(0.5)
        self.ms.setValue(float(spec.get("camera_exposure_ms") or self.base_ms))
        self.msS = _slider(1, 2000, self.ms.value() * 10)
        self.msS.valueChanged.connect(lambda v: self.ms.setValue(v / 10.0))
        self.ms.valueChanged.connect(lambda v: _quiet(self.msS, int(v * 10)))
        form.addRow("Exposure", _row(self.msS, self.ms))

        unit, glo, ghi = self._gain_unit()
        self.gain = QDoubleSpinBox()
        self.gain.setRange(float(glo), float(ghi))
        self.gain.setDecimals(0 if unit == "raw" else 1)
        self.gain.setSuffix(" dB" if unit == "dB" else "")
        g = spec.get("camera_gain")
        self.gain.setValue(float(g if g is not None else self.base_gain))
        self.gainOwn = QCheckBox("Camera's own")
        self.gainOwn.setToolTip("Use the gain set in Settings > Camera for this job. More "
                                "gain brightens a dark picture but adds noise - prefer "
                                "light or exposure.")
        self.gainOwn.setChecked(g is None)
        self.gain.setEnabled(g is not None)
        self.gainOwn.toggled.connect(lambda on: self.gain.setEnabled(not on))
        form.addRow("Gain", _row(self.gain, self.gainOwn))

        c = colour or {}
        self.clear = QCheckBox("Clearer picture (levels and colour)")
        self.clear.setChecked(bool(colour))
        form.addRow(self.clear)
        self.black = _slider(0, 80, c.get("black", 0))
        self.white = _slider(120, 255, c.get("white", 255))
        self.sat = _slider(50, 200, round(100 * float(c.get("saturation", 1.0))))
        self.blackL, self.whiteL, self.satL = QLabel(), QLabel(), QLabel()
        for lab in (self.blackL, self.whiteL, self.satL):
            lab.setMinimumWidth(40)
        form.addRow("Black", _row(self.black, self.blackL))
        form.addRow("White", _row(self.white, self.whiteL))
        form.addRow("Colour", _row(self.sat, self.satL))
        self.autoColour = QPushButton("Auto levels")
        self.autoColour.setToolTip("Black and white points from the live picture")
        self.autoColour.clicked.connect(self._auto_colour)
        form.addRow("", self.autoColour)
        for w in (self.black, self.white, self.sat):
            w.valueChanged.connect(self._colour_changed)
        self.clear.toggled.connect(self._colour_changed)

        self.aiBtn = QPushButton("Let the AI choose...")
        self.aiBtn.setToolTip("Try light levels and exposures, judge each picture with the AI, "
                              "and take a new good reference at the best")
        self.aiBtn.clicked.connect(self._ai_choose)
        self.refBtn = QPushButton("Use as good reference")
        self.refBtn.setToolTip("Save these settings and make the live picture this job's "
                               "good reference - a GOOD part must be under the camera")
        self.refBtn.clicked.connect(self._use_as_reference)
        self.saveBtn = QPushButton("Save")
        self.saveBtn.setObjectName("primaryButton")
        self.saveBtn.clicked.connect(self._save)
        close = QPushButton("Close")
        close.setToolTip("Close without saving")
        close.clicked.connect(self.close_panel)

        body = QWidget()
        bl = QVBoxLayout(body)
        bl.setContentsMargins(12, 10, 12, 10)
        bl.setSpacing(8)
        bl.addWidget(title)
        bl.addWidget(_hint("Live camera picture on the left - zoom and drag it as any "
                           "picture. These settings are this job's own."))
        bl.addLayout(form)
        bl.addWidget(self.aiBtn)
        bl.addWidget(self.stats)
        bl.addStretch(1)
        bl.addWidget(_hint("Checks compare with the good reference: after a change, "
                           "take it again."))
        bl.addWidget(self.refBtn)
        bb = QHBoxLayout()
        bb.addWidget(close)
        bb.addStretch(1)
        bb.addWidget(self.saveBtn)
        bl.addLayout(bb)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(body)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(scroll)
        self.setMinimumWidth(300)

        self._lightTimer = QTimer(self)
        self._lightTimer.setSingleShot(True)
        self._lightTimer.setInterval(150)
        self._lightTimer.timeout.connect(self._send_light)
        self.level.valueChanged.connect(lambda _v: self._lightTimer.start())
        for w in (self.ms, self.gain):
            w.valueChanged.connect(self._camera_changed)
        self.gainOwn.toggled.connect(self._camera_changed)
        self._colour_changed()
        QTimer.singleShot(0, self._start)

    # ------------------------------------------------------------ helpers
    def _gain_unit(self):
        from vision_station.ui.main_window import open_camera
        try:
            cam = self._cam or open_camera(self.src.camera_index)
            self._cam = cam
            t0 = time.time()
            while getattr(cam, "backend", None) is None and cam.is_alive() \
                    and time.time() - t0 < 8:
                time.sleep(0.05)
            got = cam.call(lambda pc: pc.gain_unit() if pc is not None else None)
            if got and got[0]:
                return got
        except Exception as e:
            print("[picture] gain range not read: %s" % e)
        return "dB", 0.0, 48.0

    def colour(self):
        if not self.clear.isChecked():
            return None
        return picture_colour.clean({"black": self.black.value(), "white": self.white.value(),
                                     "saturation": self.sat.value() / 100.0})

    def gain_value(self):
        return None if self.gainOwn.isChecked() else float(self.gain.value())

    # ------------------------------------------------------------ the camera
    def _start(self):
        from vision_station.ui.main_window import open_camera
        if not self._open:
            return
        if self.src is None:
            self.stats.setText("This job has no camera")
            return
        if self._cam is None:
            self._cam = open_camera(self.src.camera_index)
        if self.light.enabled:
            self.light.hold("picture")
            self._held = True
            self._send_light()
        st = self.qb.station
        self._grabber = _Grabber(self._cam, paused=lambda: st.running)
        self._camera_changed()
        self._thread = QThread(self)
        self._grabber.moveToThread(self._thread)
        self._thread.started.connect(self._grabber.run)
        self._grabber.frame.connect(self._got, Qt.QueuedConnection)
        self._grabber.failed.connect(lambda why: self.stats.setText("Camera: %s" % why),
                                     Qt.QueuedConnection)
        self._thread.start()

    def _stop(self):
        if self._grabber is not None:
            self._grabber.stop = True
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait(8000)
        self._thread = self._grabber = None
        cam = self._cam
        self._cam = None
        if cam is not None:
            try:                                   # the camera's own exposure and gain back
                base = getattr(cam, "base_settings", None)
                if base is not None:
                    cam.update_settings(base)
            except Exception as e:
                print("[picture] camera settings not put back: %s" % e)
            cam.stop()
        if self._held:
            self.light.release("picture")
            self._held = False

    def resume(self):
        """After an inspection: the run set the light and camera for its
        job; this panel's settings again."""
        if not self._open:
            return
        if self._held:
            self._send_light()
        self._camera_changed()               # the camera thread knows what it holds

    def _send_light(self):
        if self.light.enabled:
            self.light.send_level(int(self.level.value()))

    def _camera_changed(self, *_):
        if self._grabber is None:
            return
        ms = float(self.ms.value())
        with self._grabber.lock:
            self._grabber.want = {"ms": None if abs(ms - self.base_ms) < 1e-3 else ms,
                                  "gain": self.gain_value()}

    @Slot(object)
    def _got(self, full):
        g = self._grabber
        self._full = full
        self._show()
        if g is not None:
            g.busy.clear()

    # ------------------------------------------------------------ the picture
    def _colour_changed(self, *_):
        on = self.clear.isChecked()
        for w in (self.black, self.white, self.sat, self.autoColour):
            w.setEnabled(on)
        self.blackL.setText("%d" % self.black.value())
        self.whiteL.setText("%d" % self.white.value())
        self.satL.setText("%d %%" % self.sat.value())
        self._show()

    def _auto_colour(self):
        if self._full is None:
            return
        c = picture_colour.measure(self._full) or {}
        for w, v in ((self.black, c.get("black", 0)), (self.white, c.get("white", 255)),
                     (self.sat, round(100 * c.get("saturation", 1.0)))):
            _quiet(w, int(v))
        self._colour_changed()

    def picture(self):
        """The live picture as the job would take it now, or None."""
        if self._full is None:
            return None
        return picture_colour.apply(self._full, self.colour())

    def _show(self):
        img = self.picture()
        if img is None or not self._open:
            return
        small = img[::8, ::8]
        grey = small.mean(axis=2)
        clip = float((small.max(axis=2) >= 250).mean())
        self.stats.setText("Live: mean grey %.0f %%, burnt out %.1f %%" % (
            100 * grey.mean() / 255.0, 100 * clip))
        self.editor.show_live(LIVE, img)

    # ------------------------------------------------------------ actions
    def values(self):
        ms = float(self.ms.value())
        return {"level": int(self.level.value()) if self.light.enabled else None,
                "ms": None if abs(ms - self.base_ms) < 1e-3 else ms,
                "gain": self.gain_value(), "colour": self.colour()}

    def changed(self):
        v, s = self.values(), self.start
        return (v["ms"] != (float(s["ms"]) if s["ms"] else None)
                or v["gain"] != (float(s["gain"]) if s["gain"] is not None else None)
                or v["colour"] != picture_colour.clean(s["colour"])
                or (v["level"] is not None and v["level"] != s["level"]))

    def apply_to_job(self):
        """The values into the job's recipe (on disk and in memory)."""
        from vision_station.ui.main_window import write_recipe_keys
        v = self.values()
        p = self.qb.station.projects.get(self.pid)
        if p is None:
            return False
        keys = {"camera_exposure_ms": v["ms"], "camera_gain": v["gain"]}
        if v["level"] is not None:
            keys["light_level"] = v["level"]
            if v["level"] != self.start["level"]:
                self.light.forget_job(self.pid)
        self.src.colour = v["colour"]
        keys["image_source"] = self.src.to_spec()
        for k, x in keys.items():
            if x is None:
                p.spec.pop(k, None)
            else:
                p.spec[k] = x
        write_recipe_keys(p.path, keys)
        self.start = {"level": v["level"], "ms": v["ms"], "gain": v["gain"],
                      "colour": v["colour"]}
        return True

    def _use_as_reference(self):
        img = self.picture()
        if img is None:
            QMessageBox.information(self, "Picture settings", "No picture from the camera yet.")
            return False
        # the reference first: refused (another size), the settings stay
        # unsaved too -- saved alone they no longer matched the reference
        if self.editor.set_reference(image=img):
            self.apply_to_job()
            self.qb.statusBar().showMessage(
                "%s: new good reference taken with these picture settings" %
                self.qb.job_name(self.pid), 10000)
            self.close_panel()
            return True
        return False

    def _save(self):
        if not self.changed():
            self.close_panel()
            return
        if self.p is not None and self.p.reference is not None:
            a = QMessageBox.question(
                self, "Picture settings",
                "The good reference picture was taken with the old settings, and every "
                "check compares with it.\n\nTake the live picture as the new good "
                "reference too?\n\n(Yes is recommended. Make sure a GOOD part is under "
                "the camera.)",
                QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel, QMessageBox.Yes)
            if a == QMessageBox.Cancel:
                return
            if a == QMessageBox.Yes:
                self._use_as_reference()
                return
        self.apply_to_job()
        self.close_panel()

    def _ai_choose(self):
        """The AI reference image (light, exposure, colour), then its values
        shown here to adjust."""
        self._stop()
        got = self.editor.teach_with_best_light()
        p = self.qb.station.projects.get(self.pid)
        if got is not None and p is not None:
            self.p = p
            spec = p.spec
            if spec.get("light_level") is not None:
                self.level.setValue(int(spec["light_level"]))
            self.ms.setValue(float(spec.get("camera_exposure_ms") or self.base_ms))
            c = self.src.colour or {}
            self.clear.setChecked(bool(c))
            if c:
                _quiet(self.black, int(c.get("black", 0)))
                _quiet(self.white, int(c.get("white", 255)))
                _quiet(self.sat, int(round(100 * float(c.get("saturation", 1.0)))))
            self.start = {"level": spec.get("light_level"),
                          "ms": spec.get("camera_exposure_ms"),
                          "gain": spec.get("camera_gain"),
                          "colour": dict(c) if c else None}
            self._colour_changed()
        self._start()

    def close_panel(self):
        """Camera and light let go, the live picture taken off the display."""
        if not self._open:
            return
        self._open = False
        self._stop()
        self.closed.emit()
