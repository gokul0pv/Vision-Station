"""Live Camera: the camera's picture at full rate, for setting up -- aiming the
camera, positioning the part, focusing and choosing an exposure. Nothing is
inspected.

It shares the camera with the jobs (a GigE Basler admits one connection, see
vp_app.SharedCamera), so it can stay open while a job runs. Exposure and gain
set here are remembered per camera and used whenever the camera is opened.

Positioning aids are drawn as scene items over the image, in full image
coordinates, rather than painted into each frame: a 20-megapixel frame costs
tens of milliseconds to copy and draw on, a line item nothing.
"""
import time

import cv2
import math

from PySide6.QtCore import QLineF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPen
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QFileDialog, QFrame, QHBoxLayout,
                               QLabel, QPushButton, QSlider, QSpinBox, QToolButton, QVBoxLayout,
                               QWidget)

from vision_station.ui.display import VisionDisplay

OVERLAYS = ("None", "Centre cross", "Thirds grid", "Fine grid (10 x 10)")


def focus_score(img):
    """Sharpness of the centre of the frame: variance of the Laplacian over a
    full-resolution crop. Only comparable from moment to moment on the same
    scene -- turn the focus ring and watch for the peak."""
    h, w = img.shape[:2]
    s = min(h, w, 800)
    y, x = (h - s) // 2, (w - s) // 2
    g = img[y:y + s, x:x + s]
    if g.ndim == 3:
        g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_32F).var())


def brightness(img):
    """(mean 0-255, percent of pixels at 255) on a cheap subsample."""
    sub = img[::8, ::8]
    return float(sub.mean()), float((sub.max(axis=2) if sub.ndim == 3 else sub)
                                    .__ge__(255).mean() * 100.0)


class LiveCameraWindow(QWidget):
    """settings: a QSettings to remember exposure and gain in (may be None).
    open_camera: index -> started (shared) camera handle."""

    angleChanged = Signal(int, float)
    POLL_MS = 60

    def __init__(self, open_camera, settings=None, index=0, parent=None):
        super().__init__(parent, Qt.Window)
        self.setWindowTitle("Live Camera")
        self.setObjectName("liveCamera")
        self.resize(1100, 760)
        from vision_station.ui import glass
        glass.prepare(self)                  # glass from its first frame, not remade
        self._open_camera = open_camera
        self._qs = settings
        self.cam = None
        self._last_seq = -1
        self._frame = None
        self._fps_t, self._fps_n, self._fps = time.time(), 0, 0.0
        self._overlay_items = []
        self._fitted_size = None

        # ---- controls ------------------------------------------------------
        # One slim header (camera, frame rate, icon buttons), the picture, and
        # a side panel in sections -- CAMERA, EXPOSURE, LIGHT, GUIDE -- each a
        # slider with its number. The single row of every control was too
        # crowded to read; the light was only in Settings.
        from vision_station.ui import icons
        from vision_station.ui.design import make_switch
        self.index = QSpinBox()
        self.index.setRange(0, 16)
        self.index.setValue(index)
        self.index.setPrefix("Camera ")
        self.index.setToolTip("Which camera: its address and settings are under "
                              "Settings > Camera (0 = the first, or only, camera)")
        self.camName = QLabel("")
        self.camName.setObjectName("liveTitle")
        self.exposure = QDoubleSpinBox()
        self.exposure.setRange(0.05, 5000.0)
        self.exposure.setDecimals(2)
        self.exposure.setSuffix(" ms")
        self.exposure.setSingleStep(5.0)
        self.exposure.setKeyboardTracking(False)
        self.exposure.setToolTip("Longer is brighter; a moving part blurs when it is too long")
        self.gain = QDoubleSpinBox()
        self.gain.setRange(0.0, 5000.0)
        self.gain.setDecimals(1)
        self.gain.setKeyboardTracking(False)
        self.gain.setToolTip("Electronic brightening: adds noise. Prefer exposure or light.")
        self.autoExp = make_switch(False)
        self.autoExp.setToolTip("Let the camera choose the exposure -- for looking around "
                                "only; turn it off before inspecting")
        self.overlay = QComboBox()
        self.overlay.addItems(OVERLAYS)
        self.overlay.setCurrentIndex(1)
        self.overlay.setToolTip("Lines over the picture for lining the part up")

        def tool(icon, tip, checkable=False, primary=False):
            b = QToolButton()
            ic = icons.icon(icon)
            if ic.isNull():
                ic = icons._ph_icon(icon, theme_ink()) or ic
            if ic.isNull():
                b.setText({"pause": "❚❚"}.get(icon, icon[:1].upper()))
            b.setIcon(ic)
            b.setIconSize(QSize(20, 20))
            b.setToolTip(tip)
            b.setCheckable(checkable)
            b.setAutoRaise(False)
            b.setObjectName("liveIconPrimary" if primary else "liveIcon")
            b.setFixedSize(38, 38)
            return b
        self.fitBtn = tool("fit", "Fit the picture to the window")
        self.pauseBtn = tool("pause", "Pause / resume the picture", checkable=True)
        self.saveBtn = tool("save", "Save the frame at full resolution (with its light level) "
                                    "-- for example as a job's reference image", primary=True)
        self.settingsBtn = tool("gear", "Camera settings: the IP address and every setting -- "
                                        "white balance, trigger, sensor region, network")
        self.settingsBtn.clicked.connect(self._open_settings)
        self.fpsChip = QLabel("")
        self.fpsChip.setObjectName("liveChip")
        self.fpsChip.setFixedHeight(38)
        self.fpsChip.setMinimumWidth(96)
        self.fpsChip.setAlignment(Qt.AlignCenter)

        head = QHBoxLayout()
        head.setContentsMargins(16, 10, 14, 10)
        head.setSpacing(10)
        camIcon = QLabel()
        icons.set_label(camIcon, "image_source", 22)
        names = QVBoxLayout()
        names.setSpacing(0)
        cap = QLabel("LIVE CAMERA")
        cap.setObjectName("liveCaps")
        names.addWidget(cap)
        names.addWidget(self.camName)
        head.addWidget(camIcon)
        head.addLayout(names)
        head.addStretch(1)
        head.addWidget(self.fpsChip)
        for w in (self.fitBtn, self.pauseBtn, self.saveBtn, self.settingsBtn):
            head.addWidget(w)
        header = QFrame()
        header.setObjectName("liveHeader")
        header.setLayout(head)

        # ---- the side panel ------------------------------------------------
        side = QFrame()
        side.setObjectName("liveSide")
        side.setFixedWidth(330)
        sv = QVBoxLayout(side)
        sv.setContentsMargins(18, 16, 18, 16)
        sv.setSpacing(0)

        def section(title, right=None):
            box = QVBoxLayout()
            box.setSpacing(10)
            h = QHBoxLayout()
            t = QLabel(title.upper())
            t.setObjectName("liveCaps")
            h.addWidget(t)
            h.addStretch(1)
            if right is not None:
                h.addWidget(right)
            box.addLayout(h)
            sv.addLayout(box)
            return box

        def rule():
            ln = QFrame()
            ln.setObjectName("liveRule")
            ln.setFixedHeight(1)
            sv.addSpacing(14)
            sv.addWidget(ln)
            sv.addSpacing(14)

        def slider_row(box, label, slider, number):
            r = QHBoxLayout()
            r.setSpacing(10)
            lab = QLabel(label)
            lab.setObjectName("liveLabel")
            lab.setFixedWidth(78)
            r.addWidget(lab)
            r.addWidget(slider, 1)
            number.setFixedWidth(110)
            slider.setFixedHeight(22)
            r.addWidget(number)
            box.addLayout(r)
            return lab

        b = section("Camera")
        b.addWidget(self.index)
        rule()
        autoBox = QHBoxLayout()
        autoBox.setSpacing(8)
        al = QLabel("Auto")
        al.setObjectName("liveLabel")
        autoBox.addWidget(al)
        autoBox.addWidget(self.autoExp)
        autoW = QWidget()
        autoW.setLayout(autoBox)
        autoBox.setContentsMargins(0, 0, 0, 0)
        b = section("Exposure", autoW)
        self.expSlider = QSlider(Qt.Horizontal)
        self.expSlider.setRange(0, 1000)            # logarithmic: 0.05 ms .. 5 s
        self.expSlider.setToolTip(self.exposure.toolTip())
        slider_row(b, "Time", self.expSlider, self.exposure)
        self.gainSlider = QSlider(Qt.Horizontal)
        self.gainSlider.setRange(0, 1000)
        self.gainSlider.setToolTip(self.gain.toolTip())
        self.gainLabel = slider_row(b, "Gain", self.gainSlider, self.gain)
        rule()
        # the light, here as well as in Settings: aiming and focusing need it
        self.lightSwitch = make_switch(False)
        self.lightSwitch.setToolTip("Switch the light on or off now")
        self.lightState = QLabel("")
        self.lightState.setObjectName("liveLabel")
        sw = QHBoxLayout()
        sw.setContentsMargins(0, 0, 0, 0)
        sw.setSpacing(8)
        sw.addWidget(self.lightState)
        sw.addWidget(self.lightSwitch)
        swW = QWidget()
        swW.setLayout(sw)
        b = section("Light", swW)
        self.lightSlider = QSlider(Qt.Horizontal)
        self.lightSlider.setRange(0, 255)
        self.lightSlider.setPageStep(8)
        self.lightLevel = QSpinBox()
        self.lightLevel.setRange(0, 255)
        self.lightLevel.setKeyboardTracking(False)
        tip = ("The light's brightness (0-255), changed as you move it and kept as the "
               "brightness in Settings > Light. A job taught from a camera picture uses "
               "that picture's level when it runs.")
        self.lightSlider.setToolTip(tip)
        self.lightLevel.setToolTip(tip)
        slider_row(b, "Level", self.lightSlider, self.lightLevel)
        self.lightPort = QLabel("")
        self.lightNote = QLabel("")
        self.lightNote.setObjectName("liveLabel")
        self.lightNote.setWordWrap(True)
        b.addWidget(self.lightNote)
        rule()
        b = section("Guide")
        b.addWidget(self.overlay)
        sv.addStretch(1)

        self.display = VisionDisplay(records=False)
        self.display.canvas.placeholder = "Opening the camera..."
        self.status = QLabel("")
        self.status.setObjectName("liveStatus")
        self.status.setContentsMargins(16, 6, 16, 7)

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        body.addWidget(self.display, 1)
        body.addWidget(side)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(header)
        lay.addLayout(body, 1)
        lay.addWidget(self.status)
        self._style()

        self.index.valueChanged.connect(self._reopen)
        self.exposure.valueChanged.connect(self._apply)
        self.gain.valueChanged.connect(self._apply)
        self.autoExp.toggled.connect(self._apply)
        self.exposure.valueChanged.connect(self._exp_to_slider)
        self.gain.valueChanged.connect(self._gain_to_slider)
        self.expSlider.valueChanged.connect(self._slider_to_exp)
        self.gainSlider.valueChanged.connect(self._slider_to_gain)
        self.overlay.currentIndexChanged.connect(self._draw_overlay)
        self.fitBtn.clicked.connect(self.display.canvas.fit)
        self.saveBtn.clicked.connect(self.save_image)
        self.lightSlider.valueChanged.connect(self.lightLevel.setValue)
        self.lightLevel.valueChanged.connect(self.lightSlider.setValue)
        self.lightLevel.valueChanged.connect(self._light_changed)
        self.lightSwitch.toggled.connect(self._light_switch)
        self._lightTimer = QTimer(self)
        self._lightTimer.setSingleShot(True)
        self._lightTimer.timeout.connect(self._send_light)
        self._show_light()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._poll)
        self._reopen()

    # ---- look --------------------------------------------------------------
    def _style(self):
        from vision_station.ui import theme
        c = theme.color
        self.setStyleSheet(("""
            QFrame#liveHeader { background: %(layer)s; border-bottom: 1px solid %(divider)s; }
            QFrame#liveSide { background: %(layer)s; border-left: 1px solid %(divider)s; }
            QFrame#liveRule { background: %(divider)s; border: 0; }
            QLabel#liveCaps { color: %(text_disabled)s; font-size: 8pt; font-weight: 700;
                              letter-spacing: 1.4px; }
            QLabel#liveTitle { font-size: 11pt; font-weight: 600; }
            QLabel#liveLabel { color: %(text_disabled)s; }
            QLabel#liveChip { background: %(control)s; border: 1px solid %(stroke)s;
                              border-radius: 12px; padding: 3px 10px; }
            QLabel#liveLightState { border-radius: 9px; padding: 1px 8px; font-weight: 700;
                                    font-size: 8pt; }
            QLabel#liveLightState[on="true"] { color: #f5b301; background: rgba(245,179,1,0.15);
                                               border: 1px solid rgba(245,179,1,0.45); }
            QLabel#liveLightState[on="false"] { color: %(text_disabled)s; border: 1px solid %(stroke)s; }
            QToolButton#liveIcon { background: %(control)s; border: 1px solid %(stroke)s;
                                   border-radius: 9px; }
            QToolButton#liveIcon:hover { background: %(control_hover)s; }
            QToolButton#liveIcon:checked { background: %(accent)s; border-color: %(accent)s; }
            QToolButton#liveIconPrimary { background: %(accent)s; border: 1px solid %(accent)s;
                                          border-radius: 9px; }
            QToolButton#liveIconPrimary:hover { background: %(accent_hover)s; }
            QLabel#liveStatus { background: %(layer)s; border-top: 1px solid %(divider)s; }
            QFrame#liveSide QSlider::groove:horizontal { height: 4px; border-radius: 2px;
                                                         background: %(stroke)s; margin: 0 2px; }
            QFrame#liveSide QSlider::sub-page:horizontal { height: 4px; border-radius: 2px;
                                                           background: %(accent)s; margin: 0 2px; }
            QFrame#liveSide QSlider::handle:horizontal { width: 10px; height: 10px; margin: -6px 0;
                                                         border-radius: 8px; background: #ffffff;
                                                         border: 3px solid %(accent)s; }
            QFrame#liveSide QSlider::handle:horizontal:disabled { border-color: %(stroke)s; }
            QFrame#liveSide QSlider::sub-page:horizontal:disabled { background: %(stroke)s; }
            QFrame#liveSide QSlider#lightSlider::sub-page:horizontal { background: #f5b301; }
            QFrame#liveSide QSlider#lightSlider::handle:horizontal { border-color: #f5b301; }
            QFrame#liveSide QAbstractSpinBox { min-height: 30px; color: %(text)s; }
            QFrame#liveSide QComboBox { min-height: 30px; }
        """) % {k: c(k) for k in ("layer", "divider", "text_disabled", "control", "stroke",
                                 "control_hover", "accent", "accent_hover", "text")})
        self.lightSlider.setObjectName("lightSlider")
        self.saveBtn.setIcon(icons_white("save"))

    # ---- sliders and their numbers -------------------------------------------
    def _exp_to_slider(self, ms):
        lo, hi = self.exposure.minimum(), self.exposure.maximum()
        if lo <= 0 or hi <= lo:
            return
        v = 1000.0 * math.log(max(lo, ms) / lo) / math.log(hi / lo)
        self.expSlider.blockSignals(True)
        self.expSlider.setValue(int(round(v)))
        self.expSlider.blockSignals(False)

    def _slider_to_exp(self, v):
        lo, hi = self.exposure.minimum(), self.exposure.maximum()
        self.exposure.setValue(lo * (hi / lo) ** (v / 1000.0))

    def _gain_to_slider(self, g):
        lo, hi = self.gain.minimum(), self.gain.maximum()
        if hi <= lo:
            return
        self.gainSlider.blockSignals(True)
        self.gainSlider.setValue(int(round(1000.0 * (g - lo) / (hi - lo))))
        self.gainSlider.blockSignals(False)

    def _slider_to_gain(self, v):
        lo, hi = self.gain.minimum(), self.gain.maximum()
        self.gain.setValue(lo + (hi - lo) * v / 1000.0)

    # ---- the light -----------------------------------------------------------
    def _light(self):
        st = getattr(self.parent(), "station", None)
        return getattr(st, "light", None)

    def _show_light(self):
        """The light's state and level as it is now; the controls greyed out
        when Vision Station does not control a light."""
        lt = self._light()
        on = lt is not None and lt.enabled
        for w in (self.lightSlider, self.lightLevel, self.lightSwitch):
            w.setEnabled(on)
        if not on:
            self.lightState.setText("")
            self.lightNote.setText("Not controlled by Vision Station - Settings > Light")
            return
        # switched by hand against the rule, is_on is None until the next
        # change: the switch showed Off and flipped itself back
        lit = (getattr(lt, "lit", None) if getattr(lt, "lit", None) is not None
               else lt.is_on) is True
        port = str(lt.cfg.get("port") or "")
        self.lightState.setText(("On" if lit else "Off") + ("  \u00b7  " + port if port else ""))
        self.lightNote.setText(lt.error or "")
        if self.lightSwitch.isChecked() != lit:
            # not blockSignals: the switch draws its knob from its own signal
            self._syncing = True
            try:
                self.lightSwitch.setChecked(lit)
            finally:
                self._syncing = False
        level = lt.sent_level if lt.sent_level is not None else lt.level()
        if not self.lightSlider.isSliderDown() and not self._lightTimer.isActive() \
                and not self.lightLevel.hasFocus():
            self.lightLevel.blockSignals(True)
            self.lightLevel.setValue(int(level))
            self.lightLevel.blockSignals(False)
            self.lightSlider.blockSignals(True)
            self.lightSlider.setValue(int(level))
            self.lightSlider.blockSignals(False)

    def _light_changed(self, _v):
        self._lightTimer.start(120)         # the light follows the slider as it moves

    def _send_light(self):
        lt = self._light()
        if lt is None or not lt.enabled:
            return
        if not lt.set_level(int(self.lightLevel.value())):
            self.lightNote.setText(lt.error or "the brightness was not sent")
        self._show_light()

    def _light_switch(self, on):
        lt = self._light()
        if lt is None or getattr(self, "_syncing", False):
            return
        try:
            lt.test(on)
        except Exception as e:
            self.lightNote.setText(str(e))
        self._show_light()

    # ---- camera ------------------------------------------------------------
    def _open_settings(self):
        qb = self.parent()
        if qb is not None and hasattr(qb, "show_settings"):
            dlg = qb.show_settings("camera")
            dlg.cameraPage.slot.setValue(self.index.value())

    def _key(self, name):
        return "camera%d/%s" % (self.index.value(), name)

    def _reopen(self):
        self.timer.stop()
        self._release()
        self._last_seq, self._frame, self._fitted_size = -1, None, None
        self.display.canvas.set_image(None)
        self.camName.setText("")
        self.status.setText("Opening camera %d..." % self.index.value())
        try:
            self.cam = self._open_camera(self.index.value())
        except Exception as e:
            self.cam = None
            self.status.setText("The camera would not open: %s" % e)
            return
        self._settings_loaded = False
        self.timer.start(self.POLL_MS)

    def _release(self):
        if self.cam is not None:
            try:
                self.cam.stop()
            except Exception:
                pass
        self.cam = None

    def _load_settings(self):
        """Once the camera is up: show the settings it is running with, its
        limits, and the gain unit this model actually uses."""
        cam = self.cam
        s = cam.settings
        pc = getattr(cam, "_pylon_cam", None)
        widgets = (self.exposure, self.gain, self.autoExp, self.expSlider, self.gainSlider)
        for w in widgets:
            w.blockSignals(True)
        try:
            if pc is not None:
                lo, hi = pc.exposure_range_us()
                if lo is not None:
                    self.exposure.setRange(max(0.01, lo / 1000.0), min(hi / 1000.0, 10000.0))
                unit, glo, ghi = pc.gain_unit()
                if unit is not None:
                    self.gain.setRange(float(glo), float(ghi))
                    self.gain.setDecimals(0 if unit == "raw" else 1)
                    self.gainLabel.setText("Gain (%s)" % unit)
            self.exposure.setValue(s.exposure_ms)
            self.gain.setValue(s.gain_db)
            self._exp_to_slider(s.exposure_ms)
            self._gain_to_slider(s.gain_db)
            self.autoExp.setChecked(bool(s.auto_exposure))
        finally:
            for w in widgets:
                w.blockSignals(False)
        settable = cam.backend == "pylon"
        for w in widgets:
            w.setEnabled(settable)
        if not settable:
            self.exposure.setToolTip("An OpenCV device: exposure cannot be set from here")
        self.exposure.setEnabled(settable and not self.autoExp.isChecked())
        self.expSlider.setEnabled(settable and not self.autoExp.isChecked())
        info = cam.info or {}
        self.camName.setText("%s   %s" % (info.get("model", "") or "Camera %d" % self.index.value(),
                                          ("serial %s" % info["serial"]) if info.get("serial")
                                          else ""))
        self._settings_loaded = True

    def _apply_angle(self, value):
        if self.cam is None:
            return
        from vision_station.ui.settings_dialog import load_camera_settings, save_camera_settings
        angle = round((value / 10) % 360, 1)
        current = self.cam.settings.copy()
        current.rotation = angle
        self.cam.update_settings(current)
        if self._qs is not None:
            saved = load_camera_settings(self._qs, self.index.value()) or current
            saved.rotation = angle
            save_camera_settings(self._qs, self.index.value(), saved)
        self.angleChanged.emit(self.index.value(), value / 10)

    def _apply(self):
        if self.cam is None or getattr(self.cam, "backend", None) != "pylon":
            return
        s = self.cam.settings.copy()
        s.auto_exposure = self.autoExp.isChecked()
        s.exposure_ms = float(self.exposure.value())
        s.gain_db = float(self.gain.value())
        s.auto_gain = False
        self.exposure.setEnabled(not s.auto_exposure)
        self.expSlider.setEnabled(not s.auto_exposure)
        self.cam.update_settings(s)
        if self._qs is not None:
            self._qs.setValue(self._key("exposure_ms"), s.exposure_ms)
            self._qs.setValue(self._key("gain"), s.gain_db)
            self._qs.setValue(self._key("auto_exposure"), s.auto_exposure)

    # ---- frames ------------------------------------------------------------
    def _poll(self):
        cam = self.cam
        if cam is None:
            return
        if cam.backend is None:
            if not cam.is_alive():
                self.timer.stop()
                self.display.canvas.placeholder = "No picture"
                self.display.canvas.viewport().update()
                self.status.setText(cam.last_error or "The camera did not start.")
            return
        if not cam.is_alive():
            # stopped after it ran (unplugged): the last frame stayed up as
            # if live, with nothing said
            self.timer.stop()
            self.status.setText(cam.last_error or "The camera stopped.")
            return
        if not self._settings_loaded:
            # A camera pulled out raises here: left running, the timer
            # retried every 60 ms and logged the same error hundreds of times.
            try:
                self._load_settings()
            except Exception as e:
                self.timer.stop()
                self._release()
                self.display.canvas.placeholder = "No picture"
                self.display.canvas.viewport().update()
                self.status.setText("The camera stopped answering: %s" % e)
                return
        seq = getattr(cam.thread, "_seq", None) if hasattr(cam, "thread") else None
        if seq is not None and seq == self._last_seq:
            return
        self._last_seq = seq
        self._fps_n += 1
        now = time.time()
        if now - self._fps_t >= 1.0:
            self._fps = self._fps_n / (now - self._fps_t)
            self._fps_t, self._fps_n = now, 0
        if self.pauseBtn.isChecked():
            return
        f = cam.get_frame()
        if f is None:
            return
        self._frame = f
        canvas = self.display.canvas
        canvas.set_image(f, keep_view=True)
        h, w = f.shape[:2]
        if self._fitted_size != (w, h):
            self._fitted_size = (w, h)
            canvas.fit()
            self._draw_overlay()
        mean, sat = brightness(f)
        self.fpsChip.setText("\u25cf  %.1f fps" % self._fps)
        if self._fps_n == 0:
            self._show_light()               # once a second: the light's state and level
        msg = ("%.1f frames/s     brightness %.0f / 255     burnt out %.2f %%     "
               "sharpness %.0f     %d x %d" % (self._fps, mean, sat, focus_score(f), w, h))
        if mean < 40:
            msg += "   - dark: lengthen the exposure or add light"
        elif sat > 2.0:
            msg += "   - parts are burnt out: shorten the exposure"
        if cam.last_error:
            msg += "   (last camera message: %s)" % cam.last_error
        self.status.setText(msg)

    # ---- positioning guides ------------------------------------------------
    def _draw_overlay(self):
        sc = self.display.canvas.sc
        for it in self._overlay_items:
            sc.removeItem(it)
        self._overlay_items = []
        if self._fitted_size is None:
            return
        w, h = self._fitted_size
        kind = self.overlay.currentIndex()
        lines = []
        if kind == 1:
            lines = [(w / 2, 0, w / 2, h), (0, h / 2, w, h / 2)]
        elif kind == 2:
            lines = [(w * i / 3, 0, w * i / 3, h) for i in (1, 2)] + \
                    [(0, h * i / 3, w, h * i / 3) for i in (1, 2)]
        elif kind == 3:
            lines = [(w * i / 10, 0, w * i / 10, h) for i in range(1, 10)] + \
                    [(0, h * i / 10, w, h * i / 10) for i in range(1, 10)]
        pen = QPen(QColor(0, 230, 255, 200))
        pen.setCosmetic(True)                 # 1.5 screen pixels at any zoom
        pen.setWidthF(1.5)
        for x1, y1, x2, y2 in lines:
            it = sc.addLine(QLineF(x1, y1, x2, y2), pen)
            it.setZValue(50)
            self._overlay_items.append(it)
        if kind == 1:                         # a small ring marks the exact centre
            r = min(w, h) * 0.03
            it = sc.addEllipse(w / 2 - r, h / 2 - r, 2 * r, 2 * r, pen)
            it.setZValue(50)
            self._overlay_items.append(it)

    # ---- saving ------------------------------------------------------------
    def save_image(self, path=None):
        if self._frame is None:
            return None
        # The button's clicked signal passes its checked state: False arrived
        # here as the path, and saving raised TypeError inside imwrite.
        if not isinstance(path, str) or not path:
            name = time.strftime("camera_%Y%m%d_%H%M%S.png")
            path, _ = QFileDialog.getSaveFileName(self, "Save camera image", name,
                                                  "PNG (*.png);;JPEG (*.jpg)")
            if not path:
                return None
        from vision_station.core import imio
        # the light level it was taken at goes into the file: used as a
        # job's reference, the job takes its pictures at that level
        info = imio.light_info()
        ok = imio.imwrite(path, self._frame, info=info)
        self.status.setText(("Saved %s (light level %d)" % (path, info["light_level"]))
                            if ok and info else ("Saved %s" % path) if ok else
                            "Could not save %s" % path)
        return path

    def closeEvent(self, e):
        self.timer.stop()
        self._release()
        super().closeEvent(e)


def icons_white(name):
    from vision_station.ui import icons
    ic = icons.icon(name, ink="#ffffff")
    return ic


def theme_ink():
    from vision_station.ui import theme
    return theme.color("text")


def _white(icon):
    """The icon drawn white (on the blue Save button)."""
    from PySide6.QtGui import QIcon, QPainter, QPixmap
    pm = icon.pixmap(QSize(20, 20))
    if pm.isNull():
        return icon
    out = QPixmap(pm.size())
    out.fill(Qt.transparent)
    p = QPainter(out)
    p.drawPixmap(0, 0, pm)
    p.setCompositionMode(QPainter.CompositionMode_SourceIn)
    p.fillRect(out.rect(), QColor("white"))
    p.end()
    return QIcon(out)


def saved_settings(qs, index):
    """The settings saved for this camera -- its address and every parameter
    from Settings > Camera, with the exposure and gain last chosen here -- as
    a CameraSettings, or None if nothing was ever saved."""
    from vision_station.ui.settings_dialog import load_camera_settings
    return load_camera_settings(qs, index)
