"""Settings: every setting of the application in one window, laid out as
macOS System Settings -- a sidebar of panes, each pane grouped sections of
rows with the control on the right.

    General          appearance, Advanced mode, running jobs in parallel
    Camera           the camera's address and every parameter -- exposure,
                     gain, white balance, rotation, mirroring, pixel format,
                     gamma, black level, trigger, frame rate, sensor region,
                     GigE network -- with ranges read from the camera
    Results          where each part's picture is saved, and what an exported
                     job file does with its results
    XML              one XML file per scanned board (serial number, PASS/FAIL)
                     in a pickup folder and an archive kept three months
    Line connection  the TCP/IP interface a PLC or robot uses
    Security         Operator Mode and the supervisor password

Camera and result-picture settings belong to the PC (QSettings); the line
connection and exported-job output belong to the application and are saved
with it. How it all looks is in ui_design.py.
"""
import json
import os

from PySide6.QtCore import QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QApplication, QSlider, QComboBox, QDialog, QRadioButton, QDoubleSpinBox, QFileDialog, QGridLayout,
                               QHBoxLayout, QInputDialog, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QMenu, QMessageBox, QPlainTextEdit, QPushButton, QScrollArea, QSpinBox, QStackedWidget,
                               QVBoxLayout, QWidget)

from vision_station.hardware import camera as camera_mod
from vision_station.ui import icons
from vision_station.ui import theme
from vision_station.ui import design as ui_design
from vision_station.hardware.camera import CameraSettings
from vision_station.ui.design import FormGroup, make_switch, page_header

from vision_station.core import annotate as _look

RESULT_DEFAULTS = {"folder": "", "which": "all", "annotated": True, "original": False,
                   # a good part saved clean only; a rejected one marked and clean
                   "clean_good": True,
                   # Save with markings (below the colours): which results
                   # also get a marked picture beside the clean one
                   "marked_good": False, "marked_ng": True,
                   # AVIF q55: a 20 MP picture in 0.9 MB (24 MB as PNG)
                   "format": "avif", "quality": 55, "format_v": 2,
                   "per_day": True, "labels": True,
                   "banner": True, "ok_colour": _look.DEFAULT_OK,
                   "ng_colour": _look.DEFAULT_NG, "line_scale": 1.0,
                   # the Run View labels good checks too, however many there are
                   "ok_tags": False}
LINE_SCALE_NAMES = {0.5: "Thin", 1.0: "Standard", 1.5: "Thick", 2.0: "Extra thick", 3.0: "Heavy"}


# ---------------------------------------------------------------- storage
def load_camera_settings(qs, index=0):
    """The camera settings saved for camera `index`, or None when nothing has
    been saved. Exposure, gain and auto exposure may also have been changed
    in Live Camera since, which writes only those three keys -- they win."""
    if qs is None:
        return None
    raw = qs.value("camera%d/settings" % index)
    has_legacy = qs.value("camera%d/exposure_ms" % index) is not None
    if raw is None and not has_legacy:
        return None
    s = CameraSettings()
    if raw:
        try:
            s = CameraSettings.from_dict(json.loads(str(raw)))
        except (TypeError, ValueError):
            pass
    if has_legacy:
        try:
            s.exposure_ms = float(qs.value("camera%d/exposure_ms" % index))
            s.gain_db = float(qs.value("camera%d/gain" % index, s.gain_db))
            s.auto_exposure = str(qs.value("camera%d/auto_exposure" % index,
                                           "false")).lower() == "true"
        except (TypeError, ValueError):
            pass
    return s


def save_camera_settings(qs, index, s):
    qs.setValue("camera%d/settings" % index, json.dumps(s.to_dict()))
    qs.setValue("camera%d/exposure_ms" % index, float(s.exposure_ms))
    qs.setValue("camera%d/gain" % index, float(s.gain_db))
    qs.setValue("camera%d/auto_exposure" % index, bool(s.auto_exposure))
    qs.sync()


def load_result_settings(qs):
    out = dict(RESULT_DEFAULTS)
    if qs is None:
        return out
    raw = qs.value("results/saving")
    if raw:
        saved = {}
        try:
            saved = dict(json.loads(str(raw)))
        except (TypeError, ValueError):
            pass
        out.update(saved)
        if int(saved.get("format_v") or 0) < 2:
            # saved before AVIF: PNG (24 MB a picture) / JPEG 97 (6 MB) made
            # the results folder grow by gigabytes a day -- once, to AVIF
            out.update(format="avif", quality=55, format_v=2)
    return out


def save_result_settings(qs, d):
    qs.setValue("results/saving", json.dumps(d))
    qs.sync()


# ---------------------------------------------------------------- small helpers
def _dspin(lo, hi, dec=2, step=1.0, suffix="", width=130):
    w = QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(dec)
    w.setSingleStep(step)
    w.setKeyboardTracking(False)
    if suffix:
        w.setSuffix(suffix)
    w.setFixedWidth(width)
    return w


def _ispin(lo, hi, step=1, suffix="", width=130):
    w = QSpinBox()
    w.setRange(lo, hi)
    w.setSingleStep(step)
    w.setKeyboardTracking(False)
    if suffix:
        w.setSuffix(suffix)
    w.setFixedWidth(width)
    return w


def _combo(items, width=240):
    c = QComboBox()
    for text, data in items:
        c.addItem(text, data)
    c.setFixedWidth(width)
    return c


def _row(*widgets):
    h = QHBoxLayout()
    h.setSpacing(8)
    for w in widgets:
        h.addWidget(w)
    return h


class Page(QScrollArea):
    """One pane: a title with Restore defaults beside it, then grouped
    sections, scrolling when tall.

    A page restores its defaults in restore_defaults(); KEEPS names what it
    leaves alone (where the camera, light and folders are), APPLIES_NOW says
    whether the change takes effect at once rather than on Apply / Done."""
    KEEPS = ""
    APPLIES_NOW = False

    def __init__(self, title, subtitle=""):
        super().__init__()
        self.setWidgetResizable(True)
        self.setFrameShape(QScrollArea.NoFrame)
        # a settings page reads top to bottom: it never scrolls sideways
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.title = title
        body = QWidget()
        body.setObjectName("prefContent")
        self.lay = QVBoxLayout(body)
        self.lay.setContentsMargins(28, 22, 28, 24)
        self.lay.setSpacing(4)
        head = QHBoxLayout()
        head.setSpacing(12)
        head.addWidget(page_header(title, subtitle), 1)
        self.restoreBtn = QPushButton("Restore defaults")
        self.restoreBtn.setObjectName("restoreDefaults")
        self.restoreBtn.setAutoDefault(False)
        self.restoreBtn.setToolTip("Put this page's settings back as they were when installed")
        self.restoreBtn.clicked.connect(self.ask_restore)
        head.addWidget(self.restoreBtn, 0, Qt.AlignTop)
        self.lay.addLayout(head)
        self._end = None
        self.setWidget(body)

    def ask_restore(self):
        """Restore defaults, after asking. False when the user said no."""
        text = "Restore the %s settings to their defaults?" % self.title
        if self.KEEPS:
            text += "\n\nKept as they are: %s." % self.KEEPS
        text += ("\n\nThis takes effect at once." if self.APPLIES_NOW else
                 "\n\nNothing is saved until Apply or Done - Cancel keeps the "
                 "current settings.")
        if QMessageBox.question(self, "Restore defaults", text,
                                QMessageBox.Yes | QMessageBox.No,
                                QMessageBox.No) != QMessageBox.Yes:
            return False
        return self.restore_defaults() is not False

    def restore_defaults(self):
        raise NotImplementedError

    def add(self, group):
        self.lay.addWidget(group.widget if isinstance(group, FormGroup) else group)
        return group

    def finish(self):
        self.lay.addStretch(1)


# ---------------------------------------------------------------- General
class GeneralPage(Page):
    def __init__(self, dialog):
        super().__init__("General", "How the application looks and works on this PC.")
        self.dlg = dialog
        qb = dialog.qb
        g = self.add(FormGroup("Appearance"))
        self.appearance = _combo([("Automatic (follow Windows)", "system"), ("Light", "light"),
                                  ("Dark", "dark")], 220)
        cur = str(dialog.qs.value("theme", "system") or "system") if dialog.qs is not None else "system"
        self.appearance.setCurrentIndex(max(0, self.appearance.findData(cur)))
        g.add_row("Appearance", self.appearance)
        self.appearance.currentIndexChanged.connect(self._theme)
        qb = dialog.qb
        self.glass = make_switch(bool(qb.glass_on()) if qb is not None and
                                 hasattr(qb, "glass_on") else False)
        g.add_row("Frosted glass", self.glass,
                  help="Windows 11's frosted glass: what is behind the window shows through, "
                       "blurred live by Windows, as in its own Settings and Start menu. "
                       "Picture views stay solid.")
        self.glass.toggled.connect(self._glass)

        g = self.add(FormGroup("Working", footer="Advanced mode shows the engineering view: "
                                                 "menu bar, Toolbox, every tool and setting, "
                                                 "terminals and document tabs."))
        self.advanced = make_switch(bool(getattr(qb, "advanced", False)))
        g.add_row("Advanced mode", self.advanced, help="For people who build inspections")
        self.advanced.toggled.connect(lambda on: qb is not None and qb.set_advanced(on))
        self.parallel = make_switch(bool(qb is not None and qb.aParallel.isChecked()))
        g.add_row("Run inspections in parallel", self.parallel,
                  help="Overlaps a cycle's inspections on a PC with many cores")
        self.parallel.toggled.connect(lambda on: qb is not None and qb.aParallel.setChecked(on))

        # advanced training (core/advanced.py): new jobs train their own AI
        # model on their first Run
        from vision_station.core import advanced as adv
        possible, why = adv.can_train()
        g = self.add(FormGroup("AI training", footer=(
            "Adds Model teaching run to Run's dropdown (Normal run stays the default): more "
            "pictures of the good part are taken, added to every check's good pictures, and "
            "a detector learns the parts and text the job checks. It then confirms those "
            "checks on every run. Training: %s." % (why if possible else "not possible on "
                                                     "this PC - " + why))))
        on = bool(qb is not None and hasattr(qb, "advanced_training_on")
                  and qb.advanced_training_on())
        self.useAdvanced = make_switch(on)
        self.useAdvanced.setObjectName("useAdvancedTraining")
        g.add_row("Use advanced model for training", self.useAdvanced,
                  help="Run gets a Model teaching run, besides Normal run")
        # 12-17: the AI reference image also sets the job's levels and colour
        # (core/picture_colour.py); a job's Picture settings change them
        self.vivid = make_switch(bool(qb is not None and hasattr(qb, "vivid_pictures")
                                      and qb.vivid_pictures()))
        self.vivid.setObjectName("vividPictures")
        g.add_row("Clearer AI reference pictures", self.vivid,
                  help="The AI reference image stretches the picture's levels and lifts its "
                       "colour; every run of that job gets the same. Each job's Picture "
                       "settings can change it.")
        self.vivid.toggled.connect(
            lambda v: dialog.qs is not None and dialog.qs.setValue("vivid_pictures", bool(v)))
        self.useAdvanced.toggled.connect(
            lambda v: qb is not None and hasattr(qb, "set_advanced_training")
            and qb.set_advanced_training(v))
        # not possible here: it can be switched off, never on
        self.useAdvanced.setEnabled(possible or on)
        self.modelSize = _combo([("Small - fastest", "small"),
                                 ("Medium", "medium"),
                                 ("Large", "large"),
                                 ("Extra large - slowest", "xlarge")],
                                280)
        self.modelSize.setObjectName("advancedModelSize")
        cur = qb.advanced_model_size() if qb is not None and hasattr(qb, "advanced_model_size")             else "small"
        self.modelSize.setCurrentIndex(max(0, self.modelSize.findData(cur)))
        g.add_row("AI model size", self.modelSize,
                  help="Bigger learns more but trains 2-4x longer and runs slower")
        self.modelSize.currentIndexChanged.connect(
            lambda _i: qb is not None and hasattr(qb, "set_advanced_model_size")
            and qb.set_advanced_model_size(self.modelSize.currentData()))
        self.modelSize.setEnabled(possible)

        g = self.add(FormGroup("Installation"))
        check = QPushButton("Check installation...")
        check.clicked.connect(lambda: qb is not None and qb.check_installation())
        g.add_row("Everything the application needs", check,
                  help="Camera driver, text reader, AI runtime and models, the graphics card")
        # what this PC is, and what was chosen for it (core/system_profile.py)
        try:
            from vision_station.core import system_profile
            prof, plan = system_profile.current()
            pc = QLabel(system_profile.describe(prof, plan))
        except Exception as e:
            pc = QLabel("This PC could not be looked at: %s" % e)
        pc.setObjectName("rowHelp")
        pc.setWordWrap(True)
        pc.setTextInteractionFlags(Qt.TextSelectableByMouse)
        g.add_widget(pc)
        if qb is None:
            for w in (self.advanced, self.parallel, check, self.useAdvanced,
                      self.modelSize):
                w.setEnabled(False)
        self.finish()

    APPLIES_NOW = True

    def restore_defaults(self):
        self.appearance.setCurrentIndex(self.appearance.findData("system"))
        self.advanced.setChecked(False)
        self.parallel.setChecked(False)
        self.useAdvanced.setChecked(False)
        self.modelSize.setCurrentIndex(self.modelSize.findData("small"))

    def _glass(self, on):
        qb = self.dlg.qb
        if qb is not None and hasattr(qb, "set_glass"):
            qb.set_glass(on)
        elif self.dlg.qs is not None:
            self.dlg.qs.setValue("glass", bool(on))

    def _theme(self):
        key = self.appearance.currentData()
        qb = self.dlg.qb
        if qb is not None and hasattr(qb, "set_theme"):
            qb.set_theme(key)
        elif self.dlg.qs is not None:
            self.dlg.qs.setValue("theme", key)


# ---------------------------------------------------------------- Camera
class CameraPage(Page):
    """Every camera setting, for one camera number."""

    def __init__(self, dialog):
        super().__init__("Camera", "The application opens and sets up the camera itself - "
                                   "Pylon Viewer is not needed, and must be closed.")
        self.dlg = dialog
        self.handle = None              # a shared-camera handle while connected
        self.desc = None

        # ---- connection -----------------------------------------------
        g = self.add(FormGroup("Connection", footer="An IP address reaches the camera directly, "
                                                    "even where automatic discovery does not."))
        self.slot = _ispin(0, 7, width=80)
        self.slot.setToolTip("The camera number inspections use. One camera: leave it at 0.")
        g.add_row("Camera number", self.slot, help="Used by every inspection set to 'camera'")
        self.address = QLineEdit()
        self.address.setPlaceholderText("e.g. 192.168.3.6")
        self.address.setFixedWidth(200)
        self.findBtn = QPushButton("Find...")
        self.findBtn.setToolTip("List the Basler cameras this PC can discover")
        g.add_row("IP address or serial number", _row(self.address, self.findBtn),
                  help="Empty: the first camera found")
        self.connectBtn = QPushButton("Connect")
        self.connectBtn.setToolTip("Open the camera with these settings and read its ranges "
                                   "and current values")
        self.liveBtn = QPushButton("Live View...")
        self.state = QLabel("Not connected")
        self.state.setObjectName("statusLine")
        self.state.setWordWrap(True)
        self.state.setTextInteractionFlags(Qt.TextSelectableByMouse)
        st = QHBoxLayout()
        st.addWidget(self.state, 1)
        st.addWidget(self.connectBtn)
        st.addWidget(self.liveBtn)
        g.add_widget(st)
        # The packaged program without its Windows Firewall rule opens a GigE
        # camera but never receives a picture (hardware/firewall.py)
        self.fwNote = QLabel()
        self.fwNote.setObjectName("rowHelp")
        self.fwNote.setWordWrap(True)
        self.fwBtn = QPushButton("Allow through Windows Firewall...")
        self.fwBtn.setToolTip("Adds a firewall rule for this program, once. Windows asks "
                              "for an administrator.")
        self.fwBtn.clicked.connect(self.allow_firewall)
        fw = QHBoxLayout()
        fw.addWidget(self.fwNote, 1)
        fw.addWidget(self.fwBtn)
        self._fwRow = QWidget()
        self._fwRow.setLayout(fw)
        self._fwRow.setVisible(False)
        g.add_widget(self._fwRow)
        # What the camera comes back with after a power cycle. A stored mask
        # or address that does not fit the network (the acA5472-5gc had
        # 255.255.0.0 against the PC's /24) leaves it unreachable after every
        # restart, until a temporary IP is set by hand in IP Configurator.
        self.ipInfo = QLabel("Connect to see the address the camera keeps after a restart")
        self.ipInfo.setObjectName("rowHelp")
        self.ipInfo.setWordWrap(True)
        self.keepIpBtn = QPushButton("Keep this address after restart")
        self.keepIpBtn.setToolTip("Store the camera's current IP address and mask in the "
                                  "camera, so it is reachable after a power cycle without "
                                  "setting a temporary IP")
        self.keepIpBtn.setEnabled(False)
        self.keepIpBtn.clicked.connect(self.keep_ip)
        g.add_row("After a restart", self.keepIpBtn)
        g.add_widget(self.ipInfo)

        # ---- picture --------------------------------------------------
        g = self.add(FormGroup("Picture"))
        self.exposure = _dspin(0.01, 10000.0, 3, 1.0, " ms")
        self.autoExp = make_switch()
        g.add_row("Exposure", _row(self.exposure, QLabel("Auto"), self.autoExp),
                  help="Longer is brighter; a moving part blurs when it is too long")
        self.gain = _dspin(0.0, 5000.0, 1, 1.0)
        self.gainUnit = QLabel("")
        self.gainUnit.setObjectName("rowHelp")
        self.autoGain = make_switch()
        g.add_row("Gain", _row(self.gainUnit, self.gain, QLabel("Auto"), self.autoGain),
                  help="Electronic brightening - adds noise; prefer exposure or light")
        self.autoWB = make_switch()
        self.resetColour = QPushButton("Reset camera color")
        self.resetColour.setAutoDefault(False)
        self.resetColour.clicked.connect(self._reset_colour)
        g.add_row("Green or pink picture", self.resetColour,
                  help="Put a white card under the camera. Reset measures and saves the color correction.")
        self.colourStatus = QLabel()
        self.colourStatus.setObjectName("statusLine")
        self.colourStatus.setWordWrap(True)
        self.colourStatus.hide()
        g.add_widget(self.colourStatus)
        self.wbOnce = QPushButton("Balance on white")
        self.wbOnce.setToolTip(
            "With the light on: the whitest things in view (a label, silkscreen, metal) are "
            "made white, and the colour gains are kept below. Not the camera's own balance, "
            "which made a green board's pictures pink.")
        g.add_row("White balance", _row(self.wbOnce, QLabel("Auto"), self.autoWB),
                  help="Keep Auto off: the gains below are set every time the camera opens")
        # the colour gains themselves, kept and set at every start: a pink or
        # green picture is put right here, by hand or with Balance on white
        self.wbRed = _dspin(0.0, 15.99, 2, 0.05)
        self.wbRed.setSpecialValueText("Camera's own")
        self.wbBlue = _dspin(0.0, 15.99, 2, 0.05)
        self.wbBlue.setSpecialValueText("Camera's own")
        self.wbReset = QPushButton("Clear gains")
        self.wbReset.setToolTip("Back to the camera's own colour gains (Camera's own)")
        self.wbReset.clicked.connect(lambda: (self.wbRed.setValue(0), self.wbBlue.setValue(0)))
        g.add_row("Red gain", self.wbRed,
                  help="Pictures too pink: lower red and blue. Too green: raise them. Green "
                       "stays at 1.")
        g.add_row("Blue gain", _row(self.wbBlue, self.wbReset))
        self.rotation = _dspin(-180, 180, 1, 0.1, "\u00b0")
        g.add_row("Camera angle", self.rotation,
                  help="Positive turns clockwise. After changing the angle, capture a new "
                       "reference and check existing region positions.")
        self.revX = make_switch()
        g.add_row("Mirror left-right", self.revX)
        self.revY = make_switch()
        g.add_row("Mirror top-bottom", self.revY)

        g = self.add(FormGroup("Image quality"))
        self.pixfmt = _combo([("Automatic", "auto")], 240)
        g.add_row("Pixel format", self.pixfmt, help="Automatic: Bayer 8-bit on a colour camera - "
                                                    "full detail at full speed")
        self.gamma = _dspin(0.0, 4.0, 2, 0.05)
        self.gamma.setSpecialValueText("Camera's own")
        self.gamma.setToolTip("1.00 = off (linear, best for measuring)")
        g.add_row("Gamma", self.gamma)
        self.black = _dspin(-1.0, 4095.0, 0, 1.0)
        self.black.setSpecialValueText("Camera's own")
        g.add_row("Black level", self.black)

        # ---- acquisition ---------------------------------------------
        g = self.add(FormGroup("Acquisition"))
        self.trigger = _combo([("Free run (continuous)", "free"),
                               ("External trigger (input line)", "hardware")], 240)
        g.add_row("Trigger", self.trigger, help="With a trigger, each part's picture is the "
                                                "next frame - a shorter cycle")
        self.trigSource = QComboBox()
        self.trigSource.setEditable(True)
        self.trigSource.setFixedWidth(160)
        g.add_row("Trigger input", self.trigSource)
        self.trigEdge = QComboBox()
        self.trigEdge.setFixedWidth(160)
        g.add_row("Trigger edge", self.trigEdge)
        self.trigDelay = _dspin(0.0, 1000000.0, 0, 100.0, " µs")
        g.add_row("Trigger delay", self.trigDelay)
        self.rate = _dspin(0.0, 1000.0, 2, 1.0, " fps")
        self.rate.setSpecialValueText("Maximum")
        g.add_row("Frame rate limit", self.rate)

        # ---- sensor region -------------------------------------------
        g = self.add(FormGroup("Sensor region", footer="A smaller region transfers faster. "
                                                       "The picture is never scaled down."))
        self.roiMode = _combo([("As the camera has it", "keep"), ("Whole sensor", "full"),
                               ("Custom region", "custom")], 220)
        self.roiMode.setToolTip("Inspections' reference pictures and boxes are at the size the "
                                "camera delivers - change this only when setting up a new one")
        g.add_row("Region", self.roiMode)
        self.roiX, self.roiY = _ispin(0, 20000, width=96), _ispin(0, 20000, width=96)
        self.roiW, self.roiH = _ispin(0, 20000, width=96), _ispin(0, 20000, width=96)
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        for i, (lab, w) in enumerate((("Left", self.roiX), ("Top", self.roiY),
                                      ("Width", self.roiW), ("Height", self.roiH))):
            l = QLabel(lab)
            l.setObjectName("rowHelp")
            grid.addWidget(l, 0, i)
            grid.addWidget(w, 1, i)
        grid.setColumnStretch(4, 1)
        g.add_widget(grid)

        # ---- network ---------------------------------------------------
        g = self.add(FormGroup("Network (GigE cameras)"))
        self.packet = _ispin(0, 16404, 4)
        self.packet.setSpecialValueText("Camera's own")
        g.add_row("Packet size", self.packet,
                  help="9000 with jumbo frames on the network card - fewer lost frames")
        self.ipd = _ispin(0, 1000000, 100)
        g.add_row("Inter-packet delay", self.ipd,
                  help="Raise it when frames arrive incomplete, especially with several cameras")
        self.heartbeat = _ispin(0, 60000, 500, " ms")
        self.heartbeat.setSpecialValueText("Camera's own")
        g.add_row("Heartbeat timeout", self.heartbeat,
                  help="How soon the camera frees itself after a program ends abruptly")
        self.finish()

        self.slot.valueChanged.connect(lambda _v: self.load(self.slot.value()))
        self.findBtn.clicked.connect(self.find_cameras)
        self.connectBtn.clicked.connect(lambda: self.connect_camera())
        self.liveBtn.clicked.connect(self._live)
        self.wbOnce.clicked.connect(self._balance_once)
        self.roiMode.currentIndexChanged.connect(lambda _i: self._sync_enabled())
        self.trigger.currentIndexChanged.connect(lambda _i: self._sync_enabled())
        self.autoExp.toggled.connect(lambda _b: self._sync_enabled())
        self.autoGain.toggled.connect(lambda _b: self._sync_enabled())
        self._poll = QTimer(self)
        self._poll.timeout.connect(self._check_connected)

    # ---- values <-> widgets ----------------------------------------
    def load(self, index):
        s = load_camera_settings(self.dlg.qs, index) or CameraSettings()
        self.colourStatus.hide()
        self.show_settings(s)
        self.desc = None
        self._release()
        self._say("Not connected - press Connect to read the camera's ranges and current values")
        try:
            self.check_firewall()
        except Exception as e:                   # never stop the settings opening
            print("[settings] firewall check: %s" % e)

    def _say(self, text, tone=None):
        self.state.setText(text)
        theme.set_tone(self.state, tone or "idle")

    KEEPS = "the camera number and its IP address or serial number"

    def restore_defaults(self):
        s = CameraSettings()
        s.address = self.address.text().strip()
        self.show_settings(s)
        self._say("Defaults shown - Apply or Done sends them to the camera")

    def check_firewall(self):
        """Show the firewall row when this program needs its rule."""
        from vision_station.hardware import firewall
        need = firewall.should_offer()
        if need:
            self.fwNote.setText(firewall.EXPLANATION)
        self._fwRow.setVisible(bool(need))
        return need

    def allow_firewall(self):
        from vision_station.hardware import firewall
        self._say("Waiting for Windows to allow this program...")
        if firewall.allow():
            self._fwRow.setVisible(False)
            self._say("Allowed. Pictures from the camera now reach this program - "
                      "press Connect.", "pass")
            return True
        self._say("The firewall rule was not added - the administrator prompt was "
                  "declined, or this account may not change the firewall. Ask IT to allow "
                  "%s for inbound connections." % firewall.program(), "warn")
        return False

    def show_settings(self, s):
        self.address.setText(s.address or "")
        self.exposure.setValue(float(s.exposure_ms))
        self.autoExp.setChecked(bool(s.auto_exposure))
        self.gain.setValue(float(s.gain_db))
        self.autoGain.setChecked(bool(s.auto_gain))
        self.autoWB.setChecked(bool(s.auto_white_balance))
        self.wbRed.setValue(float(getattr(s, "balance_red", 0) or 0))
        self.wbBlue.setValue(float(getattr(s, "balance_blue", 0) or 0))
        # not on the page: set by the AI reference image for a coloured light,
        # and kept unless automatic white balance is switched on here
        self._neutral = bool(getattr(s, "neutral_balance", False))
        angle = float(s.rotation or 0) % 360
        self.rotation.setValue(angle - 360 if angle > 180 else angle)
        self._set_combo(self.pixfmt, [], s.pixel_format or "auto")
        self.gamma.setValue(0.0 if s.gamma in (None, "") else float(s.gamma))
        self.black.setValue(-1.0 if s.black_level in (None, "") else float(s.black_level))
        self.revX.setChecked(bool(s.reverse_x))
        self.revY.setChecked(bool(s.reverse_y))
        self.trigger.setCurrentIndex(max(0, self.trigger.findData(s.trigger or "free")))
        self._set_combo(self.trigSource, ["Line1", "Line2", "Line3"], s.trigger_source or "Line1")
        self._set_combo(self.trigEdge, ["RisingEdge", "FallingEdge"], s.trigger_edge or "RisingEdge")
        self.trigDelay.setValue(float(s.trigger_delay_us or 0))
        self.rate.setValue(float(s.frame_rate or 0))
        mode = "keep" if not s.roi else ("full" if s.roi == "full" else "custom")
        self.roiMode.setCurrentIndex(self.roiMode.findData(mode))
        if mode == "custom":
            for w, v in zip((self.roiX, self.roiY, self.roiW, self.roiH), s.roi):
                w.setValue(int(v))
        self.packet.setValue(int(s.packet_size or 0))
        self.ipd.setValue(int(s.inter_packet_delay or 0))
        self.heartbeat.setValue(int(s.heartbeat_ms or 0))
        self._sync_enabled()

    @staticmethod
    def _set_combo(combo, options, value):
        if combo.count() == 0:
            for o in options:
                combo.addItem(o, o)
        i = combo.findData(value)
        if i < 0:
            combo.addItem(value, value)
            i = combo.count() - 1
        combo.setCurrentIndex(i)

    def settings(self):
        s = CameraSettings()
        s.address = self.address.text().strip()
        s.exposure_ms = float(self.exposure.value())
        s.auto_exposure = self.autoExp.isChecked()
        s.gain_db = float(self.gain.value())
        s.auto_gain = self.autoGain.isChecked()
        s.auto_white_balance = self.autoWB.isChecked()
        s.balance_red = float(self.wbRed.value())
        s.balance_blue = float(self.wbBlue.value())
        s.neutral_balance = getattr(self, "_neutral", False) and not s.auto_white_balance
        s.rotation = round(self.rotation.value() % 360, 1)
        s.pixel_format = self.pixfmt.currentData() or "auto"
        s.gamma = float(self.gamma.value()) or None
        s.black_level = None if self.black.value() < 0 else float(self.black.value())
        s.reverse_x, s.reverse_y = self.revX.isChecked(), self.revY.isChecked()
        s.trigger = self.trigger.currentData() or "free"
        s.trigger_source = self.trigSource.currentText().strip() or "Line1"
        s.trigger_edge = self.trigEdge.currentData() or self.trigEdge.currentText() or "RisingEdge"
        s.trigger_delay_us = float(self.trigDelay.value())
        s.frame_rate = float(self.rate.value())
        mode = self.roiMode.currentData()
        s.roi = None if mode == "keep" else "full" if mode == "full" else [
            int(self.roiX.value()), int(self.roiY.value()),
            int(self.roiW.value()), int(self.roiH.value())]
        if isinstance(s.roi, list) and (s.roi[2] <= 0 or s.roi[3] <= 0):
            s.roi = None
        s.packet_size = int(self.packet.value())
        s.inter_packet_delay = int(self.ipd.value())
        s.heartbeat_ms = int(self.heartbeat.value())
        return s

    def _sync_enabled(self):
        hw = self.trigger.currentData() == "hardware"
        for w in (self.trigSource, self.trigEdge, self.trigDelay):
            w.setEnabled(hw)
        for w in (self.roiX, self.roiY, self.roiW, self.roiH):
            w.setEnabled(self.roiMode.currentData() == "custom")
        self.exposure.setEnabled(not self.autoExp.isChecked())
        self.gain.setEnabled(not self.autoGain.isChecked())

    # ---- the camera ----------------------------------------------------
    def find_cameras(self):
        try:
            found = camera_mod.list_devices()
        except Exception as e:
            found, err = [], str(e)
        else:
            err = ""
        if not found:
            self._say("Discovery found no camera%s. Type the camera's IP address - it works even "
                      "where discovery does not (a firewall or a second network card often "
                      "blocks discovery)." % ((" (%s)" % err) if err else ""), "warn")
            return []
        m = QMenu(self)
        for d in found:
            label = "%s   serial %s%s" % (d["model"], d["serial"],
                                          ("   %s" % d["ip"]) if d.get("ip") else "")
            m.addAction(label, lambda d=d: self.address.setText(d.get("ip") or d["serial"]))
        self._say("Found %d camera(s) - choose one." % len(found))
        if self.isVisible():
            m.popup(self.findBtn.mapToGlobal(self.findBtn.rect().bottomLeft()))
        self._menu = m
        return found

    def connect_camera(self, wait=False):
        """Save, then open the camera through the application's shared
        camera (so inspections and Live View keep using one connection) and
        read its ranges and current values."""
        import time
        idx = self.slot.value()
        self.dlg.apply_camera()
        self._release()
        self._say("Connecting to %s..." % (self.address.text().strip() or "the first camera found"))
        if self.dlg.open_camera is None:
            self._say("No camera can be opened from here.", "warn")
            return False
        try:
            self.handle = self.dlg.open_camera(idx)
        except Exception as e:
            self._say("The camera would not open: %s" % e, "fail")
            return False
        self._poll_started = time.time()
        self._poll.start(150)
        if wait:
            from PySide6.QtWidgets import QApplication
            t0 = time.time()
            while self._poll.isActive() and time.time() - t0 < 15:
                QApplication.processEvents()
                time.sleep(0.02)
        return True

    def _check_connected(self):
        import time
        h = self.handle
        if h is None:
            self._poll.stop()
            return
        if h.backend is None:
            if not h.is_alive() or time.time() - self._poll_started > 20:
                self._poll.stop()
                self._say(h.last_error or "The camera did not start.", "fail")
            return
        self._poll.stop()
        try:
            d = h.describe() if hasattr(h, "describe") else None
        except Exception:
            d = None
        self.desc = d
        if not d:
            self._say("Connected (%s) - its settings cannot be read on this kind of camera."
                      % h.backend, "pass")
            return
        self._show_ranges(d)
        self._show_ip(d.get("ip"))
        info = d.get("info") or {}
        fps = (d.get("resulting_frame_rate") or {}).get("value")
        w, h_ = (d.get("width") or {}).get("value"), (d.get("height") or {}).get("value")
        self._say("Connected - Basler %s, serial %s, %s x %s px%s" % (
            info.get("model", "?"), info.get("serial", "?"), w, h_,
            (", %.1f frames/s" % fps) if fps else ""), "pass")

    def _show_ranges(self, d):
        e = d.get("exposure_us")
        if e and e.get("min") is not None:
            self.exposure.setRange(max(0.001, e["min"] / 1000.0), min(e["max"] / 1000.0, 100000.0))
        gn = d.get("gain")
        if gn and gn.get("min") is not None:
            self.gain.setRange(float(gn["min"]), float(gn["max"]))
            raw = d.get("gain_unit") == "raw"
            self.gain.setDecimals(0 if raw else 1)
            self.gainUnit.setText("camera units" if raw else "dB")
        pf = d.get("pixel_format")
        if pf and pf.get("options"):
            cur = self.pixfmt.currentData() or "auto"
            self.pixfmt.blockSignals(True)
            self.pixfmt.clear()
            self.pixfmt.addItem("Automatic", "auto")
            for o in pf["options"]:
                self.pixfmt.addItem(o, o)
            self.pixfmt.setCurrentIndex(max(0, self.pixfmt.findData(cur)))
            self.pixfmt.blockSignals(False)
        for combo, key in ((self.trigSource, "trigger_source"), (self.trigEdge, "trigger_activation")):
            en = d.get(key)
            if en and en.get("options"):
                cur = combo.currentText()
                combo.blockSignals(True)
                combo.clear()
                for o in en["options"]:
                    combo.addItem(o, o)
                i = combo.findData(cur)
                combo.setCurrentIndex(i if i >= 0 else 0)
                combo.blockSignals(False)
        wm, hm = d.get("width_max"), d.get("height_max")
        if wm and hm:
            for w, m in ((self.roiX, wm), (self.roiW, wm), (self.roiY, hm), (self.roiH, hm)):
                w.setMaximum(int(m))
            if self.roiMode.currentData() != "custom":
                for w, key in ((self.roiX, "offset_x"), (self.roiY, "offset_y"),
                               (self.roiW, "width"), (self.roiH, "height")):
                    v = (d.get(key) or {}).get("value")
                    if v is not None:
                        w.setValue(int(v))
        for widget, key, cast in ((self.black, "black_level", float), (self.gamma, "gamma", float),
                                  (self.rate, "frame_rate", float), (self.packet, "packet_size", int)):
            rng = d.get(key)
            if rng and rng.get("max") is not None:
                widget.setMaximum(cast(rng["max"]))

    def _show_ip(self, ip):
        if not ip:
            self.ipInfo.setText("This camera has no IP settings (not a GigE camera).")
            self.keepIpBtn.setEnabled(False)
            return
        now = "%s / %s" % (ip["current_ip"], ip["current_mask"])
        kept = "%s / %s" % (ip["stored_ip"], ip["stored_mask"]) if ip["stored_on"] else             "none (it falls back to an automatic address)"
        if ip["keeps_current"]:
            self.ipInfo.setText("Now %s - kept after a restart." % now)
            theme.set_tone(self.ipInfo, "idle")
        else:
            self.ipInfo.setText("Now %s, but after a restart: %s. The camera will not be "
                                "reachable after a power cycle - press Keep this address."
                                % (now, kept))
            theme.set_tone(self.ipInfo, "warn")
        self.keepIpBtn.setEnabled(not ip["keeps_current"])

    def keep_ip(self):
        h = self.handle
        if h is None or getattr(h, "backend", None) != "pylon":
            self._say("Connect to the camera first.", "warn")
            return None
        try:
            ip = h.call(lambda pc: pc.store_ip() if pc else None)
        except Exception as e:
            self._say("The address could not be stored: %s" % e, "fail")
            return None
        self._show_ip(ip)
        if ip and ip["keeps_current"]:
            self._say("Stored in the camera: %s / %s - it keeps this address after a "
                      "restart." % (ip["stored_ip"], ip["stored_mask"]), "pass")
        return ip

    def _reset_colour(self):
        self._balance_once(save=True)

    def _balance_once(self, checked=False, *, save=False):
        """Reset uses the saved camera, without applying unrelated form edits."""
        import time
        from concurrent.futures import ThreadPoolExecutor
        from PySide6.QtWidgets import QProgressDialog
        from vision_station.ui.main_window import balance_under_light

        def report(text, tone):
            self._say(text, tone)
            self.colourStatus.setText(text)
            theme.set_tone(self.colourStatus, tone)
            self.colourStatus.show()

        idx = self.slot.value()
        s = load_camera_settings(self.dlg.qs, idx) or CameraSettings()
        station = getattr(self.dlg.qb, "station", None)
        if getattr(station, "running", False) or getattr(station, "continuous", False):
            return report("Stop inspection before balancing the camera.", "warn")
        if self.address.text().strip() != s.address:
            return report("Press Connect to use the new address first.", "warn")
        if self.handle is None or not self.handle.is_alive():
            if not save or self.dlg.open_camera is None:
                return report("Connect to the camera first.", "warn")
            self._release()
            try:
                self.handle = self.dlg.open_camera(idx)
            except Exception as e:
                return report("Could not open camera. %s" % e, "warn")
        h = self.handle
        lt = getattr(station, "light", None)

        def measure():
            deadline = time.monotonic() + 15
            while h.backend is None and h.is_alive() and time.monotonic() < deadline:
                time.sleep(0.05)
            if h.backend != "pylon":
                raise RuntimeError(getattr(h, "last_error", "") or "Connect a Basler color camera.")

            def grab():
                return h.frame_after(None, settle=3, timeout_s=5)

            if lt is not None and lt.enabled:
                lt.hold("balance")
                try:
                    ok, msg = balance_under_light(lt, h.call, grab)
                finally:
                    lt.release("balance")
            else:
                ok, msg = camera_mod.balance_on_white(h.call, grab)
            if not ok:
                raise RuntimeError(msg)
            rt = h.call(lambda pc: pc.balance_ratios() if pc is not None else None)
            if not rt:
                raise RuntimeError("Camera color gains are unavailable.")
            return rt

        progress = QProgressDialog("Balancing camera %d on white…" % idx, None, 0, 0, self)
        progress.setWindowModality(Qt.WindowModal)
        progress.setWindowFlag(Qt.WindowCloseButtonHint, False)
        progress.show()
        try:
            with ThreadPoolExecutor(1) as pool:
                result = pool.submit(measure)
                while not result.done():
                    QApplication.processEvents()
                    time.sleep(0.02)
                rt = result.result()
        except Exception as e:
            if self.dlg._on_camera:
                self.dlg._on_camera(idx, s)
            return report("Color reset failed. %s" % e, "warn")
        finally:
            progress.close()
            progress.deleteLater()
        self.autoWB.setChecked(False)
        self._neutral = False
        self.wbRed.setValue(rt["Red"] / rt.get("Green", 1.0))
        self.wbBlue.setValue(rt["Blue"] / rt.get("Green", 1.0))
        if save:
            s.auto_white_balance = s.neutral_balance = False
            s.balance_red, s.balance_blue = self.wbRed.value(), self.wbBlue.value()
            if self.dlg.qs is not None:
                save_camera_settings(self.dlg.qs, idx, s)
            if self.dlg._on_camera:
                self.dlg._on_camera(idx, s)
        report("White balanced. Red %.2f, blue %.2f. %s" % (
            self.wbRed.value(), self.wbBlue.value(),
            "Saved for camera %d." % idx if save else "Press Apply or Done to save."), "pass")

    def _live(self):
        self.dlg.apply_camera()
        qb = self.dlg.qb
        if qb is not None and hasattr(qb, "show_live_camera"):
            qb.show_live_camera(self.slot.value())

    def _release(self):
        self._poll.stop()
        if self.handle is not None:
            try:
                self.handle.stop()
            except Exception:
                pass
        self.handle = None


# ---------------------------------------------------------------- Results
class ResultsPage(Page):
    def __init__(self, dialog):
        super().__init__("Results", "Where each inspected part's picture is kept.")
        self.dlg = dialog
        g = self.add(FormGroup("Result pictures", footer=(
            "Pictures are written in the background, so saving never slows an inspection. "
            "Each day has its own folder, and a scanned part its own folder inside it: "
            "2026-11-17\\143502_118_Top_REJECT.jpg, or "
            "2026-11-17\\FIC12345678\\143502_118_Top_REJECT.jpg. "
            "Find one with Find picture (Ctrl+F).")))
        self.folder = QLineEdit()
        self.folder.setPlaceholderText("Not saved")
        self.folder.setFixedWidth(300)
        browse = QPushButton("Choose...")
        browse.clicked.connect(self._browse)
        self.openBtn = QPushButton("Show")
        self.openBtn.setToolTip("Open the folder in Explorer")
        self.openBtn.clicked.connect(self._open)
        g.add_row("Folder", _row(self.folder, browse, self.openBtn))
        self.which = _combo([("Every part", "all"), ("Rejected parts only", "fail"),
                             ("Accepted parts only", "pass")], 220)
        g.add_row("Save", self.which)
        self.cleanGood = make_switch(True)
        g.add_row("Clean picture of every part", self.cleanGood,
                  help="Every part is saved clean - nothing drawn on it - and, as chosen under "
                       "Save with markings (below the colours), also marked where it passed or "
                       "failed. Off: the Annotated / Original switches below decide")
        self.annotated = make_switch(True)
        g.add_row("Annotated picture", self.annotated,
                  help="The result page's boxes and verdict on the full-resolution image")
        self.labels = _combo([("Every check", True), ("Failed checks only", "failed"),
                              ("None - outlines only", False)], 220)
        g.add_row("Results in words", self.labels, help="OK / NG, the text read, sizes in mm - beside each check")
        self.banner = make_switch(True)
        g.add_row("Verdict banner above the picture", self.banner)
        self.original = make_switch(False)
        g.add_row("Original picture", self.original,
                  help="Exactly what the camera delivered - full resolution, nothing drawn")
        self.format = _combo([("AVIF - small, about 1 MB", "avif"),
                              ("JPEG - about 3-6 MB", "jpg"),
                              ("PNG - lossless, about 24 MB", "png")], 220)
        g.add_row("File format", self.format,
                  help="AVIF quality 55 keeps a 20-megapixel picture under 1 MB and differs from "
                       "the camera's picture less than its own noise does. Lossless (PNG) "
                       "cannot be made small: the camera's noise is most of the picture")
        self.quality = _ispin(30, 100, 1, width=90)
        g.add_row("Quality", self.quality, help="AVIF 55 / JPEG 90 suggested")
        self.format.currentIndexChanged.connect(self._format_changed)
        self.annotated.toggled.connect(lambda _on: self._enable_kinds())
        self.cleanGood.toggled.connect(lambda _on: self._enable_kinds())

        # OK / NG colours and line thickness: on screen, in saved pictures
        from vision_station.ui.accent_picker import AccentPicker, interlock
        g = self.add(FormGroup("Result colours and lines", footer=(
            "Used on screen and in saved result pictures. Solid colours only. "
            "OK and NG can never share a colour: the one chosen for OK is greyed out "
            "for NG, and the other way round. Pictures already saved keep their colours.")))
        both = (_look.DEFAULT_OK, _look.DEFAULT_NG)
        self.okColour = AccentPicker(_look.DEFAULT_OK, both, "OK")
        self.ngColour = AccentPicker(_look.DEFAULT_NG, both, "NG")
        interlock(self.okColour, self.ngColour)
        g.add_row("OK colour", self.okColour)
        g.add_row("NG colour", self.ngColour)
        # Save with markings: a marked copy (boxes, words, verdict drawn in
        # the colours above) for good and / or NG parts, beside the clean one
        self.markedGood = QPushButton("Good pictures")
        self.markedNg = QPushButton("NG pictures")
        for b, tip in ((self.markedGood, "Good parts: also saved with their markings"),
                       (self.markedNg, "NG parts: also saved marked where they failed")):
            b.setCheckable(True)
            b.setAutoDefault(False)
            b.setMinimumWidth(130)
            b.setToolTip(tip)
            b.toggled.connect(lambda on, b=b: self._mark_button(b, on))
        g.add_row("Save with markings", _row(self.markedGood, self.markedNg),
                  help="Pressed: that kind of part is also saved with its markings drawn "
                       "in the OK / NG colours above. The clean picture is always kept")
        self.lineScale = _combo([("%s  (x%g)" % (LINE_SCALE_NAMES[v], v), v)
                                 for v in _look.LINE_SCALES], 220)
        self.lineScale.setCurrentIndex(self.lineScale.findData(1.0))
        g.add_row("Line thickness", self.lineScale,
                  help="Outlines of every check; the words keep their size")
        self.okTags = make_switch(False)
        g.add_row("OK labels on every check", self.okTags,
                  help="On: the Run View labels every good check OK, however many checks "
                       "the job has. Off: with more than 12 checks only the failed ones are "
                       "labelled, so an NG is not lost among the OKs. Saved pictures are "
                       "unchanged; every outline is always drawn")
        resetBtn = QPushButton("Restore default colours and lines")
        resetBtn.setAutoDefault(False)
        resetBtn.clicked.connect(self._reset_look)
        g.add_row("", resetBtn)

        # what an exported job file (File > Export Job File) does with results
        self.exported = None
        qb = dialog.qb
        o = None
        if qb is not None and hasattr(qb, "_output_spec_holder"):
            try:
                o = dict(qb._output_spec_holder()[0].get("output") or
                         {"folder": "results", "show": True, "only_failures": False})
            except Exception:
                o = None
        if o is not None:
            g = self.add(FormGroup("Exported job files", footer=(
                "What a job file exported from this application does with each result - "
                "saved with the application.")))
            self.expFolder = QLineEdit(o.get("folder", ""))
            self.expFolder.setPlaceholderText("Not saved")
            self.expFolder.setFixedWidth(300)
            b2 = QPushButton("Choose...")
            b2.clicked.connect(lambda: self._browse(self.expFolder))
            g.add_row("Folder for annotated pictures", _row(self.expFolder, b2))
            self.expFail = make_switch(bool(o.get("only_failures", False)))
            g.add_row("Rejected parts only", self.expFail)
            self.expShow = make_switch(bool(o.get("show", True)))
            g.add_row("Show each result in a window", self.expShow)
            self.exported = o
        self.finish()

    def show_values(self, d):
        self.folder.setText(d.get("folder", ""))
        self.which.setCurrentIndex(max(0, self.which.findData(d.get("which", "all"))))
        self.annotated.setChecked(bool(d.get("annotated", True)))
        self.original.setChecked(bool(d.get("original", False)))
        lab = d.get("labels", True)
        self.labels.setCurrentIndex(1 if lab == "failed" else 0 if lab is True else 2)
        self.banner.setChecked(bool(d.get("banner", True)))
        self.format.setCurrentIndex(max(0, self.format.findData(d.get("format", "avif"))))
        self.quality.setValue(int(d.get("quality", 55)))
        self.quality.setEnabled(self.format.currentData() != "png")
        self.cleanGood.setChecked(bool(d.get("clean_good", True)))
        self.markedGood.setChecked(bool(d.get("marked_good", False)))
        self.markedNg.setChecked(bool(d.get("marked_ng", True)))
        self._mark_button(self.markedGood, self.markedGood.isChecked())
        self._mark_button(self.markedNg, self.markedNg.isChecked())
        self._enable_kinds()
        self._show_look(d.get("ok_colour"), d.get("ng_colour"), d.get("line_scale", 1.0))
        self.okTags.setChecked(bool(d.get("ok_tags", False)))

    def _format_changed(self, _i=None):
        f = self.format.currentData()
        self.quality.setEnabled(f != "png")
        # each format's own sensible quality when switched to it
        if f == "avif" and self.quality.value() > 80:
            self.quality.setValue(55)
        elif f == "jpg" and self.quality.value() < 70:
            self.quality.setValue(90)

    def _mark_button(self, b, on):
        b.setText(("\u2713  " if on else "") + ("Good pictures" if b is self.markedGood
                                               else "NG pictures"))

    def _enable_kinds(self):
        """Good parts clean: the Annotated / Original switches do not apply
        (a rejected part gets both); the marking options do (its marked one)."""
        own = not self.cleanGood.isChecked()
        self.annotated.setEnabled(own)
        self.original.setEnabled(own)
        self.markedGood.setEnabled(not own)
        self.markedNg.setEnabled(not own)
        marks = not own or self.annotated.isChecked()
        self.labels.setEnabled(marks)
        self.banner.setEnabled(marks)

    def _show_look(self, ok, ng, scale):
        from vision_station.ui.accent_picker import set_pair
        set_pair(self.okColour, self.ngColour, ok or _look.DEFAULT_OK,
                 ng or _look.DEFAULT_NG, _look.DEFAULT_NG)
        s = _look.line_scale(scale)
        i = self.lineScale.findData(s)
        if i < 0:                                   # a value between the steps: the nearest
            i = min(range(self.lineScale.count()),
                    key=lambda k: abs(self.lineScale.itemData(k) - s))
        self.lineScale.setCurrentIndex(i)

    def _reset_look(self):
        self._show_look(_look.DEFAULT_OK, _look.DEFAULT_NG, 1.0)

    KEEPS = "the folders pictures are saved in"

    def restore_defaults(self):
        self.show_values(dict(RESULT_DEFAULTS, folder=self.folder.text().strip()))
        if self.exported is not None:
            self.expFail.setChecked(False)
            self.expShow.setChecked(True)

    def values(self):
        return {"folder": self.folder.text().strip(), "which": self.which.currentData(),
                "annotated": self.annotated.isChecked(), "original": self.original.isChecked(),
                "clean_good": self.cleanGood.isChecked(),
                "marked_good": self.markedGood.isChecked(),
                "marked_ng": self.markedNg.isChecked(), "format_v": 2,
                "labels": self.labels.currentData(), "banner": self.banner.isChecked(),
                "format": self.format.currentData(), "quality": int(self.quality.value()),
                "ok_colour": self.okColour.colour(), "ng_colour": self.ngColour.colour(),
                "line_scale": float(self.lineScale.currentData()),
                "ok_tags": self.okTags.isChecked()}

    def exported_values(self):
        if self.exported is None:
            return None
        return {"folder": self.expFolder.text().strip(), "show": self.expShow.isChecked(),
                "only_failures": self.expFail.isChecked()}

    def _browse(self, field=None):
        field = field if isinstance(field, QLineEdit) else self.folder
        d = QFileDialog.getExistingDirectory(self, "Choose a folder",
                                             field.text() or os.path.expanduser("~"))
        if d:
            field.setText(os.path.normpath(d))

    def _open(self):
        d = self.folder.text().strip()
        if d:
            os.makedirs(d, exist_ok=True)
            QDesktopServices.openUrl(QUrl.fromLocalFile(d))


# ---------------------------------------------------------------- Line connection
class LinePage(Page):
    def __init__(self, dialog):
        super().__init__("Line connection", "A PLC or robot triggers inspections and reads "
                                            "results over TCP/IP. Saved with the application.")
        self.dlg = dialog
        qb = dialog.qb
        c = {}
        if qb is not None and hasattr(qb, "comms_settings"):
            try:
                c = qb.comms_settings()
            except Exception:
                c = {}
        self.available = bool(c)
        g = self.add(FormGroup("TCP/IP"))
        self.enabled = make_switch(bool(c.get("enabled")))
        g.add_row("Listen for the line", self.enabled,
                  help="The server starts whenever this application is open")
        self.port = _ispin(1, 65535, width=100)
        self.port.setValue(int(c.get("port", 3000)))
        g.add_row("Port", self.port)
        self.broadcast = make_switch(bool(c.get("broadcast")))
        g.add_row("Send every result to all clients", self.broadcast)
        g = self.add(FormGroup("Commands", footer=(
            "One command per line. GET reads a value from the last run; a trigger that "
            "arrives during an inspection is answered BUSY.")))
        cmds = QLabel("TRIGGER  or  TRIGGER &lt;job&gt;  &rarr;  RESULT &lt;job&gt; PASS|FAIL|ERROR "
                      "&lt;ms&gt; &lt;failed&gt;, then DONE &lt;verdict&gt;<br>"
                      "GET &lt;job&gt;.&lt;check&gt;.&lt;value&gt;<br>STATUS &nbsp; PING &nbsp; VERSION")
        cmds.setObjectName("mono")
        cmds.setTextInteractionFlags(Qt.TextSelectableByMouse)
        g.add_widget(cmds)
        if not self.available:
            for w in (self.enabled, self.port, self.broadcast):
                w.setEnabled(False)
        self.finish()

    def values(self):
        return {"enabled": self.enabled.isChecked(), "port": int(self.port.value()),
                "broadcast": self.broadcast.isChecked()}

    KEEPS = "whether the line is listened for, and its port (the PLC is set up for it)"

    def restore_defaults(self):
        if not self.available:
            return False
        self.broadcast.setChecked(False)


# ---------------------------------------------------------------- Security
class SecurityPage(Page):
    def __init__(self, dialog):
        super().__init__("Security", "Lock the application to running parts, so settings and "
                                     "inspections cannot be changed at the line.")
        qb = dialog.qb
        g = self.add(FormGroup("Operator Mode", footer=(
            "In Operator Mode only Run, Continuous and the results are available. "
            "Leaving it asks for the supervisor password, when one is set.")))
        self.operatorBtn = QPushButton("Turn On Operator Mode")
        self.operatorBtn.clicked.connect(lambda: qb is not None and (
            qb.toggle_operator_mode(), dialog.close()))
        g.add_row("Operator Mode", self.operatorBtn)
        self.passwordBtn = QPushButton("Set Password...")
        self.passwordBtn.clicked.connect(lambda: qb is not None and qb.set_supervisor_password())
        g.add_row("Supervisor password", self.passwordBtn)
        if qb is None:
            self.operatorBtn.setEnabled(False)
            self.passwordBtn.setEnabled(False)
            self.restoreBtn.setEnabled(False)
        self.qb = qb
        self.finish()

    APPLIES_NOW = True

    def ask_restore(self):
        return self.restore_defaults()

    def restore_defaults(self, password=None):
        qb = self.qb
        if qb is None:
            return False
        stored = qb._settings().value("supervisor_password", "")
        if not stored:
            QMessageBox.information(self, "Restore defaults",
                                    "Security is at its defaults: no supervisor password.")
            return True
        if password is None:
            password, ok = QInputDialog.getText(
                self, "Restore defaults", "Restoring the defaults removes the supervisor "
                "password.\n\nSupervisor password:", QLineEdit.Password)
            if not ok:
                return False
        from vision_station.ui.main_window import _check_password
        if not _check_password(password, stored):
            QMessageBox.warning(self, "Restore defaults", "That password is not right.")
            return False
        qb.set_supervisor_password("")
        return True


# ---------------------------------------------------------------- Barcode
class BarcodePage(Page):
    def __init__(self, dialog):
        super().__init__("Barcode", "Inspect a part only after its barcode is scanned, and "
                                    "keep its pictures in a folder named after it.")
        from vision_station.core import barcode as rules
        from vision_station.ui.barcode_panel import BarcodeForm
        self.form = BarcodeForm(self, load_result_settings(dialog.qs).get("folder", ""))
        self.form.show_values(rules.load(dialog.qs))
        self.lay.addWidget(self.form)
        self.finish()

    def values(self):
        return self.form.values()

    KEEPS = "the scanning mode, the scanner's port (speed, parity) and the folder"

    def restore_defaults(self):
        from vision_station.core import barcode as rules
        v = self.form.values()
        self.form.show_values(dict(rules.DEFAULTS, **{k: v[k] for k in
                                                      ("mode", "auto_port", "auto_baud",
                                                       "auto_parity", "auto_found",
                                                       "auto_read_ms", "folder")
                                                      if k in v}))


# ---------------------------------------------------------------- XML
class XmlPage(Page):
    """Settings > XML: one XML file per scanned board -- its serial number
    (the barcode) and PASS / FAIL -- once every job has its picture."""

    def __init__(self, dialog):
        super().__init__("XML", "An XML file for each board: its serial number and PASS "
                                "or FAIL, written when every job has been inspected.")
        from vision_station.core import xml_report
        self.dlg = dialog
        g = self.add(FormGroup("XML result files", footer=(
            "Needs Settings > Barcode on: the scanned barcode is the serial number. "
            "One file per board, written once every job of the application has its "
            "picture inspected. PASS only when every job passed; any rejected job makes "
            "the board FAIL. A cancelled board writes no file.")))
        self.enabled = make_switch(False)
        g.add_row("Write an XML file for each board", self.enabled)
        self.example = QLabel("")
        self.example.setObjectName("mono")
        self.example.setTextInteractionFlags(Qt.TextSelectableByMouse)
        g.add_widget(self.example)

        # The layout, editable: the preview above shows what the template
        # below writes, with an example board, as it is typed.
        self.template = ""                       # "" = the built-in layout
        self.editBtn = QPushButton("Edit layout...")
        self.editBtn.setToolTip("Change the XML the company's system receives")
        self.editBtn.setCheckable(True)
        self.editBtn.toggled.connect(self._edit_mode)
        self.resetBtn = QPushButton("Reset to default")
        self.resetBtn.setToolTip("Back to the built-in layout")
        self.resetBtn.clicked.connect(self._reset_template)
        self.layoutNote = QLabel("")
        self.layoutNote.setObjectName("statusLine")
        h = _row(self.editBtn, self.resetBtn, self.layoutNote)
        h.addStretch(1)
        g.add_row("Layout", h)
        self.editor = QPlainTextEdit()
        self.editor.setObjectName("monoField")
        self.editor.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.editor.setMinimumHeight(275)
        self.editor.setTabChangesFocus(True)
        self.editor.textChanged.connect(self._template_typed)
        self.editor.hide()
        g.add_widget(self.editor)
        self.passWord = QLineEdit("PASS")
        self.passWord.setFixedWidth(110)
        self.failWord = QLineEdit("FAIL")
        self.failWord.setFixedWidth(110)
        for w in (self.passWord, self.failWord):
            w.textChanged.connect(self._template_typed)
        self.wordsRow = QWidget()
        wr = _row(QLabel("A pass is written"), self.passWord,
                  QLabel("  a fail"), self.failWord)
        wr.setContentsMargins(0, 0, 0, 0)
        wr.addStretch(1)
        self.wordsRow.setLayout(wr)
        self.wordsRow.hide()
        g.add_widget(self.wordsRow)
        self.help = QLabel(
            "Placeholders: {SerialNo}  {Result}  {DateTime}  {Date}  {Time}  "
            "{Application}  {JobCount}.  Repeated once per job: "
            "{each job} ... {JobName} {JobResult} ... {end}.  Values are escaped "
            "for XML when they are put in; a layout that is not well-formed XML "
            "cannot be saved.")
        self.help.setObjectName("statusLine")
        self.help.setWordWrap(True)
        self.help.hide()
        g.add_widget(self.help)

        g = self.add(FormGroup("Company pickup folder", footer=(
            "The company's system reads the XML files from here and deletes each one when "
            "it has fetched it. Every file is written complete under a temporary name "
            "and then renamed, so a half-written file is never picked up.")))
        self.pickup = QLineEdit()
        self.pickup.setPlaceholderText("Not written")
        self.pickup.setFixedWidth(300)
        b = QPushButton("Browse...")
        b.clicked.connect(lambda: self._browse(self.pickup))
        o = QPushButton("Show")
        o.setToolTip("Open the folder in Explorer")
        o.clicked.connect(lambda: self._open(self.pickup))
        g.add_row("Folder", _row(self.pickup, b, o))

        g = self.add(FormGroup("Archive folder on this PC", footer=(
            "A copy of every XML file, kept at least three months; older files are deleted "
            "automatically - when the application starts, after every board, and every six "
            "hours while it runs. Only .xml files in this folder are ever deleted.")))
        self.archive = QLineEdit()
        self.archive.setPlaceholderText("Not kept")
        self.archive.setFixedWidth(300)
        b = QPushButton("Browse...")
        b.clicked.connect(lambda: self._browse(self.archive))
        o = QPushButton("Show")
        o.setToolTip("Open the folder in Explorer")
        o.clicked.connect(lambda: self._open(self.archive))
        g.add_row("Folder", _row(self.archive, b, o))
        self.keep = _ispin(3, 120, 1, suffix=" months", width=130)
        g.add_row("Keep files for", self.keep, help="Three months at the least")
        self.status = QLabel("")
        self.status.setObjectName("statusLine")
        self.status.setWordWrap(True)
        g.add_widget(self.status)
        self.enabled.toggled.connect(self._update)
        self.pickup.textChanged.connect(self._update)
        self.archive.textChanged.connect(self._update)
        self.show_values(xml_report.load(dialog.qs))
        self.finish()

    def show_values(self, d):
        from vision_station.core import xml_report
        d = dict(xml_report.DEFAULTS, **(d or {}))
        self.enabled.setChecked(bool(d.get("enabled")))
        self.pickup.setText(d.get("pickup_folder") or "")
        self.archive.setText(d.get("archive_folder") or "")
        self.keep.setValue(max(3, round(int(d.get("keep_days") or 90) / 30.0)))
        self.template = d.get("template") or ""
        for w, v in ((self.passWord, d.get("pass_word") or "PASS"),
                     (self.failWord, d.get("fail_word") or "FAIL")):
            w.blockSignals(True)
            w.setText(v)
            w.blockSignals(False)
        self.editor.blockSignals(True)
        self.editor.setPlainText(self.template or xml_report.DEFAULT_TEMPLATE)
        self.editor.blockSignals(False)
        self._update()

    def values(self):
        return {"enabled": self.enabled.isChecked(),
                "pickup_folder": self.pickup.text().strip(),
                "archive_folder": self.archive.text().strip(),
                "keep_days": int(self.keep.value()) * 30,
                "template": self.template,
                "pass_word": self.passWord.text().strip() or "PASS",
                "fail_word": self.failWord.text().strip() or "FAIL"}

    def layout_problem(self):
        """What is wrong with the edited layout, or "" (checked on Apply)."""
        from vision_station.core import xml_report
        return xml_report.check(self.template, self.passWord.text().strip() or "PASS",
                                self.failWord.text().strip() or "FAIL")

    def _edit_mode(self, on):
        for w in (self.editor, self.wordsRow, self.help):
            w.setVisible(on)
        self.editBtn.setText("Close editor" if on else "Edit layout...")
        if on:
            self.editor.setFocus()

    def _template_typed(self, *_a):
        from vision_station.core import xml_report
        text = self.editor.toPlainText()
        # the built-in layout typed back in unchanged is no edit at all
        same = text.strip() == xml_report.DEFAULT_TEMPLATE.strip()
        self.template = "" if same else text
        self._update()

    def _reset_template(self):
        from vision_station.core import xml_report
        self.template = ""
        for w, v in ((self.passWord, "PASS"), (self.failWord, "FAIL")):
            w.blockSignals(True)
            w.setText(v)
            w.blockSignals(False)
        self.editor.blockSignals(True)
        self.editor.setPlainText(xml_report.DEFAULT_TEMPLATE)
        self.editor.blockSignals(False)
        self._update()

    def _update(self, *_a):
        from vision_station.core import xml_report
        on = self.enabled.isChecked()
        for w in (self.pickup, self.archive, self.keep):
            w.setEnabled(on)
        problem = self.layout_problem()
        if problem:
            text = None                          # keep the last good preview
            self.layoutNote.setText("Not valid: %s" % problem)
            theme.set_tone(self.layoutNote, "fail")
        else:
            ex = xml_report.EXAMPLE
            text = xml_report.make(self.values(), ex["serial"], ex["result"], ex["jobs"],
                                   ex["application"]).decode("utf-8").strip()
            self.layoutNote.setText("Edited layout" if self.template else "Built-in layout")
            theme.set_tone(self.layoutNote, "warn" if self.template else "idle")
        self.resetBtn.setEnabled(bool(self.template) or
                                 self.passWord.text().strip() not in ("", "PASS") or
                                 self.failWord.text().strip() not in ("", "FAIL"))
        if text is not None:
            self.example.setText(text.replace("&", "&amp;").replace("<", "&lt;")
                                 .replace(">", "&gt;").replace("\n", "<br>")
                                 .replace("  ", "&nbsp;&nbsp;"))
        v = self.values()
        if not on:
            self.status.setText("")
            theme.set_tone(self.status, "idle")
        elif not v["pickup_folder"] and not v["archive_folder"]:
            self.status.setText("Choose at least one folder - no XML is written without one.")
            theme.set_tone(self.status, "warn")
        else:
            gate_on = False
            if self.dlg.qs is not None:
                from vision_station.core import barcode as rules
                gate_on = rules.load(self.dlg.qs).get("enabled")
            self.status.setText("" if gate_on else
                                "Settings > Barcode is off: no board has a serial number, "
                                "so no XML is written until it is on.")
            theme.set_tone(self.status, "idle" if gate_on else "warn")

    KEEPS = "the two folders"

    def restore_defaults(self):
        from vision_station.core import xml_report
        v = self.values()
        self.show_values(dict(xml_report.DEFAULTS, pickup_folder=v["pickup_folder"],
                              archive_folder=v["archive_folder"]))

    def _browse(self, field):
        d = QFileDialog.getExistingDirectory(self, "Choose a folder",
                                             field.text() or os.path.expanduser("~"))
        if d:
            field.setText(os.path.normpath(d))

    def _open(self, field):
        d = field.text().strip()
        if d:
            os.makedirs(d, exist_ok=True)
            QDesktopServices.openUrl(QUrl.fromLocalFile(d))


# ---------------------------------------------------------------- Light
class LightPage(Page):
    """The external light, kept simple: whether Vision Station controls it,
    where, when it is on, one brightness, and whether pictures are kept as
    bright as each job's reference. Each job's own level comes from its
    reference picture (a camera picture carries the level it was taken at;
    any other picture is matched by the camera), so there is nothing per job
    here. Channels and the on-before / off-after times are kept as they are
    (all channels get the one brightness)."""

    def __init__(self, dialog):
        super().__init__("Light", "The external light, switched and dimmed through its "
                                  "controller's serial port.")
        from vision_station.hardware import light as L
        self.dlg = dialog
        self._loading = False
        self._kept = {k: L.DEFAULTS[k] for k in ("channels", "on_before_ms", "off_after_ms",
                                                 "target_percent")}
        self._adjust = None                   # (the dialog stops one on close)
        g = self.add(FormGroup("Light", footer=(
            "When Vision Station closes, the controller is handed back as it was found "
            "and works on its own again.")))
        self.enabled = make_switch(False)
        g.add_row("Use the light controller", self.enabled)
        self.port = QComboBox()
        self.port.setEditable(True)
        self.port.setFixedWidth(320)
        for dev, desc in L.list_ports():
            self.port.addItem("%s   %s" % (dev, desc.replace("(%s)" % dev, "").strip()), dev)
        self.findBtn = QPushButton("Find")
        self.findBtn.setToolTip("Look for the light controller on every serial port")
        self.findBtn.clicked.connect(self.find)
        g.add_row("Port", _row(self.port, self.findBtn))
        self.state = QLabel("")
        self.state.setObjectName("statusLine")
        self.state.setWordWrap(True)
        g.add_widget(self.state)

        self.alwaysOn = QRadioButton("Always")
        self.whenPicture = QRadioButton("Only while taking pictures")
        self.alwaysOn.setChecked(True)
        g.add_row("Light is on", _row(self.alwaysOn, self.whenPicture))
        self.closeKeep = QRadioButton("Leave it as it is")
        self.closeOn = QRadioButton("Switch it on")
        self.closeKeep.setChecked(True)
        g.add_row("When Vision Station closes", _row(self.closeKeep, self.closeOn),
                  help="Leave it as it is: a light switched off stays off")

        self.level = _ispin(0, 255, 1, width=90)
        self.onBtn = QPushButton("Light on")
        self.offBtn = QPushButton("Light off")
        self.onBtn.clicked.connect(lambda: self.test(True))
        self.offBtn.clicked.connect(lambda: self.test(False))
        g.add_row("Brightness", _row(self.level, self.onBtn, self.offBtn),
                  help="0-255. A job taught from a camera picture uses that picture's level "
                       "instead")
        self.level.valueChanged.connect(self._level_changed)
        self._live = QTimer(self)
        self._live.setSingleShot(True)
        self._live.timeout.connect(self._send_level)

        self.auto = make_switch(False)
        g.add_row("Keep pictures as bright as the job's reference", self.auto,
                  help="Each picture sets the light for the next one, as the lamp ages "
                       "or daylight changes")
        self.finish()

    # -- values ---------------------------------------------------------------
    def show_values(self, d):
        self._loading = True
        try:
            self.enabled.setChecked(bool(d.get("enabled")))
            port = d.get("port") or ""
            i = self.port.findData(port)
            if i < 0 and port:
                self.port.addItem(port, port)
                i = self.port.findData(port)
            if i >= 0:
                self.port.setCurrentIndex(i)
            (self.alwaysOn if d.get("always_on", True) else self.whenPicture).setChecked(True)
            (self.closeOn if d.get("on_close") == "on" else self.closeKeep).setChecked(True)
            level = int((list(d.get("brightness") or []) + [255])[0])
            if not d.get("set_brightness"):
                # the controller's own brightness was left alone so far: show it
                lt = self._light()
                if lt is not None and lt.sent_level is not None:
                    level = int(lt.sent_level)
            self.level.setValue(level)
            self.auto.setChecked(bool(d.get("auto")))
            for k in self._kept:
                if k in d:
                    self._kept[k] = int(d[k])
        finally:
            self._loading = False
        self._show_state()

    KEEPS = "whether Vision Station controls the light and its port"

    def restore_defaults(self):
        from vision_station.hardware import light as L
        v = self.values()
        self.show_values(dict(L.DEFAULTS, enabled=v["enabled"], port=v["port"],
                              channels=v["channels"]))

    def values(self):
        port = self.port.currentData()
        typed = self.port.currentText().split("   ")[0].strip()
        if port is None or typed != port:
            port = typed
        return dict(self._kept, enabled=self.enabled.isChecked(), port=port,
                    always_on=self.alwaysOn.isChecked(), set_brightness=True,
                    on_close="on" if self.closeOn.isChecked() else "keep",
                    brightness=[int(self.level.value())] * 4, auto=self.auto.isChecked(),
                    target="reference")

    def _say(self, text, tone=None):
        self.state.setText(text)
        theme.set_tone(self.state, tone or "idle")

    # -- the controller ---------------------------------------------------------
    def _light(self):
        """The application's own light connection -- a serial port has one
        user at a time."""
        qb = self.dlg.qb
        if qb is None or not hasattr(qb, "station"):
            return None
        return qb.station.light

    def _show_state(self):
        lt = self._light()
        if lt is None or not lt.enabled:
            self._say("Not controlled by Vision Station")
        elif lt.error:
            self._say(lt.error, "fail")
        elif lt.ctl is not None:
            self._say("Connected on %s - light %s, brightness %s" % (
                lt.cfg["port"], {True: "on", False: "off", None: "as it was"}[
                    lt.lit if getattr(lt, "lit", None) is not None else lt.is_on],
                lt.sent_level if lt.sent_level is not None else lt.level()), "pass")
        else:
            self._say("Not connected")

    def _level_changed(self, _v):
        if not self._loading:
            self._live.start(150)             # the light follows the number

    def _send_level(self):
        lt = self._light()
        if lt is None or not lt.enabled or lt.cfg.get("port") != self.values()["port"]:
            return                            # not connected with these settings yet
        if not lt.send_level(int(self.level.value())):
            self._say(lt.error or "the brightness was not sent", "fail")

    def find(self):
        from vision_station.hardware import light as L
        lt = self._light()
        if lt is not None and lt.ctl is not None:
            port = lt.cfg["port"]            # connected: it is answering there
        else:
            self._say("Looking on every serial port...")
            QApplication.processEvents()
            port = L.find_port()
        if not port:
            self._say("No light controller answered on any serial port. Is it switched on, "
                      "and is its cable in?", "fail")
            return None
        i = self.port.findData(port)
        if i < 0:
            self.port.addItem(port, port)
            i = self.port.findData(port)
        self.port.setCurrentIndex(i)
        self._say("Light controller found on %s." % port, "pass")
        return port

    def _apply_here(self):
        lt = self._light()
        if lt is None:
            self._say("Only from the application's Settings.", "warn")
            return None
        lt.configure(dict(self.values(), enabled=True))
        return lt

    def test(self, on):
        from vision_station.hardware.light import LightError
        lt = self._apply_here()
        if lt is None:
            return False
        try:
            lt.test(on)
        except LightError as e:
            self._say(str(e), "fail")
            return False
        self._say("Light %s (%s). Done or Apply puts the rule above back in charge."
                  % ("on" if on else "off", lt.cfg["port"]), "pass")
        return True


# ---------------------------------------------------------------- the window
PAGES = [("general", "General", "sliders"), ("camera", "Camera", "image_source"),
         ("light", "Light", "light"), ("results", "Results", "photo"), ("barcode", "Barcode", "barcode"),
         ("xml", "XML", "export"),
         ("line", "Line connection", "network"), ("security", "Security", "lock")]


class SettingsDialog(QDialog):
    """qb: the main window, or None. qs: a QSettings. open_camera: index ->
    shared camera handle. on_camera(index, settings) and on_results(dict) are
    told about changes."""

    def __init__(self, parent=None, qs=None, open_camera=None, on_camera=None,
                 on_results=None, page="general", qb=None):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setObjectName("settingsDialog")
        self.resize(900, 700)
        self.setMinimumSize(760, 520)
        self.qb, self.qs = qb, qs
        self.open_camera = open_camera
        self._on_camera, self._on_results = on_camera, on_results

        self.sidebar = QListWidget()
        self.sidebar.setObjectName("prefSidebar")
        self.sidebar.setIconSize(QSize(18, 18))
        self.stack = QStackedWidget()
        self.generalPage = GeneralPage(self)
        self.cameraPage = CameraPage(self)
        self.resultsPage = ResultsPage(self)
        self.linePage = LinePage(self)
        self.securityPage = SecurityPage(self)
        self.barcodePage = BarcodePage(self)
        self.xmlPage = XmlPage(self)
        self.lightPage = LightPage(self)
        self._pages = {"general": self.generalPage, "camera": self.cameraPage,
                       "light": self.lightPage,
                       "results": self.resultsPage, "barcode": self.barcodePage,
                       "xml": self.xmlPage,
                       "line": self.linePage, "security": self.securityPage}
        for key, text, ic in PAGES:
            it = QListWidgetItem(icons.icon(ic), text)
            it.setData(Qt.UserRole, key)
            it.setSizeHint(QSize(0, 34))          # the stylesheet's row height is ignored here
            self.sidebar.addItem(it)
            self.stack.addWidget(self._pages[key])
        self.sidebar.currentRowChanged.connect(self.stack.setCurrentIndex)

        side = QWidget()
        side.setObjectName("prefSidebarPane")
        side.setFixedWidth(210)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(6, 12, 6, 12)
        sl.addWidget(self.sidebar)

        foot = QWidget()
        foot.setObjectName("prefFooter")
        fl = QHBoxLayout(foot)
        fl.setContentsMargins(16, 10, 16, 10)
        fl.addStretch(1)
        self.cancelBtn = QPushButton("Cancel")
        self.applyBtn = QPushButton("Apply")
        self.doneBtn = QPushButton("Done")
        self.doneBtn.setDefault(True)
        self.doneBtn.setObjectName("primaryButton")
        for b in (self.cancelBtn, self.applyBtn, self.doneBtn):
            b.setMinimumWidth(84)
            fl.addWidget(b)
        self.cancelBtn.clicked.connect(self.reject)
        self.applyBtn.clicked.connect(self.apply)
        self.doneBtn.clicked.connect(self._ok)

        right = QWidget()
        right.setObjectName("prefContent")
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)
        rl.addWidget(self.stack, 1)
        rl.addWidget(foot)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(side)
        lay.addWidget(right, 1)

        # Only Done is the default button. Qt makes any focused push button in
        # a dialog the default -- the first button on a page showed in accent
        # blue and Enter pressed it.
        for b in self.findChildren(QPushButton):
            b.setAutoDefault(b is self.doneBtn)
        self.cameraPage.load(0)
        self.resultsPage.show_values(load_result_settings(qs))
        from vision_station.hardware import light as _light
        self.lightPage.show_values(_light.load(qs))
        self.show_page(page)

    # ---- shown again --------------------------------------------------
    def reload(self, page="general"):
        """The window kept from last time, shown again with the values as
        they are now -- building every page again took most of a second.
        What was changed and not applied last time is gone, as after Cancel."""
        g, qb, qs = self.generalPage, self.qb, self.qs
        boxes = [g.appearance, g.glass, g.advanced, g.parallel, g.useAdvanced, g.modelSize]
        for w in boxes:
            w.blockSignals(True)
        try:
            cur = str(qs.value("theme", "system") or "system") if qs is not None else "system"
            g.appearance.setCurrentIndex(max(0, g.appearance.findData(cur)))
            if qb is not None:
                if hasattr(qb, "glass_on"):
                    g.glass.setChecked(bool(qb.glass_on()))
                g.advanced.setChecked(bool(getattr(qb, "advanced", False)))
                if hasattr(qb, "aParallel"):
                    g.parallel.setChecked(qb.aParallel.isChecked())
                if hasattr(qb, "advanced_training_on"):
                    g.useAdvanced.setChecked(bool(qb.advanced_training_on()))
                if hasattr(qb, "advanced_model_size"):
                    g.modelSize.setCurrentIndex(max(0, g.modelSize.findData(
                        qb.advanced_model_size())))
        finally:
            for w in boxes:
                w.blockSignals(False)
        self.cameraPage.load(self.cameraPage.slot.value())
        self.resultsPage.show_values(load_result_settings(qs))
        from vision_station.hardware import light as _light
        self.lightPage.show_values(_light.load(qs))
        from vision_station.core import barcode as _rules
        self.barcodePage.form.show_values(_rules.load(qs))
        from vision_station.core import xml_report as _xml
        self.xmlPage.show_values(_xml.load(qs))
        lp = self.linePage
        if lp.available and qb is not None and hasattr(qb, "comms_settings"):
            try:
                c = qb.comms_settings()
                lp.enabled.setChecked(bool(c.get("enabled")))
                lp.port.setValue(int(c.get("port", 3000)))
                lp.broadcast.setChecked(bool(c.get("broadcast")))
            except Exception:
                pass
        self.show_page(page)

    # ---- pages -------------------------------------------------------
    def show_page(self, key):
        keys = [k for k, _t, _i in PAGES]
        self.sidebar.setCurrentRow(keys.index(key) if key in keys else 0)
        return self._pages.get(key)

    def current_page(self):
        return PAGES[self.sidebar.currentRow()][0]

    # ---- applying ----------------------------------------------------
    def apply_camera(self):
        idx = self.cameraPage.slot.value()
        s = self.cameraPage.settings()
        if self.qs is not None:
            save_camera_settings(self.qs, idx, s)
        if self._on_camera:
            self._on_camera(idx, s)
        return s

    def apply_results(self):
        d = self.resultsPage.values()
        if d["folder"]:
            try:
                os.makedirs(d["folder"], exist_ok=True)
            except OSError as e:
                self.show_page("results")
                raise ValueError("The folder cannot be created: %s" % e)
        if self.qs is not None:
            save_result_settings(self.qs, d)
        if self._on_results:
            self._on_results(d)
        exp = self.resultsPage.exported_values()
        if exp is not None and self.qb is not None and exp != self.resultsPage.exported:
            self.qb.result_output(**exp)
            self.resultsPage.exported = exp
        return d

    def apply_barcode(self):
        from vision_station.core import barcode as rules
        v = self.barcodePage.values()
        if self.qs is not None:
            rules.save(self.qs, v)
        if self.qb is not None and hasattr(self.qb, "apply_barcode"):
            self.qb.apply_barcode(v, save=False)
        return v

    def apply_xml(self):
        from vision_station.core import xml_report
        v = self.xmlPage.values()
        problem = self.xmlPage.layout_problem()
        if problem:
            # never saved: a broken layout would reach the company's system
            self.show_page("xml")
            self.xmlPage.editBtn.setChecked(True)
            raise ValueError("The XML layout is not valid: %s" % problem)
        for key in ("pickup_folder", "archive_folder"):
            if v["enabled"] and v[key]:
                try:
                    os.makedirs(v[key], exist_ok=True)
                except OSError as e:
                    self.show_page("xml")
                    raise ValueError("The XML folder cannot be created: %s" % e)
        if self.qs is not None:
            xml_report.save(self.qs, v)
        if self.qb is not None and hasattr(self.qb, "apply_xml"):
            self.qb.apply_xml(v, save=False)
        return v

    def apply_light(self):
        from vision_station.hardware import light
        v = self.lightPage.values()
        # what the application keeps -- each job's level, the controller's own
        # setting and whether it is owed back -- is not on the page: carried
        lt = self.lightPage._light()
        have = lt.cfg if lt is not None else light.load(self.qs)
        for k in light.KEPT:
            val = have.get(k, light.DEFAULTS[k])
            v[k] = dict(val) if isinstance(val, dict) else val
        if self.qs is not None:
            light.save(self.qs, v)
        if self.qb is not None and hasattr(self.qb, "apply_light"):
            self.qb.apply_light(v, save=False)
        self.lightPage._show_state()
        return v

    def apply_line(self):
        if not self.linePage.available or self.qb is None:
            return None
        v = self.linePage.values()
        if v != {k: self.qb.comms_settings().get(k) for k in v}:
            self.qb.communication(**v)
        return v

    def apply(self):
        self.apply_camera()
        try:
            self.apply_results()
        except ValueError as e:
            self.resultsPage.folder.setFocus()
            self.cameraPage._say(str(e), "fail")
            return False
        self.apply_barcode()
        try:
            self.apply_xml()
        except ValueError as e:
            self.xmlPage.status.setText(str(e))
            theme.set_tone(self.xmlPage.status, "fail")
            return False
        self.apply_light()
        try:
            self.apply_line()
        except Exception as e:
            self.show_page("line")
            return False
        return True

    def _ok(self):
        if self.apply():
            self.accept()

    def done(self, r):
        self.cameraPage._release()
        if self.lightPage._adjust is not None:
            self.lightPage._adjust["stop"] = True
        super().done(r)
