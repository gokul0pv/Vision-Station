"""Barcode-gated inspection, on screen.

    BarcodeForm      the rule -- starts with, length -- the scanner, the folder,
                     and a box to try a code against the rule. Used by
                     Settings > Barcode and by the Run view's dialog.
    BarcodeDialog    the form in a window of its own, from the Run view
    BarcodeBar       the strip on the Run view: the code to scan, whether it
                     was accepted, and where the part's pictures went
    SerialScanner    a scanner on a serial (COM) port; USB scanners in
                     keyboard mode need nothing -- they type into the bar
"""
import os

from PySide6.QtCore import QObject, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QComboBox, QDialog, QFileDialog, QFrame, QHBoxLayout,
                               QLabel, QLineEdit, QPushButton, QSpinBox, QToolButton,
                               QVBoxLayout, QWidget)

from vision_station.core import barcode as rules
from vision_station.ui import icons, theme
from vision_station.ui.design import FormGroup, make_switch


def serial_ports():
    try:
        from PySide6.QtSerialPort import QSerialPortInfo
        return [p.portName() for p in QSerialPortInfo.availablePorts()]
    except Exception:                           # no serial support in this Qt
        return []


class BarcodeForm(QWidget):
    """The barcode settings as FormGroups. values() and show_values() move a
    dict in the shape of barcode.DEFAULTS in and out."""
    changed = Signal()

    def __init__(self, parent=None, results_folder=""):
        super().__init__(parent)
        self.results_folder = results_folder or ""
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)

        g = FormGroup("Barcode check", footer=(
            "When this is on, the Run view inspects a part only after its barcode has been "
            "scanned and passes the rule below, and keeps that part's result pictures in a "
            "folder named after the barcode. When it is off, inspection works as before. "
            "Runs from a job editor, while teaching, are never held for a barcode."))
        self.enabled = make_switch(False)
        g.add_row("Check the barcode before inspecting", self.enabled)
        lay.addWidget(g.widget)

        g = FormGroup("Rule", footer="Example: starts with FIC, 11 characters - FIC12345678 "
                                     "passes; FIC1234 and ABC12345678 do not.")
        self.prefix = QLineEdit()
        self.prefix.setPlaceholderText("e.g. FIC")
        self.prefix.setFixedWidth(200)
        self.prefix.setObjectName("monoField")
        g.add_row("Starts with", self.prefix, help="The first letters every valid code has. "
                                                   "Empty: any start.")
        self.length = QSpinBox()
        self.length.setRange(0, 200)
        self.length.setSpecialValueText("Any length")
        self.length.setSuffix(" characters")
        self.length.setFixedWidth(200)
        g.add_row("Length", self.length, help="The whole code, the starting letters included")
        self.match_case = make_switch(False)
        g.add_row("Capital letters must match", self.match_case,
                  help="Off: fic12345678 passes a rule written FIC")
        lay.addWidget(g.widget)

        g = FormGroup("Try a code")
        self.trial = QLineEdit()
        self.trial.setPlaceholderText("Scan or type a code to test the rule")
        self.trial.setObjectName("monoField")
        self.trialResult = QLabel("")
        self.trialResult.setObjectName("statusLine")
        self.trialResult.setWordWrap(True)
        box = QVBoxLayout()
        box.addWidget(self.trial)
        box.addWidget(self.trialResult)
        g.add_widget(box)
        lay.addWidget(g.widget)

        g = FormGroup("Scanner and pictures")
        self.auto_run = make_switch(True)
        g.add_row("Inspect as soon as a valid code is scanned", self.auto_run,
                  help="Off: a valid scan waits for Run (F5) or the line's trigger")
        self.one_by_one = make_switch(True)
        g.add_row("One job at a time", self.one_by_one,
                  help="An application with several jobs: a scan starts the board, each "
                       "job's picture is taken in turn (Capture or F5), with Undo for a "
                       "board placed the wrong way. The next barcode is taken only when "
                       "every job of this board is inspected. With barcodes off, "
                       "Run takes one job and the next Run the next job.")
        self.mode = QComboBox()
        self.mode.addItem("Manual - the operator presses the scanner", "manual")
        self.mode.addItem("Auto - the station triggers the reader", "auto")
        self.mode.setFixedWidth(320)
        g.add_row("Scanning", self.mode,
                  help="Both read the scanner on its COM (RS-232) port. Auto: the station "
                       "triggers a fixed reader (Keyence SR-1000...) whenever it waits for a "
                       "board. Either way the next barcode is taken only when every job of "
                       "this board is inspected.")
        # Auto: the reader reads when Scan is pressed, or by itself
        self.trigger = QComboBox()
        self.trigger.addItem("When Scan is pressed", "button")
        self.trigger.addItem("Automatically, whenever a board is wanted", "always")
        self.trigger.setFixedWidth(320)
        self.triggerRow = g.add_row(
            "Read the code", self.trigger,
            help="When Scan is pressed: nothing is read until the operator presses Scan "
                 "(Run view or result app) - opening the program never starts a board, and "
                 "Scan reads the same board again after its result was deleted. "
                 "Automatically: the reader reads whenever the station waits for a board.")
        self.scanSecs = QSpinBox()
        self.scanSecs.setRange(2, 120)
        self.scanSecs.setSuffix(" s")
        self.scanSecs.setFixedWidth(120)
        self.scanSecsRow = g.add_row("Scan looks for a code for", self.scanSecs,
                                     help="After this long with no valid code, Scan stops "
                                          "and waits to be pressed again")
        # the reader's port: found by itself, or fixed by hand
        self.autoPort = QComboBox()
        self.autoPort.addItem("Find automatically", "")
        for p in serial_ports():
            self.autoPort.addItem(p, p)
        self.autoPort.setFixedWidth(170)
        self.baud = QComboBox()
        self.baud.addItem("Any speed", 0)
        for b in (9600, 19200, 38400, 57600, 115200):
            self.baud.addItem(str(b), b)
        self.baud.setFixedWidth(110)
        self.parity = QComboBox()
        for name, code in (("Any parity", ""), ("No parity", "N"), ("Even", "E"),
                           ("Odd", "O")):
            self.parity.addItem(name, code)
        self.parity.setFixedWidth(110)
        ph = QHBoxLayout()
        ph.setSpacing(8)
        ph.addWidget(self.autoPort)
        ph.addWidget(self.baud)
        ph.addWidget(self.parity)
        self.portRow = g.add_row("Scanner port", ph,
                                 help="Find automatically: every COM port but the light's is "
                                      "tried at the usual speeds; the scanner answers. A hand "
                                      "scanner that does not answer needs its port, speed and "
                                      "parity chosen here.")
        self.readMs = QSpinBox()
        self.readMs.setRange(200, 10000)
        self.readMs.setSingleStep(100)
        self.readMs.setSuffix(" ms")
        self.readMs.setFixedWidth(120)
        self.readRow = g.add_row("Read time per try", self.readMs,
                                 help="How long one trigger looks for a code before it "
                                      "tries again")
        self.autoState = QLabel("")
        self.autoState.setObjectName("rowHelp")
        self.autoState.setWordWrap(True)
        g.add_widget(self.autoState)
        self.folder = QLineEdit()
        self.folder.setPlaceholderText("the result pictures folder")
        self.folder.setMinimumWidth(240)
        browse = QPushButton("Choose...")
        browse.clicked.connect(self._browse)
        # not shown: a part's pictures go in the folder of Settings > Results
        self.folder.setVisible(False)
        browse.setVisible(False)
        self.whereLabel = QLabel("")
        self.whereLabel.setObjectName("rowHelp")
        self.whereLabel.setWordWrap(True)
        g.add_widget(self.whereLabel)
        lay.addWidget(g.widget)

        for w in (self.prefix, self.trial, self.folder):
            w.textChanged.connect(self._update)
        self.length.valueChanged.connect(self._update)
        for w in (self.enabled, self.match_case, self.auto_run, self.one_by_one):
            w.toggled.connect(self._update)
        for w in (self.mode, self.autoPort, self.baud, self.parity, self.trigger):
            w.currentIndexChanged.connect(self._update)
        self._cfg = dict(rules.DEFAULTS)
        self.show_values(rules.DEFAULTS)

    # ---- values --------------------------------------------------------
    def show_values(self, cfg):
        cfg = rules.migrate(dict(rules.DEFAULTS, **(cfg or {})))
        self._cfg = dict(cfg)              # keys not on the form are kept as they were
        self.mode.setCurrentIndex(max(0, self.mode.findData(cfg.get("mode") or "manual")))
        ap = str(cfg.get("auto_port") or "")
        if ap and self.autoPort.findData(ap) < 0:
            self.autoPort.addItem(ap, ap)
        self.autoPort.setCurrentIndex(max(0, self.autoPort.findData(ap)))
        self.baud.setCurrentIndex(max(0, self.baud.findData(int(cfg.get("auto_baud") or 0))))
        self.parity.setCurrentIndex(max(0, self.parity.findData(cfg.get("auto_parity") or "")))
        self.readMs.setValue(int(cfg.get("auto_read_ms") or 1000))
        self.trigger.setCurrentIndex(max(0, self.trigger.findData(
            cfg.get("auto_trigger") or "button")))
        self.scanSecs.setValue(int(cfg.get("auto_scan_s") or 10))
        self.enabled.setChecked(bool(cfg["enabled"]))
        self.prefix.setText(str(cfg["prefix"] or ""))
        self.length.setValue(int(cfg["length"] or 0))
        self.match_case.setChecked(bool(cfg["match_case"]))
        self.auto_run.setChecked(bool(cfg["auto_run"]))
        self.one_by_one.setChecked(bool(cfg.get("one_job_at_a_time", True)))
        self.folder.setText(str(cfg["folder"] or ""))
        self._update()

    def values(self):
        out = dict(getattr(self, "_cfg", None) or rules.DEFAULTS)
        port = self.autoPort.currentData() or ""
        baud = int(self.baud.currentData() or 0)
        par = self.parity.currentData() or ""
        if (port, baud, par) != (out.get("auto_port") or "", int(out.get("auto_baud") or 0),
                                 out.get("auto_parity") or ""):
            out["auto_found"] = []          # chosen by hand: found again within it
        out.update({"enabled": self.enabled.isChecked(),
                    "prefix": self.prefix.text().strip(),
                    "length": int(self.length.value()),
                    "match_case": self.match_case.isChecked(),
                    "auto_run": self.auto_run.isChecked(),
                    "one_job_at_a_time": self.one_by_one.isChecked(),
                    "mode": self.mode.currentData() or "manual",
                    "source": "serial",
                    "auto_port": port, "auto_baud": baud, "auto_parity": par,
                    "auto_read_ms": int(self.readMs.value()),
                    "auto_trigger": self.trigger.currentData() or "button",
                    "auto_scan_s": int(self.scanSecs.value()),
                    "folder": ""})
        return out

    def show_auto_state(self, text):
        """What the scanner's port is doing: connected on COM1, looking..."""
        self.autoState.setText(text or "")

    # ---- behaviour -----------------------------------------------------
    def _browse(self):
        d = QFileDialog.getExistingDirectory(self, "Folder for the barcode folders",
                                             self.folder.text() or self.results_folder)
        if d:
            self.folder.setText(d)

    def _update(self, *_a):
        v = self.values()
        on = v["enabled"]
        # one job at a time holds without barcodes too: Run takes one job
        for w in (self.prefix, self.length, self.match_case, self.auto_run,
                  self.mode, self.autoPort, self.readMs, self.parity,
                  self.baud, self.folder, self.trial, self.trigger, self.scanSecs):
            w.setEnabled(on)
        auto = v["mode"] == "auto"
        self.readRow.setVisible(auto)
        self.triggerRow.setVisible(auto)
        self.scanSecsRow.setVisible(auto and v["auto_trigger"] == "button")
        # auto reads only when the board is wanted: the scan always starts it
        self.auto_run.setEnabled(on and not auto)
        code = self.trial.text()
        if code.strip():
            ok, why = rules.check(code, v)
            self.trialResult.setText(("Passes - %s" % rules.describe(v)) if ok else
                                     ("Refused: %s" % why))
            theme.set_tone(self.trialResult, "pass" if ok else "fail")
        else:
            self.trialResult.setText("Rule: %s" % rules.describe(v))
            theme.set_tone(self.trialResult, "idle")
        from vision_station.core.result_images import day_folder
        root = self.results_folder
        self.whereLabel.setText(
            ("Each part's pictures go in a folder named after its barcode, e.g. %s" %
             os.path.join(root, day_folder(), (v["prefix"] or "CODE") + "...")) if on and root
            else "No result pictures are kept: choose a folder in Settings > Results"
            if on else "")
        self.changed.emit()


class BarcodeDialog(QDialog):
    """The barcode settings from the Run view. on_apply(dict) is told."""

    def __init__(self, parent, cfg, on_apply, results_folder=""):
        super().__init__(parent)
        self.setWindowTitle("Barcode check")
        self.setObjectName("barcodeDialog")
        self.resize(640, 780)
        self.on_apply = on_apply
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 16)
        self.form = BarcodeForm(None, results_folder)
        self.form.show_values(cfg)
        from PySide6.QtWidgets import QScrollArea
        body = QWidget()
        body.setObjectName("prefContent")
        bl = QVBoxLayout(body)
        bl.setContentsMargins(22, 10, 22, 10)
        bl.addWidget(self.form)
        bl.addStretch(1)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.NoFrame)
        area.setWidget(body)
        lay.addWidget(area, 1)
        row = QHBoxLayout()
        row.setContentsMargins(22, 0, 22, 0)
        row.addStretch(1)
        cancel = QPushButton("Cancel")
        ok = QPushButton("Done")
        ok.setObjectName("primaryButton")
        ok.setDefault(True)
        cancel.clicked.connect(self.reject)
        ok.clicked.connect(self._ok)
        row.addWidget(cancel)
        row.addWidget(ok)
        lay.addLayout(row)

    def _ok(self):
        self.on_apply(self.form.values())
        self.accept()


class BarcodeBar(QFrame):
    """The Run view's barcode strip. scanned(code) is emitted for whatever
    is typed or scanned into it and ended with Enter."""
    scanned = Signal(str)
    settingsRequested = Signal()
    readAgainRequested = Signal()
    scanRequested = Signal()

    # the loop every board goes round, shown under the bar (show_loop)
    STEPS = ("Read code", "Take jobs", "Result", "Next board")

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("barcodeBar")
        self.setAttribute(Qt.WA_StyledBackground, True)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 8, 10, 6)
        outer.setSpacing(4)
        h = QHBoxLayout()
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(10)
        outer.addLayout(h)
        ic = QLabel()
        icons.set_label(ic, "barcode", 22, ink_key="accent")
        self.icon = ic
        cap = QLabel("Barcode")
        cap.setObjectName("barcodeCaption")
        self.field = QLineEdit()
        self.field.setObjectName("barcodeField")
        # the code comes from the scanner's COM port: shown here, not typed
        self.field.setPlaceholderText("Read by the scanner")
        self.field.setReadOnly(True)
        self.field.setFocusPolicy(Qt.NoFocus)
        self.field.setMinimumWidth(160)
        self.field.returnPressed.connect(self._enter)
        self.state = QLabel("")
        self.state.setObjectName("barcodeState")
        self.state.setProperty("badge", True)
        self.rule = QLabel("")
        self.rule.setObjectName("secondary")
        # the window made narrow: the state and the rule give way, rather
        # than pushing the bar (and the Capture buttons) off the right edge
        from PySide6.QtWidgets import QSizePolicy
        self.rule.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        self.state.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.state.setMinimumWidth(120)
        self.where = QToolButton()
        self.where.setObjectName("linkButton")
        self.where.setAutoRaise(True)
        self.where.setToolTip("Open this part's folder")
        self.where.clicked.connect(self._open_folder)
        self.where.hide()
        self._folder = ""
        gear = QToolButton()
        gear.setIcon(icons.icon("gear"))
        gear.setProperty("vsIcon", "gear")      # redrawn in a new theme's ink
        gear.setAutoRaise(True)
        gear.setToolTip("Barcode rule and scanner...")
        gear.clicked.connect(self.settingsRequested)
        self.gear = gear
        h.addWidget(ic)
        h.addWidget(cap)
        self.field.setMaximumWidth(340)
        h.addWidget(self.field, 2)
        h.addWidget(self.state, 2)
        h.addWidget(self.rule, 0)
        # the board under the reader was taken already: the same code once more
        self.again = QPushButton("Read again")
        self.again.setToolTip("Take the code under the scanner once more - the same board "
                              "inspected again (after its result was deleted, or a board "
                              "cancelled)")
        self.again.clicked.connect(self.readAgainRequested)
        self.again.hide()
        # Read the code: When Scan is pressed -- the reader reads only now
        self.scan = QPushButton("Scan")
        self.scan.setObjectName("primaryButton")
        self.scan.setProperty("primary", True)
        self.scan.setToolTip("Read the board's code now (F6)")
        self.scan.clicked.connect(self.scanRequested)
        self.scan.hide()
        h.addWidget(self.where)
        h.addWidget(self.scan)
        h.addWidget(self.again)
        h.addWidget(gear)
        self.loop = QLabel("")
        self.loop.setObjectName("secondary")
        self.loop.setTextFormat(Qt.RichText)
        self.loop.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        # on the bar's one row, after the state: two rows for one line of news
        # left the strip half empty (2026-12-15 tidy Run view)
        h.insertWidget(h.indexOf(self.rule), self.loop, 4)
        self._loop_key = None
        self.waiting("")

    def two_rows(self):
        """Laid out on two rows, for the Run view's status row (2026-12-15
        Station layout): the code and its state above; where the board is
        in the loop, the rule and the buttons below. On one row in the
        middle of the status row they ran over each other."""
        from PySide6.QtWidgets import QSizePolicy
        outer = self.layout()
        h = outer.itemAt(0).layout()
        h2 = QHBoxLayout()
        h2.setContentsMargins(0, 0, 0, 0)
        h2.setSpacing(10)
        for w in (self.loop, self.rule, self.where, self.scan, self.again, self.gear):
            h.removeWidget(w)
        h.addStretch(1)
        self.loop.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        self.rule.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.rule.setMinimumWidth(40)
        h2.addWidget(self.loop)
        h2.addWidget(self.rule, 1)
        h2.addWidget(self.where)
        h2.addWidget(self.scan)
        h2.addWidget(self.again)
        h2.addWidget(self.gear)
        outer.addLayout(h2)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(8)
        self.field.setMaximumWidth(280)
        self.state.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        self.state.setMinimumWidth(0)
        self._two_rows = True
        if self.rule.text():
            self.field.setToolTip(self.rule.text())
        self.rule.hide()

    def show_loop(self, info):
        """info: QuickBuild.scan_loop() -- the step the board is at, in the
        loop Read code > Take jobs > Result > Next board, and what is awaited."""
        key = (info.get("step"), info.get("text"), info.get("stage"), info.get("held"),
               info.get("can_scan"), info.get("can_read_again"))
        if key == self._loop_key:
            return
        self._loop_key = key
        step = info.get("step", -1)
        on = theme.color("accent")
        tone = {"error": "critical_text", "held": "caution_text"}.get(info.get("stage"))
        parts = []
        for i, name in enumerate(self.STEPS):
            if i == step:
                parts.append("<b style='color:%s'>&#9679; %s</b>" % (on, name))
            else:
                parts.append("<span>%s</span>" % name)
        text = (info.get("text") or "").replace("&", "&amp;").replace("<", "&lt;")
        if tone:
            text = "<span style='color:%s'>%s</span>" % (theme.color(tone), text)
        # the steps only, on the bar's one row; what is awaited is the
        # tooltip (the state beside it says it in short) -- inline, it pushed
        # the rule off the bar
        self.loop.setText("&nbsp;&#8250;&nbsp; ".join(parts))
        self.loop.setToolTip(info.get("text") or "")
        self.loop_note = text
        self.again.setVisible(bool(info.get("can_read_again")))
        btn = info.get("button")
        self.scan.setVisible(bool(btn))
        self.scan.setEnabled(bool(info.get("can_scan")))
        self.scan.setText("Scanning..." if info.get("stage") == "scanning" else "Scan")

    def camera_mode(self, on):
        """A job reads the part's code with the camera: scanning is off and
        the bar says so (and shows each part's code as it is read)."""
        on = bool(on)
        if on == getattr(self, "_camera", False):
            return
        self._camera = on
        self.field.setEnabled(not on)
        self.field.setPlaceholderText("Read by the camera - no scan needed" if on else
                                      "Read by the scanner")
        if on:
            self.field.clear()
            self._say("The camera reads the code", "idle")
        else:
            self.waiting("")

    def _enter(self):
        if getattr(self, "_camera", False):
            return
        code = self.field.text()
        if code.strip():
            self.scanned.emit(code)

    def take_keys(self, text):
        """Keys typed while something else had the focus (a scanner's burst)."""
        self.field.setFocus()
        self.field.insert(text)

    def set_rule(self, cfg):
        self.rule.setText("Rule: %s" % rules.describe(cfg))
        self.rule.setToolTip(self.rule.text())
        if getattr(self, "_two_rows", False):
            # in the status row the rule is the code field's tooltip: shown
            # beside the loop it was cut to "Rule: s"
            self.field.setToolTip(self.rule.text())
            self.rule.hide()

    def _say(self, text, tone):
        self.state.setText(text)
        self.state.setToolTip(text)         # whole, when the bar is too narrow for it
        theme.set_tone(self.state, tone)

    def waiting(self, note=""):
        self._say(note or "Waiting for a scan", "idle")
        self.field.selectAll()

    def accepted(self, code, running=False):
        self._say("%s  -  %s" % (code, "inspecting" if running else "ready, press Run"),
                  "pass")
        self.field.setText(code)

    def refused(self, code, why):
        self._say("Wrong barcode - %s" % why, "fail")
        self.field.setText(code)

    def needed(self):
        self._say("Scan the barcode first", "warn")
        self.field.setFocus()
        self.field.selectAll()

    def done(self, code, verdict, folder, note=None):
        """note: said instead of the verdict -- "Barcode not good" when the
        part does not carry the scanned code."""
        self._say("%s  -  %s" % (code, note or ("ACCEPT" if verdict == "PASS" else "REJECT")),
                  "pass" if verdict == "PASS" and not note else "fail")
        self._folder = folder or ""
        self.where.setText("Pictures: %s" % os.path.basename(folder) if folder else "")
        self.where.setToolTip(folder or "")
        self.where.setVisible(bool(folder))
        self.field.setText(code)

    def _open_folder(self):
        if self._folder:
            os.makedirs(self._folder, exist_ok=True)
            QDesktopServices.openUrl(QUrl.fromLocalFile(self._folder))


class SerialScanner(QObject):
    """A barcode scanner on a serial port: each line it sends is a code."""
    scanned = Signal(str)
    error = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.port = None
        self._buf = b""
        self._idle = QTimer(self)
        self._idle.setSingleShot(True)
        self._idle.timeout.connect(self._flush)     # scanners that end with nothing

    def open(self, name, baud=9600, parity="N"):
        self.close()
        try:
            from PySide6.QtSerialPort import QSerialPort
        except Exception as e:
            self.error.emit("serial ports are not available: %s" % e)
            return False
        p = QSerialPort(self)
        p.setPortName(name)
        p.setBaudRate(int(baud))
        p.setParity({"E": QSerialPort.EvenParity, "O": QSerialPort.OddParity}.get(
            parity, QSerialPort.NoParity))
        if not p.open(QSerialPort.ReadOnly):
            self.error.emit("%s would not open: %s" % (name, p.errorString()))
            p.deleteLater()
            return False
        p.readyRead.connect(self._read)
        self.port = p
        return True

    def close(self):
        if self.port is not None:
            try:
                self.port.close()
            except Exception:
                pass
            self.port.deleteLater()
            self.port = None
        self._buf = b""

    def _read(self):
        self._buf += bytes(self.port.readAll().data())
        while True:
            cut = min([i for i in (self._buf.find(b"\r"), self._buf.find(b"\n")) if i >= 0],
                      default=-1)
            if cut < 0:
                break
            line, self._buf = self._buf[:cut], self._buf[cut + 1:]
            self._emit(line)
        self._idle.start(150)

    def _flush(self):
        if self._buf:
            line, self._buf = self._buf, b""
            self._emit(line)

    def _emit(self, raw):
        code = rules.clean(raw.decode("latin-1", "replace"))
        if code:
            self.scanned.emit(code)


class AutoScanner(QObject):
    """The fixed reader the station triggers (hardware/auto_scanner.py), its
    thread's calls brought to the window's thread as signals."""
    scanned = Signal(str)
    stateChanged = Signal(str, str)         # "finding" / "ok" / "error", words
    found = Signal(list)                    # [port, baud, parity] in use
    held = Signal(str)                      # a code the station took, read again

    def __init__(self, parent=None):
        super().__init__(parent)
        self.reader = None
        self.state = ("idle", "off")
        self._held = None                   # kept over a restart (settings changed)

    @property
    def port(self):
        """The port in use, None while not connected."""
        r = self.reader
        return r.found[0] if r is not None and r.found and r._s is not None else None

    def start(self, cfg, skip_ports=()):
        self.stop()
        from vision_station.hardware.auto_scanner import AutoReader

        def state(s, text):
            self.state = (s, text)
            self.stateChanged.emit(s, text)
            if s == "ok" and self.reader is not None and self.reader.found:
                self.found.emit(list(self.reader.found))
        self.reader = AutoReader(cfg, self.scanned.emit, state, skip_ports=skip_ports,
                                 on_held=self.held.emit)
        # a board finished before the settings changed is not read as new
        self.reader.hold(self._held)
        self.reader.start()

    def stop(self):
        r, self.reader = self.reader, None
        if r is not None:
            self._held = r.held
            r.stop()
        self.state = ("idle", "off")

    def arm(self, on):
        if self.reader is not None:
            self.reader.arm(on)

    @property
    def armed(self):
        return self.reader is not None and self.reader.armed

    def hold(self, code, board=True):
        """The station took this code for a board (one code, one board), or
        answered a code that is not the board's (board=False)."""
        if board:
            self._held = code
        if self.reader is not None:
            self.reader.hold(code, board)

    def release(self):
        """Read again: the held code is taken once more."""
        self._held = None
        if self.reader is not None:
            self.reader.release()

    def held_code(self):
        return self.reader.held if self.reader is not None else self._held

    def describe(self):
        s, text = self.state
        return {"finding": "Auto reader: %s..." % text,
                "ok": "Auto reader connected: %s" % text,
                "error": "Auto reader: %s" % text}.get(s, "")


class Spinner(QWidget):
    """The 'working' circle: turns while a board is being taken."""

    def __init__(self, parent=None, size=34):
        super().__init__(parent)
        self.setFixedSize(size, size)
        self._angle = 0
        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._tick)
        self._tone = "idle"
        self._on = False

    def _tick(self):
        self._angle = (self._angle + 12) % 360
        self.update()

    def spin(self, on, tone="idle"):
        """on: a board is being taken. It only turns while it is on screen:
        hidden, it kept redrawing 25 times a second for nobody."""
        self._tone = tone
        self._on = bool(on)
        if on and self.isVisible() and not self._timer.isActive():
            self._timer.start()
        elif not on:
            self._timer.stop()
            self._angle = 0
        self.update()

    def spinning(self):
        return self._on

    def showEvent(self, e):
        super().showEvent(e)
        if self._on and not self._timer.isActive():
            self._timer.start()

    def hideEvent(self, e):
        super().hideEvent(e)
        self._timer.stop()

    def paintEvent(self, _e):
        from PySide6.QtGui import QColor, QPainter, QPen
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = self.rect().adjusted(4, 4, -4, -4)
        p.setPen(QPen(QColor(theme.color("stroke")), 4))
        p.drawEllipse(r)
        from vision_station.ui.design import STATUS
        ink = STATUS[self._tone] if self._tone in ("pass", "fail") else theme.color("accent")
        pen = QPen(QColor(ink), 4)
        pen.setCapStyle(Qt.RoundCap)
        p.setPen(pen)
        if self._on:
            p.drawArc(r, -self._angle * 16, 100 * 16)
        else:
            p.drawArc(r, 90 * 16, -360 * 16)      # a full ring: finished
        p.end()


class BoardPanel(QFrame):
    """One scanned board through the application's jobs, one picture each
    (core/board_cycle.py): the board's code, how many pictures are taken,
    the job whose picture is next, each job's state, and Capture, Undo and
    Cancel. Shown under the barcode bar while barcodes are checked."""
    captureRequested = Signal()
    undoRequested = Signal()
    cancelRequested = Signal()

    TONE = {"pass": "pass", "fail": "fail", "busy": "warn", "next": "warn", "waiting": "idle"}
    MARK = {"pass": "✓", "fail": "✗", "busy": "●", "next": "▶",
            "waiting": "○"}
    SAYS = {"pass": "inspected - ACCEPT", "fail": "inspected - REJECT",
            "busy": "being inspected", "next": "next picture", "waiting": "waiting"}

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("boardPanel")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setProperty("tone", "idle")
        from PySide6.QtWidgets import QProgressBar
        outer = QHBoxLayout(self)
        outer.setContentsMargins(14, 10, 14, 10)
        outer.setSpacing(14)
        self.spinner = Spinner(self)
        outer.addWidget(self.spinner, 0, Qt.AlignVCenter)
        mid = QVBoxLayout()
        mid.setSpacing(4)
        top = QHBoxLayout()
        top.setSpacing(10)
        self.title = QLabel("")
        self.title.setObjectName("boardTitle")
        self.count = QLabel("")
        self.count.setObjectName("boardCount")
        top.addWidget(self.title)
        top.addStretch(1)
        top.addWidget(self.count)
        mid.addLayout(top)
        self.next = QLabel("")
        self.next.setObjectName("boardNext")
        self.next.setWordWrap(True)
        from PySide6.QtWidgets import QSizePolicy
        self.next.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.next.setMinimumWidth(120)
        mid.addWidget(self.next)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(6)
        mid.addWidget(self.progress)
        self.chips = QHBoxLayout()
        self.chips.setSpacing(6)
        self._chips = {}
        chipRow = QHBoxLayout()
        chipRow.addLayout(self.chips)
        chipRow.addStretch(1)
        mid.addLayout(chipRow)
        outer.addLayout(mid, 1)
        btns = QVBoxLayout()
        btns.setSpacing(6)
        self.captureBtn = QPushButton("Capture")
        self.captureBtn.setObjectName("primaryButton")
        self.captureBtn.setIcon(icons.icon("run"))
        self.captureBtn.setToolTip("Take this job's picture and inspect it (F5)")
        self.captureBtn.setMinimumWidth(170)
        self.captureBtn.clicked.connect(self.captureRequested)
        self.undoBtn = QPushButton("Undo last job")
        self.undoBtn.setToolTip("The board was placed the wrong way: delete the last job's "
                                "picture and result, and take that job again")
        self.undoBtn.clicked.connect(self.undoRequested)
        self.cancelBtn = QPushButton("Cancel board")
        self.cancelBtn.setToolTip("Stop this board without finishing it: no XML is written, "
                                  "and the next barcode can be scanned")
        self.cancelBtn.clicked.connect(self.cancelRequested)
        for b in (self.captureBtn, self.undoBtn, self.cancelBtn):
            b.setAutoDefault(False)
            b.setFocusPolicy(Qt.NoFocus)      # scanner keys keep going to the barcode bar
            btns.addWidget(b)
        outer.addLayout(btns)
        self.hide()

    def _set_chips(self, cycle):
        if [j["pid"] for j in cycle.jobs] != list(self._chips):
            while self.chips.count():
                w = self.chips.takeAt(0).widget()
                if w is not None:
                    w.deleteLater()
            self._chips = {}
            for j in cycle.jobs:
                c = QLabel()
                c.setProperty("badge", True)
                self.chips.addWidget(c)
                self._chips[j["pid"]] = c
        for i, j in enumerate(cycle.jobs):
            st = cycle.state_of(j["pid"])
            c = self._chips[j["pid"]]
            c.setText("%s %d. %s" % (self.MARK[st], i + 1, j["name"]))
            c.setToolTip(self.SAYS[st])
            theme.set_tone(c, self.TONE[st])

    def show_cycle(self, cycle, busy=False):
        """The board as it is now. busy: an inspection is running."""
        n, k = cycle.total, cycle.taken
        self.title.setText("Board %s" % cycle.label)
        self.count.setText("Pictures %d / %d" % (k, n))
        self.progress.setRange(0, max(1, n))
        self.progress.setValue(k)
        self._set_chips(cycle)
        cur = cycle.current()
        if cycle.done:
            v = cycle.verdict()
            tone = "pass" if v == "PASS" else "fail"
            bad = [j["name"] for j in cycle.jobs if cycle.state_of(j["pid"]) == "fail"]
            self.next.setText("ACCEPT  -  every job passed" if v == "PASS" else
                              "REJECT  -  rejected: %s" % ", ".join(bad))
            theme.set_tone(self, tone)
            self.spinner.spin(False, tone)
            self.count.setText("Pictures %d / %d  -  %s" % (
                n, n, "scan the next board" if cycle.code else "Run for the next board"))
        elif cycle.busy:
            self.next.setText("Job %d of %d: %s  -  taking the picture and inspecting..." % (
                cycle.index + 1, n, cycle.name_of(cycle.capturing)))
            theme.set_tone(self, "idle")
            self.spinner.spin(True)
        else:
            self.next.setText("Job %d of %d: %s  -  place the board for this job, "
                              "then Capture" % (cycle.index + 1, n, cur["name"]))
            theme.set_tone(self, "idle")
            self.spinner.spin(True)
        open_ = not cycle.done
        self.captureBtn.setText("Capture %s" % cur["name"] if cur is not None else "Capture")
        self.captureBtn.setEnabled(open_ and not cycle.busy and not busy)
        can_undo = cycle.can_undo() and not busy
        self.undoBtn.setEnabled(can_undo)
        self.undoBtn.setText("Undo %s" % cycle.jobs[cycle.index - 1]["name"]
                             if cycle.can_undo() else "Undo last job")
        self.cancelBtn.setEnabled(open_ and not cycle.busy)
        for b in (self.captureBtn, self.undoBtn, self.cancelBtn):
            b.setVisible(open_)
        self.show()

    def cancelled(self, code):
        self.spinner.spin(False)
        self.title.setText("Board %s" % code)
        self.next.setText("Board %s cancelled  -  scan the next board" % code)
        theme.set_tone(self, "idle")
        for b in (self.captureBtn, self.undoBtn, self.cancelBtn):
            b.setVisible(False)
