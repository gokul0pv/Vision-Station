"""Records Vision Station's settings windows for crates/vs-win-settings.

    .check/qt/bin/python tools/record_win_settings.py <Python app's folder> <out folder> cases|pictures [seed] [sessions]

cases: the real dialogs, offscreen, with made-up settings, camera, light and
main window: random changes, buttons, Restore defaults, Apply and reload.
After every step it writes down every control of every page that is different
(text, value, limits, choices, on, enabled, shown, hint, tone), what was kept in
the settings, and what the main window was told. pictures: each page, light
and dark."""
import json
import os
import random
import re
import sys
import tempfile

os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, os.path.abspath(sys.argv[1]))
OUT, PART = os.path.abspath(sys.argv[2]), sys.argv[3]
SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 1223
MANY = int(sys.argv[5]) if len(sys.argv) > 5 else 40
STEPS = 110
os.makedirs(OUT, exist_ok=True)
TYPED = tempfile.TemporaryDirectory()
os.chdir(TYPED.name)    # Apply makes the folders typed in, "FIC" and "C:/pictures" too
R = random.Random(SEED)

from PySide6 import QtWidgets as W
from PySide6.QtGui import QFont, QFontDatabase
app = W.QApplication([])
for w in ("Regular", "Medium", "SemiBold", "Bold"):
    QFontDatabase.addApplicationFont(os.path.join(os.path.abspath(sys.argv[1]), "assets/fonts/Inter-%s.ttf" % w))
app.setFont(QFont("Inter"))

from vision_station.core import advanced, barcode, system_profile, xml_report
from vision_station.hardware import camera as cam_mod, firewall, light as L
from vision_station.ui import barcode_panel as B, design, main_window as V, settings_dialog as D
from vision_station.ui.accent_picker import AccentPicker, WINDOWS_COLOURS
clone = lambda v: json.loads(json.dumps(v))


class QS:
    def __init__(self, d):
        self.d = dict(d)

    def value(self, k, default=None):
        return self.d.get(k, default)

    def setValue(self, k, v):
        self.d[k] = v

    def sync(self):
        pass


def plain(v):
    """A kept value: JSON text opened, times left out."""
    if isinstance(v, str) and v[:1] in "{[":
        try:
            return json.loads(v)
        except ValueError:
            pass
    return v


def no_time(t):
    t = re.sub(r"\d{4}-\d\d-\d\d", "<date>", t)
    return re.sub(r"\d\d:\d\d:\d\d", "<time>", t).replace("\u00a0", " ")


# ---------------------------------------------------------------- a page as data
def words(q):
    t = q.text()
    if q.objectName() == "mono":
        for a, b in (("<br>", "\n"), ("&nbsp;", " "), ("&rarr;", "\u2192"), ("&lt;", "<"), ("&gt;", ">"), ("&amp;", "&")):
            t = t.replace(a, b)
    return no_time(t)


def tone(q):
    t = q.property("tone")
    return "" if t in (None, "idle") else t


def width(q):
    return q.maximumWidth() if q.maximumWidth() < 5000 else 0


def cell(q, caption=""):
    d = {"en": q.isEnabled(), "tip": q.toolTip(), "cap": caption}
    if isinstance(q, AccentPicker):
        return dict(d, k="colour", text=q.colour(), items=list(q._recent), blocked=q._blocked, by=q._blocked_by, tip="")
    if isinstance(q, (W.QSpinBox, W.QDoubleSpinBox)):
        dec = q.decimals() if isinstance(q, W.QDoubleSpinBox) else 0
        return dict(d, k="number", v=q.value(), lo=q.minimum(), hi=q.maximum(), dec=dec, step=q.singleStep(), unit=q.suffix(),
                    special=q.specialValueText(), w=width(q))
    if isinstance(q, W.QComboBox):
        return dict(d, k="choice", items=[q.itemText(i) for i in range(q.count())], i=q.currentIndex(), text=q.currentText(), edit=q.isEditable(), w=width(q))
    if isinstance(q, W.QLineEdit):
        return dict(d, k="text", text=q.text(), holder=q.placeholderText(), w=width(q), mono=q.objectName() == "monoField")
    if isinstance(q, W.QPlainTextEdit):
        return dict(d, k="area", text=q.toPlainText())
    if isinstance(q, W.QRadioButton):
        return dict(d, k="radio", text=q.text(), on=q.isChecked())
    if isinstance(q, W.QCheckBox):
        return dict(d, k="switch", on=q.isChecked())
    if isinstance(q, W.QPushButton):
        return dict(d, k="button", text=q.text(), on=q.isChecked(), w=q.minimumWidth() if q.minimumWidth() > 90 else 0)
    if isinstance(q, W.QLabel):
        look = {"mono": "mono", "rowHelp": "help", "statusLine": "status"}.get(q.objectName(), "plain")
        return dict(d, k="words", text=words(q), tone=tone(q), look=look)
    raise TypeError(type(q))


LEAF = (AccentPicker, W.QAbstractSpinBox, W.QComboBox, W.QLineEdit, W.QPlainTextEdit, W.QAbstractButton, W.QLabel)


def inside(it):
    """Layout or widget -> the controls in it, in order."""
    if isinstance(it, W.QGridLayout):
        return [cell(it.itemAtPosition(1, i).widget(), it.itemAtPosition(0, i).widget().text()) for i in range(4)]
    if isinstance(it, W.QLayout):
        out = []
        for i in range(it.count()):
            x = it.itemAt(i)
            if x.widget() or x.layout():
                out += inside(x.widget() or x.layout())
        return out
    return [cell(it)] if isinstance(it, LEAF) else inside(it.layout())


def group(w):
    out = {"title": "", "footer": "", "rows": []}
    for q in w.findChildren(W.QLabel):
        if q.objectName() == "groupTitle":
            out["title"] = q.text()
        if q.objectName() == "groupFooter":
            out["footer"] = q.text()
    box = [q for q in w.findChildren(W.QFrame) if q.objectName() == "formGroup"][0]
    for i in range(box.layout().count()):
        row = box.layout().itemAt(i).widget()
        if row.objectName() == "formRowSep":
            continue
        lay, d = row.layout(), {"label": "", "help": "", "wide": True, "shown": not row.isHidden()}
        first = 0
        if hasattr(row, "label"):
            t = lay.itemAt(0).layout()
            d.update(label=t.itemAt(0).widget().text(), help=t.itemAt(1).widget().text() if t.count() > 1 else "", wide=False)
            first = 1
        d["cells"] = [c for k in range(first, lay.count()) for c in inside(lay.itemAt(k).widget() or lay.itemAt(k).layout())]
        out["rows"].append(d)
    return out


def groups_in(lay):
    out = []
    for i in range(lay.count()):
        w = lay.itemAt(i).widget()
        if isinstance(w, B.BarcodeForm):
            out += groups_in(w.layout())
        elif w is not None and any(q.objectName() == "formGroup" for q in w.findChildren(W.QFrame)):
            out.append(group(w))
    return out


def page(p):
    label = lambda n: [q.text() for q in p.findChildren(W.QLabel) if q.objectName() == n][0]
    return {"title": label("prefTitle"), "sub": label("prefSubtitle"), "restore": p.restoreBtn.isEnabled(), "groups": groups_in(p.lay)}


def flat(v, at="", out=None):
    out = {} if out is None else out
    if isinstance(v, dict):
        for k, x in v.items():
            flat(x, at + "/" + k, out)
    elif isinstance(v, list) and any(isinstance(x, dict) for x in v):
        out[at + "/n"] = len(v)
        for i, x in enumerate(v):
            flat(x, "%s/%d" % (at, i), out)
    else:
        out[at] = v
    return out


# ---------------------------------------------------------------- made-up surroundings
class Lamp:
    """The application's light, in any state."""
    def __init__(self, cfg):
        self.cfg, self.enabled, self.error, self.ctl, self.lit, self.is_on, self.sent_level, self._level = cfg, False, "", None, None, None, None, 255

    def level(self):
        return self._level

    def change(self):
        self.enabled = R.random() < .7
        self.error = R.choice(["", "", "", "Light on COM3 does not answer"])
        self.ctl = R.choice([None, 1, 1])
        self.lit, self.is_on = R.choice([None, True, False]), R.choice([None, True, False])
        self.sent_level, self._level = R.choice([None, 0, 80, 255]), R.randint(0, 255)
        self.port = R.choice(["COM3", "COM7"])

    def now(self):
        return dict(enabled=self.enabled, error=self.error, connected=self.ctl is not None, port=self.cfg.get("port", ""), lit=self.lit,
                    is_on=self.is_on, sent=self.sent_level, level=self._level)

    def configure(self, c):
        self.cfg = dict(self.cfg, **c)
        self.enabled = bool(c.get("enabled") and c.get("port"))    # Light.enabled

    def hold(self, why):
        pass

    release = hold

    def test(self, on):
        if self.fails:
            raise L.LightError(self.fails)

    def send_level(self, v):
        return True


class Handle:
    """A shared camera."""
    def __init__(self):
        self.backend, self.last_error, self.d, self.ip, self.rt = None, "", None, None, None

    def is_alive(self):
        return True

    def describe(self):
        return self.d

    def call(self, f):
        return f(self)

    def store_ip(self):
        if isinstance(self.ip, str):
            raise RuntimeError(self.ip)
        return self.ip

    def balance_ratios(self):
        return self.rt

    def stop(self):
        pass


class Tick:
    def __init__(self, on):
        self.on, self.told = on, None

    def isChecked(self):
        return self.on

    def setChecked(self, on):
        self.on = on
        self.told(["parallel", on])


class Main:
    """The main window, as the settings know it."""
    def __init__(self, qs, state, spec):
        self.qs, self.told, self.spec = qs, [], spec
        self.advanced, self.aParallel = state["advanced"], Tick(state["parallel"])
        self.aParallel.told = self.told.append
        self.station = type("Station", (), {})()
        self.station.light, self.station.running, self.station.continuous = Lamp(L.load(qs)), False, False

    def _settings(self):
        return self.qs

    def glass_on(self):
        return V.QuickBuild.glass_on(self)

    def set_glass(self, on):
        self.told.append(["glass", on])
        self.qs.setValue("glass", bool(on))

    def set_theme(self, k):
        self.told.append(["theme", k])
        self.qs.setValue("theme", k)

    def set_advanced(self, on):
        self.told.append(["advanced", on])
        self.advanced = on
        self.qs.setValue("advanced", on)

    ADVANCED_KEY = V.QuickBuild.ADVANCED_KEY

    def advanced_training_on(self):
        return V.QuickBuild.advanced_training_on(self)

    def set_advanced_training(self, on):
        self.told.append(["training", on])
        self.qs.setValue(self.ADVANCED_KEY, bool(on))

    def advanced_model_size(self):
        return V.QuickBuild.advanced_model_size(self)

    def set_advanced_model_size(self, s):
        self.told.append(["size", s])
        self.qs.setValue("advanced_training/model", s)

    def vivid_pictures(self):
        return V.QuickBuild.vivid_pictures(self)

    def check_installation(self):
        self.told.append(["check"])

    def _output_spec_holder(self):
        if self.spec is None:
            raise KeyError(None)
        return self.spec, lambda: None

    def comms_settings(self):
        return V.QuickBuild.comms_settings(self)

    def _start_line(self):
        pass

    def communication(self, **k):
        return V.QuickBuild.communication(self, **k)

    def result_output(self, **k):
        return V.QuickBuild.result_output(self, **k)

    def apply_light(self, v, save=True):
        """The original: with the light on it switches the camera's automatic
        exposure, gain and white balance off, in the settings too."""
        self._light_saver = True
        return V.QuickBuild.apply_light(self, v, save)

    def hold_exposure(self, index=0):
        return V.QuickBuild.hold_exposure(self, index)

    def _keep_camera_balance(self, index=0):
        return V.QuickBuild._keep_camera_balance(self, index)

    def _camera_note(self, text):
        pass

    def statusBar(self):
        return type("Bar", (), {"showMessage": lambda *_: None})()

    def apply_barcode(self, v, save=True):
        pass

    def apply_xml(self, v, save=True):
        pass

    def show_live_camera(self, i):
        self.told.append(["live", i])

    def toggle_operator_mode(self):
        self.told.append(["operator"])

    def set_supervisor_password(self, p=None):
        self.told.append(["password", p])


def num(lo, hi, dec=0):
    v = R.uniform(lo - (hi - lo) * .05, hi + (hi - lo) * .05)
    if R.random() < .5:
        v = R.choice([lo, hi, lo + 1, v / 100])
    return round(v, R.choice([dec, dec + 1])) if dec else int(v)


def camera_kept():
    s = {"address": R.choice(["", "192.168.3.6", " 24011234 "]), "auto_exposure": R.random() < .3, "exposure_ms": num(0.01, 200, 3), "auto_gain": R.random() < .3,
         "gain_db": num(0, 40, 1), "auto_white_balance": R.random() < .5, "pixel_format": R.choice(["auto", "Mono8", "BayerRG8", ""]), "gamma": R.choice([None, 1.0, .455]),
         "black_level": R.choice([None, 0.0, 64.0]), "frame_rate": R.choice([0.0, 12.5, 2000.0]), "trigger": R.choice(["free", "hardware", "odd"]),
         "trigger_source": R.choice(["Line1", "Line3", "Software", ""]), "trigger_edge": R.choice(["RisingEdge", "FallingEdge", "AnyEdge"]),
         "trigger_delay_us": R.choice([0.0, 250.0]), "roi": R.choice([None, "full", [0, 0, 640, 480], [16, 8, 0, 0], [100, 50, 5000, 3000]]),
         "reverse_x": R.random() < .3, "reverse_y": R.random() < .3, "rotation": R.choice([0.0, 90.0, 180.0, 270.0, 359.7, -2.5, 12.34]),
         "packet_size": R.choice([0, 1500, 9000]), "inter_packet_delay": R.choice([0, None, 700]), "heartbeat_ms": R.choice([0, 3000]),
         "neutral_balance": R.random() < .3, "balance_red": R.choice([0.0, 1.25, 1.5555]), "balance_blue": R.choice([0.0, 1.875, 20.0])}
    for k in list(s):
        if R.random() < .15:
            del s[k]
    return s


def described():
    rng = lambda lo, hi, v=None, **k: dict({"min": lo, "max": hi, "value": lo if v is None else v}, **k)
    d = {"info": {"model": "acA5472-5gc", "serial": "24011234"}, "exposure_us": rng(R.choice([10.0, 35.0]), R.choice([1e6, 1e7, 5e8])),
         "gain": rng(R.choice([0.0, 36]), R.choice([24.01, 512])), "gain_unit": R.choice(["raw", "db"]), "pixel_format": {"value": "BayerRG8", "options": ["Mono8", "BayerRG8", "YUV422Packed"]},
         "trigger_source": {"options": R.choice([["Line1", "Line2"], ["Software", "Line1"], []])}, "trigger_activation": {"options": R.choice([["RisingEdge", "FallingEdge"], ["LevelHigh"]])},
         "width_max": R.choice([5472, 2448]), "height_max": 3648, "offset_x": {"value": 0}, "offset_y": {"value": 8}, "width": {"value": 5472}, "height": {"value": 3648},
         "black_level": rng(0, 255), "gamma": rng(0, 3.99902), "frame_rate": rng(.1, R.choice([5.04, 100000.0])), "packet_size": rng(220, 9000),
         "resulting_frame_rate": {"value": R.choice([5.04, 0, 12.25])}, "ip": address()}
    for k in list(d):
        if R.random() < .15:
            d[k] = None if R.random() < .5 or k in ("info",) else d.pop(k)
    return {k: v for k, v in d.items() if v is not None}


def address():
    keeps = R.random() < .5
    return {"current_ip": "192.168.3.6", "current_mask": "255.255.255.0", "stored_ip": "192.168.3.6" if keeps else "10.0.0.9", "stored_mask": "255.255.255.0" if keeps else "255.255.0.0",
            "stored_on": keeps or R.random() < .5, "keeps_current": keeps}


WORDS = ["", "FIC", " fic ", "FIC12345678", "abc", "C:/pictures", "/tmp/vs-win-settings/a", "a & <b>", "OK", "NG", "PASS", "\u00e4\u00f6"]
LAYOUTS = [xml_report.DEFAULT_TEMPLATE, xml_report.DEFAULT_TEMPLATE + "\n\n", "", "  ", "<A>{SerialNo}</A>", "<A n='{JobCount}'>{each job}<J n='{JobName}'>{JobResult}</J>{end}</A>",
           "<A>{Nothing}</A>", "<A>{each job}</A>", "<A><Date>{Date}</Date><T>{Time}</T>{Result}</A>"]
XML_SAID = re.compile(r"(not well-formed XML: ).*", re.S)


def kept():
    q = {}
    if R.random() < .8:
        q["camera0/settings"] = json.dumps(camera_kept())
    if R.random() < .4:
        q.update({"camera0/exposure_ms": num(.1, 90, 3), "camera0/gain": num(0, 20, 1), "camera0/auto_exposure": R.choice([True, False, "true", "false"])})
    if R.random() < .4:
        q["camera2/settings"] = json.dumps(camera_kept())
    if R.random() < .8:
        r = dict(D.RESULT_DEFAULTS, folder=R.choice(["", "/tmp/vs-win-settings/results"]), which=R.choice(["all", "fail", "pass", "?"]), annotated=R.random() < .5, original=R.random() < .5,
                 clean_good=R.random() < .5, marked_good=R.random() < .5, marked_ng=R.random() < .5, format=R.choice(["avif", "jpg", "png"]), quality=R.choice([55, 90, 97, 20]),
                 format_v=R.choice([2, 2, 1]), labels=R.choice([True, False, "failed"]), banner=R.random() < .5, ok_colour=R.choice(["#1F6FFF", "#107c10", "bad", None]),
                 ng_colour=R.choice(["#FF2A2A", "#1F6FFF", "#107C10"]), line_scale=R.choice([1.0, .5, 1.25, 2.4, 9, 3.0]), ok_tags=R.random() < .5)
        for k in list(r):
            if R.random() < .15:
                del r[k]
        q["results/saving"] = json.dumps(r)
    if R.random() < .8:
        b = dict(barcode.DEFAULTS, enabled=R.random() < .6, prefix=R.choice(["", "FIC", "fic"]), length=R.choice([0, 11, 5]), match_case=R.random() < .5, auto_run=R.random() < .5,
                 one_job_at_a_time=R.random() < .5, mode=R.choice(["manual", "auto"]), auto_port=R.choice(["", "COM4", "COM9"]), auto_baud=R.choice([0, 9600, 115200, 1200]),
                 auto_parity=R.choice(["", "N", "E"]), auto_read_ms=R.choice([1000, 300, 50]), auto_trigger=R.choice(["button", "always"]), auto_scan_s=R.choice([10, 5, 500]),
                 auto_found=R.choice([[], ["COM4", 115200, "E"]]))
        q["barcode/settings"] = json.dumps(b)
    if R.random() < .8:
        q["xml/settings"] = json.dumps(dict(xml_report.DEFAULTS, enabled=R.random() < .6, pickup_folder=R.choice(["", "/tmp/vs-win-settings/p"]), archive_folder=R.choice(["", "/tmp/vs-win-settings/q"]),
                                            keep_days=R.choice([90, 10, 105, 135, 365]), template=R.choice(["", "", LAYOUTS[4], LAYOUTS[5]]), pass_word=R.choice(["PASS", "OK", ""])))
    if R.random() < .8:
        q["light/settings"] = json.dumps(dict(L.DEFAULTS, port=R.choice(["", "COM3", "COM12"]), always_on=R.random() < .5, set_brightness=R.random() < .5, brightness=[R.randint(0, 255)] * 4,
                                              auto=R.random() < .5, on_close=R.choice(["keep", "on"]), channels=R.choice([1, 2, 4]), on_before_ms=R.choice([150, 80]), target_percent=40, home_port="COM3",
                                              job_levels=R.choice([{}, {"side_a": 90}])))
    for k, v in (("theme", ["system", "light", "dark"]), ("glass", [True, False]), ("advanced_training/use", [True, False]), ("advanced_training/model", ["small", "26-large", "xlarge", "odd"]),
                 ("vivid_pictures", [True, False])):
        if R.random() < .6:
            q[k] = R.choice(v)
    return q


NAMED = {}


def named(p):
    """The page's controls a user can change, by Python's name."""
    t = getattr(p, "form", p)
    skip = {"restoreBtn", "folder", "whereLabel"} if t is not p else {"restoreBtn"}
    return {k: q for k, q in vars(t).items() if isinstance(q, LEAF) and not isinstance(q, W.QLabel) and k not in skip}


def unnamed(p, k):
    """Buttons Python keeps no name for."""
    b = lambda text, n=0: [q for q in p.findChildren(W.QPushButton) if q.text() == text][n]
    return {"general": lambda: {"check": b("Check installation...")}, "results": lambda: {"resetLook": b("Restore default colours and lines")}}.get(k, dict)()


def cases():
    out = open(os.path.join(OUT, "cases.jsonl"), "w")
    write = lambda v: out.write(json.dumps(v) + "\n")
    V.apply_camera_settings = lambda i, s: None
    V.open_camera = lambda i: type("Webcam", (Handle,), {"__init__": lambda h: (Handle.__init__(h), setattr(h, "backend", "opencv"))[0]})()
    question = {}

    def ask(_p, title, text, *_a):
        question.update(title=title, text=text)
        return W.QMessageBox.Yes if question["yes"] else W.QMessageBox.No
    W.QMessageBox.question = ask
    ports = {}
    L.list_ports = lambda: ports["v"]
    B.serial_ports = lambda: [p[0] for p in ports["v"]]
    cam_mod.balance_on_white = lambda call, grab, dim=None: (True, "")
    V.balance_under_light = lambda lt, call, grab: (True, "")
    need = {"v": False}
    firewall.should_offer = lambda: need["v"]
    firewall.program = lambda: "C:/vs.exe"
    pc = {}
    advanced.can_train = lambda: pc["train"]
    system_profile.current = lambda: (None, None)
    system_profile.describe = lambda a, b: "This PC"
    n = 0
    for _s in range(MANY):
        ports["v"] = R.choice([[], [("COM3", "USB Serial Port (COM3)"), ("COM4", "Scanner")], [("COM7", "")]])
        pc["train"] = R.choice([(True, "Vision on Rust on RTX (8 GB)"), (False, "no graphics card with 4 GB or more")])
        need["v"] = R.random() < .3
        qs = QS(kept())
        begin = {k: plain(v) for k, v in qs.d.items()}
        state = {"advanced": R.random() < .5, "parallel": R.random() < .5}
        spec = R.choice([None, {}, {"output": {"folder": "out", "show": False, "only_failures": True}, "comms": {"enabled": False, "port": 4000}}])
        qb = Main(qs, state, clone(spec))
        qb.station.light.change()
        lamp = qb.station.light
        now = lamp.now()
        dlg = D.SettingsDialog(None, qs, open_camera=lambda i: handle["v"], on_camera=lambda i, s: None, on_results=lambda d: None, page=R.choice([p[0] for p in D.PAGES] + ["nothing"]), qb=qb)
        handle = {"v": Handle()}
        pages = {k: dlg._pages[k] for k, _t, _i in D.PAGES}
        before = {}

        def look():
            nonlocal before
            f = {}
            for i, k in enumerate(pages):
                flat(page(pages[k]), "/%d" % i, f)
            for k, v in list(f.items()):
                if isinstance(v, str):
                    f[k] = XML_SAID.sub(r"\1...", v)
            f["/page"] = dlg.current_page()
            diff = {k: v for k, v in f.items() if k not in before or before[k] != v or type(before[k]) is not type(v)}
            diff.update({k: None for k in before if k not in f and before[k] is not None})
            before = {**f, **{k: None for k in before if k not in f}}
            return diff
        write({"session": _s, "ports": ports["v"], "train": pc["train"], "firewall": need["v"], "kept": begin, "state": state, "spec": spec, "light": now, "see": look()})

        def step(op, **k):
            nonlocal n
            n += 1
            write(dict(k, op=op, light=lamp.now(), told=qb.told[:], see=look(), kept={k: plain(v) for k, v in qs.d.items()}, spec=clone(qb.spec),
                       have={k: lamp.cfg.get(k) for k in L.KEPT}))
            del qb.told[:]
        for _ in range(STEPS):
            key = R.choice(list(pages))
            p = pages[key]
            what = R.random()
            if what < .72:
                q = {**named(p), **unnamed(p, key)}
                for no in ("findBtn", "connectBtn", "liveBtn", "fwBtn", "keepIpBtn", "wbOnce", "resetColour", "openBtn", "onBtn", "offBtn", "resetBtn" if key != "xml" else "", "expBrowse"):
                    q.pop(no, None)
                q = {k: w for k, w in q.items() if w.isEnabled()}
                if not q:
                    continue
                name = R.choice(sorted(q))
                w, e = q[name], {}
                if isinstance(w, AccentPicker):
                    e = {"colour": R.choice(list(WINDOWS_COLOURS) + ["#1F6FFF", "#FF2A2A"] * 8)}
                    w._pick(e["colour"])
                elif isinstance(w, W.QAbstractSpinBox):
                    v = num(w.minimum(), w.maximum(), w.decimals() if isinstance(w, W.QDoubleSpinBox) else 0)
                    e = {"number": v}
                    w.setValue(v)
                elif isinstance(w, W.QComboBox):
                    if w.isEditable() and R.random() < .5 or not w.count():
                        if not w.isEditable():
                            continue
                        e = {"text": R.choice(["COM5", " COM3 ", "Line4", "", "COM3   x"])}
                        w.setEditText(e["text"])
                    else:
                        e = {"pick": R.randrange(w.count())}
                        w.setCurrentIndex(e["pick"])
                elif isinstance(w, W.QLineEdit):
                    e = {"text": R.choice(WORDS)}
                    w.setText(e["text"])
                elif isinstance(w, W.QPlainTextEdit):
                    e = {"text": R.choice(LAYOUTS)}
                    w.setPlainText(e["text"])
                elif isinstance(w, W.QRadioButton):
                    e = {"on": True}
                    w.setChecked(True)
                elif isinstance(w, W.QCheckBox):
                    e = {"on": R.random() < .5}
                    w.setChecked(e["on"])
                else:
                    e = {"click": True}
                    w.click()
                step("edit", page=key, id=name, e=e)
            elif what < .76 and key != "security":
                question["yes"] = R.random() < .8
                p.ask_restore()
                step("restore", page=key, title=question["title"], text=question["text"], yes=question["yes"])
            elif what < .80:
                lamp.change()
                dlg.reload(key)
                step("reload", page=key)
            elif what < .87:
                lamp.change()
                ok = dlg.apply()
                step("apply", ok=ok)
            elif what < .93:
                c = dlg.cameraPage
                handle["v"] = h = Handle()
                k = R.randrange(7)
                if k == 0:
                    c.connect_camera()
                    c._poll.stop()
                    step("connect")
                elif k == 1:
                    c.connect_camera()
                    h.backend, h.d = R.choice([("pylon", described()), ("pylon", described()), ("opencv", None)])
                    c._check_connected()
                    step("connected", backend=h.backend, d=h.d)
                elif k == 2:
                    c.connect_camera()
                    h.is_alive, h.last_error = (lambda: False), R.choice(["", "no camera at 192.168.3.6"])
                    c._check_connected()
                    step("not_opened", error=h.last_error)
                elif k == 3:
                    got = R.choice([[], "boom", [{"model": "acA", "serial": "1", "ip": "10.0.0.2"}, {"model": "acB", "serial": "22", "ip": ""}]])

                    def devices():
                        if isinstance(got, str):
                            raise RuntimeError(got)
                        return got
                    cam_mod.list_devices = devices
                    c._menu = None
                    c.find_cameras()
                    m = [a.text() for a in c._menu.actions()] if c._menu else []
                    i = R.randrange(len(m)) if m else None
                    if m:
                        c._menu.actions()[i].trigger()
                    step("found", got=got, menu=m, i=i)
                elif k == 4:
                    h.backend, h.ip = "pylon", R.choice([None, "no such setting", address()])
                    c.handle = h
                    c.keep_ip()
                    step("stored", ip=h.ip)
                elif k == 5:
                    ok = R.random() < .5
                    firewall.allow = lambda: ok
                    c.allow_firewall()
                    step("allowed", ok=ok)
                else:
                    save, busy = R.random() < .5, R.random() < .2
                    qb.station.running = busy
                    h.backend, h.rt = "pylon", {"Red": R.uniform(.8, 2), "Green": 1.0, "Blue": R.uniform(.8, 2)}
                    c.handle = R.choice([None, h, h])
                    is_open = c.handle is not None
                    if R.random() < .7:
                        c.address.setText((D.load_camera_settings(qs, c.slot.value()) or cam_mod.CameraSettings()).address)
                    at = c.address.text()
                    c._balance_once(save=save)
                    qb.station.running = False
                    step("balance", save=save, busy=busy, open=is_open, address=at, red=h.rt["Red"], blue=h.rt["Blue"])
            elif what < .96:
                lp = dlg.lightPage
                k = R.randrange(2)
                if k:
                    port = R.choice([None, "COM3", "COM11"])
                    ctl, lamp.ctl = lamp.ctl, None
                    L.find_port = lambda: port
                    lp.find()
                    lamp.ctl = ctl
                    step("light_found", port=port)
                else:
                    on, lamp.fails = R.random() < .5, R.choice(["", "", "no answer from COM3"])
                    lp.test(on)
                    step("tested", on=on, error=lamp.fails, port=lamp.cfg["port"])
            else:
                t = R.choice(["", "Scanner on COM4, 115200 baud", "Looking for the scanner..."])
                dlg.barcodePage.form.show_auto_state(t)
                step("scanner", text=t)
        dlg.deleteLater()
        app.processEvents()
    # numbers as Qt rounds them
    q = W.QDoubleSpinBox()
    q.setRange(-1e6, 1e6)
    rounds = []
    for _ in range(3000):
        d = R.randrange(4)
        q.setDecimals(d)
        v = R.choice([R.uniform(-50, 50), R.randrange(-4000, 4000) / 8, R.randrange(-9999, 9999) / 2000, R.uniform(-9e5, 9e5)])
        q.setValue(v)
        rounds.append([v, d, q.value()])
    write({"rounds": rounds})
    out.close()
    print("%d sessions, %d steps" % (MANY, n))


def pictures():
    from vision_station.ui import theme
    qs = QS({"barcode/settings": json.dumps(dict(barcode.DEFAULTS, enabled=True, prefix="FIC", length=11, mode="auto")), "results/saving": json.dumps(dict(D.RESULT_DEFAULTS, folder="/pictures")),
             "xml/settings": json.dumps(dict(xml_report.DEFAULTS, enabled=True, pickup_folder="/xml"))})
    advanced.can_train = lambda: (True, "Vision on Rust on RTX 5060 (8 GB)")
    system_profile.current = lambda: (None, None)
    system_profile.describe = lambda a, b: "Processor: i7, 28 threads, 32 GB memory\nGraphics: RTX 5060, 8 GB\nNetworks run on: CPU"
    L.list_ports = lambda: [("COM3", "USB Serial Port (COM3)")]
    B.serial_ports = lambda: ["COM3", "COM4"]
    for mode in ("light", "dark"):
        theme.apply(app, mode)
        qb = Main(qs, {"advanced": True, "parallel": False}, {"output": {"folder": "results", "show": True}, "comms": {"enabled": True, "port": 3000, "broadcast": True}})
        dlg = D.SettingsDialog(None, qs, qb=qb)
        dlg.resize(900, 700)
        dlg.show()
        for k, _t, _i in D.PAGES:
            p = dlg.show_page(k)
            for part in range(3):
                bar = p.verticalScrollBar()
                bar.setValue(part * 600)
                if part and bar.value() == (part - 1) * 600:
                    break
                for _ in range(4):
                    app.processEvents()
                dlg.grab().save(os.path.join(OUT, "py-%s-%d-%s.png" % (k, part, mode)))
                if bar.value() == bar.maximum():
                    break
        dlg.xmlPage.editBtn.setChecked(True)
        dlg.show_page("xml").verticalScrollBar().setValue(300)
        for _ in range(4):
            app.processEvents()
        dlg.grab().save(os.path.join(OUT, "py-xmleditor-%s.png" % mode))
        dlg.close()
        b = B.BarcodeDialog(None, barcode.load(qs), lambda v: None, "/pictures")
        c = V.CommunicationDialog(None, {"enabled": True, "port": 3000, "broadcast": True})
        for w, name in ((b, "barcodedialog"), (c, "communication")):
            w.show()
            for _ in range(4):
                app.processEvents()
            w.grab().save(os.path.join(OUT, "py-%s-%s.png" % (name, mode)))
            w.close()


{"cases": cases, "pictures": pictures}[PART]()
