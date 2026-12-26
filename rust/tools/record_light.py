"""Records the light, the barcode scanner and the firewall rule of the Python
app, for crates/vs-light/tests/agree.rs.

    .check/qt/bin/python tools/record_light.py <Python app's folder> <out folder> [sessions] [seed]
    ... <Python app's folder> <out folder> ai [seed] <recorded parts folder>

The second form records ai.jsonl alone: tuning with the app's own networks
judging, on boards tools/record_parts.py made (its set "pieces").

Time stands still here and moves only when something waits. Every call to a
serial port goes on a tape - when, what, the answer, how long it took - which
the Rust ports play back: another call, or the same at another moment, is a
difference."""
import base64
import contextlib
import io
import json
import os
import random
import sys
import threading
import time as real_time
import types

os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, os.path.abspath(sys.argv[1]))
AI = sys.argv[3:4] == ["ai"]
OUT, N = sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 and not AI else 260
if AI:
    PARTS = os.path.join(os.path.abspath(sys.argv[5]), "pieces")
    HOME = os.path.join(PARTS, "home")
    os.environ.update(VS_PART_MODEL=os.path.join(HOME, "models", "parts", "parts_general.onnx"), VS_BACKBONE=os.path.join(HOME, "backbone.onnx"),
                      VS_OCR_MODELS=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "ocr"), VS_DEVICE="CPU")
    from vision_station import paths
    paths.MODELS = os.path.join(HOME, "models")
import cv2
import numpy as np
from PySide6.QtCore import QCoreApplication

app = QCoreApplication([])
R = random.Random(int(sys.argv[4]) if len(sys.argv) > 4 else 1223)


# ---------------------------------------------------------------- time
class Clock:
    def __init__(self):
        self.now, self.n, self.later = 100.0, 0, []

    def at(self, t, fn):
        self.n += 1
        e = [t, self.n, fn]
        self.later.append(e)
        return e

    def step(self, end):
        due = [e for e in self.later if e[0] <= end]
        if not due:
            self.now = max(self.now, end)
            return False
        e = min(due, key=lambda e: e[:2])
        self.later.remove(e)
        self.now = max(self.now, e[0])
        e[2]()
        return True

    def sleep(self, s):
        end = self.now + s
        while self.step(end):
            pass


C = Clock()


class Event:
    def __init__(self):
        self.on = False

    def set(self):
        self.on = True

    def clear(self):
        self.on = False

    def is_set(self):
        return self.on

    def wait(self, s):
        end = C.now + s
        while True:
            if self.on:
                return True
            if not C.step(end):
                return self.on


class Timer:
    daemon = True

    def __init__(self, s, fn):
        self.s, self.fn = s, fn

    def start(self):
        self.e = C.at(C.now + self.s, self.fn)

    def cancel(self):
        if self.e in C.later:
            C.later.remove(self.e)


now = lambda: C.now
TIME = types.SimpleNamespace(time=now, perf_counter=now, monotonic=now, sleep=lambda s: C.sleep(s), strftime=real_time.strftime)
THREADS = types.SimpleNamespace(Event=Event, Timer=Timer, Lock=threading.Lock, RLock=threading.RLock, Thread=None)


# ---------------------------------------------------------------- the ports
class PortError(Exception):
    pass


def esc(b):
    return "".join({9: "\\t", 10: "\\n", 13: "\\r", 34: '\\"', 39: "\\'", 92: "\\\\"}.get(c, chr(c) if 32 <= c < 127 else "\\x%02x" % c) for c in b)


TAPE, DEV = [], None          # DEV: what is plugged in now


def call(what, fn, wait):
    """fn() -> (answer, seconds); a PortError is the answer too"""
    at = C.now
    try:
        got, s, err = *fn(), None
    except PortError as e:
        got, s, err = b"", .001, str(e)
    if wait:
        C.sleep(s)
    else:
        C.now += s
    if DEV.late:                            # what came while it waited
        got = DEV.late(got)
    last = TAPE[-1] if TAPE else None
    if last and what.startswith("read") and last[1] == what and not got and err is None and last[2:5] == ["", None, s]:
        last[5] += 1
    else:
        TAPE.append([at, what, got.decode("latin-1"), err, s, 1])
    if err is not None:
        raise PortError(err)
    return got


class Serial:
    def __init__(self, port, baud, bytesize, parity, stopbits, timeout, write_timeout):
        assert (bytesize, stopbits) == (8, 1)
        self.at, self.timeout = (port, baud, parity), timeout
        call("open %s %d %s %g %g" % (port, baud, parity, timeout, write_timeout), lambda: DEV.open(self), DEV.runs)

    def write(self, b):
        call("write " + esc(b), lambda: DEV.write(self, b), DEV.runs)

    def read(self, n):
        return call("read %d" % n, lambda: DEV.read(self, n), DEV.runs)

    def reset_input_buffer(self):
        call("reset", lambda: DEV.reset(self), DEV.runs)

    def close(self):
        call("close", lambda: (b"", 0.0), DEV.runs)


sys.modules["serial"] = types.SimpleNamespace(Serial=Serial)
from vision_station.hardware import auto_scanner as S, firewall as F, light as L
from vision_station.core import barcode as rules
L.time = S.time = TIME
L.threading = S.threading = THREADS
L.atexit = types.SimpleNamespace(register=lambda f: None)
L._LOGGED_START = True
LOG = []
L.log = LOG.append
rows = {}


def put(kind, **k):
    rows.setdefault(kind, []).append(k)


pic = lambda a: None if a is None else [list(a.shape), base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()]


# ---------------------------------------------------------------- the rules by themselves
def rules_alone():
    for cmd in "1234":
        for ch in (1, 2, 4):
            for v in (0, 1, 9, 100, 255, 4095, 5000, -3):
                put("frame", args=[cmd, ch, v], out=L.frame(cmd, ch, v).decode())
    for _ in range(300):
        ch, v = R.randint(1, 4), R.randint(0, 300)
        b = bytearray(L.frame("4", ch, v))
        how = R.randrange(7)
        if how == 1:
            b = b.lower()
        elif how == 2:
            b[R.randrange(len(b))] = R.choice(b"0123456789ABCDEFGz+ _$&\xff")
        elif how == 3:
            b = b[:R.randrange(9)]
        elif how == 4:
            b = bytes(R.choice(b"$&\r\n41x") for _ in range(R.randint(1, 9))) + b
        elif how == 5:
            b += b"$&"
        try:
            out = L.parse_read(bytes(b), "4", ch)
        except ValueError:                  # Python stops here
            out = "stops"
        put("parse", reply=bytes(b).decode("latin-1"), channel=ch, out=out)
    for _ in range(600):
        a = [R.choice([0, 1, 2, 3, 5, 100, 254, 255, 300, R.randint(1, 255)]), R.choice([0.0, .002, R.random(), R.random() * .2]), R.choice([0.0, 0.0, .004, R.random() * .02]),
             R.choice([.45, .02, .95, R.random()]), R.choice([.005, 0.0, .02]), R.choice([None, 1.0, 1.05, 1.2, R.uniform(1, 2)])]
        if R.random() < .3:
            a[1] = a[3] * R.uniform(.92, 1.08)
        put("next", args=a, out=L.next_level(*a))
    g = np.random.default_rng(5)
    for i in range(120):
        h, w = int(g.integers(1, 30)), int(g.integers(1, 40))
        a = g.integers(0, 256, (h, w, 3) if i % 3 else (h, w)).astype(np.uint8)
        if i % 4 == 0:
            a = (a // 2 + 124).astype(np.uint8)
        if i % 10 == 7:
            a = np.full_like(a, (249, 250, 255, 0)[i // 10 % 4])
        m = L.measure(a)
        cfg = {k: v for k, v in (("target", R.choice(["reference", "fixed", "other"])), ("target_percent", R.choice([45, 1, 99, 30.5, "60"])), ("max_clipped", R.choice([.5, 0, 3, 100]))) if R.random() < .7}
        ref = a if R.random() < .7 else None
        limits = [0, .005, R.random() * .3, 1]
        put("measure", limits=limits, room=[L.headroom(a, x) for x in limits], picture=pic(a), out=m, cfg=cfg, reference=ref is not None, target=L.target_of(cfg, ref), limit=L.clip_limit(cfg, ref))
    for names in (["COM10", "COM2", "COM1", "LPT", "COM02"], ["/dev/cu.usbserial-10", "/dev/cu.B", "/dev/cu.usbserial-9", "/dev/cu.A"]):
        put("ports", names=names, out=sorted(names, key=L._port_order))

    class Store:
        raw = None

        def value(self, k):
            return self.raw

        def setValue(self, k, v):
            self.key, self.raw = k, v

        def sync(self):
            pass
    for raw in (None, "", "{}", "nonsense", "[]", "5", '{"port": "COM7", "enabled": true, "job_levels": {"a/ü": 7}, "extra": 1.5, "max_clipped": 1e-07}'):
        q = Store()
        q.raw = raw
        cfg = L.load(q)
        L.save(q, cfg)
        put("load", raw=raw, cfg=cfg, key=q.key, text=q.raw)
    for _ in range(200):                    # lines and what is held
        ln, steps = S.Lines(), []
        for _ in range(R.randint(1, 8)):
            b = bytes(R.choice(b"AB12 \r\n\t\x00\x1c\x85\xa0\xe9") for _ in range(R.randint(0, 7)))
            got = ln.feed(b)
            steps.append([b.decode("latin-1"), got, [S.printable(x) for x in got]])
        put("lines", steps=steps)
        sb, steps = S.SameBoard(), []
        for _ in range(R.randint(3, 25)):
            c, what = R.choice(["A", "B", "C", ""]), R.choice(["board", "beside", "new", "repeat", "release", "new"])
            out = {"board": lambda: sb.hold(c), "beside": lambda: sb.hold(c, board=False), "new": lambda: sb.code(c), "repeat": sb.first_repeat, "release": sb.release}[what]()
            steps.append([what, c, out, sb.last])
        put("same", steps=steps)


# ---------------------------------------------------------------- the light
class LightDev:
    """The controller on COM7, and what can go wrong with it."""
    runs, late = False, None

    def __init__(self):
        self.ch = R.choice([1, 1, 2, 4])
        self.level = {c: R.choice([0, 9, 128, 255]) for c in range(1, self.ch + 1)}
        self.on = {c: True for c in self.level}
        self.trouble, self.left, self.out = "", 0, b""

    def fault(self):
        if not self.trouble:
            return ""
        self.left -= 1
        t = self.trouble
        if self.left <= 0:
            self.trouble = ""
        return t

    def open(self, s):
        if self.fault() == "busy" or s.at[0] != "COM7":
            raise PortError("could not open port '%s': PermissionError(13, 'Access is denied.', None, 5)\nmore" % s.at[0])
        return b"", .003

    def reset(self, s):
        self.out = b""
        return b"", .0005

    def write(self, s, b):
        t = self.fault()
        if t == "write":
            raise PortError("Write timeout")
        f = b.decode()
        cmd, c, v = f[1], int(f[2]), int(f[3:6], 16)
        if t in ("silent", "busy"):
            return b"", .002
        if c not in self.level or t == "refuse":
            self.out = b"&"
        elif cmd == "4":
            self.out = L.frame("4", c, self.level[c])
            if t == "garbled":
                self.out = R.choice([b"$41", self.out[:-1] + b"Z", b"\xff" + self.out[1:], b"?'x\r\n\\"])
        else:
            if cmd == "3":
                self.level[c] = v
            else:
                self.on[c] = cmd == "1"
            self.out = b"$" if t != "garbled" else R.choice([b"?", b"'", b"\x00"])
        return b"", .002

    def read(self, s, n):
        if self.fault() == "read":
            raise PortError("ClearCommError failed (PermissionError(13, 'The device does not recognize the command.'))")
        k = min(n, R.choice([n, n, n, 3]))
        got, self.out = self.out[:k], self.out[k:]
        return got, .011 if len(got) == n else s.timeout


def light_cfg():
    c = {"enabled": R.random() < .93, "port": R.choice(["COM7"] * 9 + ["COM8", ""]), "channels": R.choice([1, 1, 1, 2, 4, 0, 9, None]), "always_on": R.random() < .4,
         "set_brightness": R.random() < .5, "brightness": R.choice([[255] * 4, [40, 50, 60, 70], [77], [], None, [300, -5, 3, 4]]), "on_close": R.choice(["keep", "keep", "on"]),
         "on_before_ms": R.choice([150, 0, None, 700]), "auto": R.random() < .5, "target": R.choice(["reference", "fixed"]), "target_percent": R.choice([45, 20, 80]),
         "max_clipped": R.choice([.5, 2])}
    for k in list(c):
        if R.random() < .15 and k not in ("enabled", "port"):
            del c[k]
    if R.random() < .25:                    # the last session was killed
        c.update(in_use=True, home_levels=R.choice([{"1": 5}, {"1": 0, "2": 3}, {}]), home_port=R.choice(["COM7", "COM7", "COM3"]))
    if R.random() < .25:
        c["job_levels"] = {"a": 31, "b": 200}
    return c


def scene():
    g = np.random.default_rng(R.randrange(10 ** 6))
    a = cv2.GaussianBlur(g.integers(0, 256, (24, 32, 3)).astype(np.uint8), (0, 0), 1.0).astype(np.float64) * R.choice([.3, .6, 1, 1.6])
    a[:R.choice([0, 1, 6])] = 230 * R.choice([1, 1, 3])
    return np.clip(a, 0, 255).astype(np.uint8)


shot = lambda base, drive: np.minimum(255.0, base * drive).astype(np.uint8)


def light_session(board=None):
    global DEV
    DEV = LightDev()
    TAPE.clear()
    C.__init__()
    lt, base = L.Light(), scene() if board is None else board
    ref = shot(base, R.choice([.3, .8, 1.5]))
    changes, saved, steps = [], [], []
    lt.on_change.append(lambda on, err: changes.append([on, err]))
    lt.on_level.append(lambda lv: saved.append([lv, json.loads(json.dumps(lt.cfg))]))
    many = R.random() < .5                  # a session with trouble
    names = R.choices(["configure", "hold", "release", "settle", "wait", "send", "set", "job", "forget", "channel", "step", "adjust", "match", "tune", "test", "read", "shutdown", "level"],
                      [3, 9, 9, 4, 9, 5, 4, 8, 2, 4, 6, 1, 1, 1, 4, 3, 1, 3], k=R.randint(6, 28))
    if board is not None:
        names = ["level", "tune_ai", "step", "wait", "hold", "release"]
    for what in ["configure"] + names + ["shutdown"]:
        if many and R.random() < .3:
            DEV.trouble, DEV.left = R.choice(["silent", "write", "read", "refuse", "garbled", "busy"]), R.choice([1, 1, 2, 9, 40])
        grabs, said, exposures = [], [], []
        ms = [1.0]
        none_at, stop_at = R.choice([99] * 9 + [0, 3]), R.choice([99] * 6 + [0, 1, 5, 12])
        if board is not None:
            none_at, stop_at = AI_END

        def grab():
            if len(grabs) >= none_at:
                grabs.append(None)
                return None
            grabs.append(DEV.level[1] / 128.0 * ms[0])
            return shot(base, grabs[-1])

        def progress(i, n, *a):
            said.append([i, n] + ([a[0]["level"], a[0]["mean"], a[0]["clip"]] if isinstance(a[0], dict) else list(a)))
            if board is not None:           # silent when a network is missing: never recorded so
                assert "parts_error" not in a[0] and "text_error" not in a[0], a[0]
                said[-1] += [a[0]["parts"], a[0]["parts_found"], a[0]["text"]]
        stop = lambda: len(grabs) >= stop_at

        def expose(v):
            exposures.append(v)
            ms[0] = v / 10.0
        args = []
        if what == "configure":
            args = [light_cfg() if board is None else dict(light_cfg(), enabled=True, port="COM7", channels=1)]
            fn = lambda c: lt.configure(json.loads(json.dumps(c)))
        elif what in ("hold", "release"):
            args = [R.choice(["run", "continuous", "live"])]
            fn = getattr(lt, what)
        elif what == "settle":
            fn = lt.settle
        elif what == "wait":
            args = [R.choice([.01, .2, 1.0, 3.3, 7.0])]
            fn = C.sleep
        elif what in ("send", "set"):
            args = [R.choice([0, 1, 64, 128, 255, 300, -4])]
            fn = lt.send_level if what == "send" else lt.set_level
        elif what in ("job", "level"):
            args = [R.choice("abc"), R.choice([None, 60, 200])]
            fn = lt.use_job_level if what == "job" else lt.job_level
        elif what == "forget":
            args = [R.choice("abc")]
            fn = lt.forget_job
        elif what == "channel":
            args = [R.randint(1, 4), R.choice([0, 20, 255, 999])]
            fn = lt.set_channel
        elif what == "step":
            d = R.choice([.1, .5, 1.0, 2.5])     # parts in a row, each a little different
            args = [[round(d * R.uniform(.85, 1.15), 3) for _ in range(R.choice([1, 2, 5, 7, 12]))], R.random() < .7, R.choice([None, "a", "c"]), R.choice([None, None, 90])]
            fn = lambda g, r, p, t: [lt.auto_step(shot(base, d), ref if r else None, p, t) for d in g]
        elif what in ("adjust", "match"):
            args = [R.random() < .8]
            f = lt.adjust_now if what == "adjust" else lambda g, r, **k: lt.match_reference(r, g, **k)
            fn = lambda r: f(grab, ref if r else None, progress=progress, stop=stop)
        elif what == "tune":
            args = [R.choice([None, 10.0, 0.15])]
            fn = lambda b: (lambda g: [g["level"], g.get("exposure_ms"), len(g["rows"]), g["best"]["score"]])(
                lt.tune(grab, progress=progress, stop=stop, use_ai=False, set_exposure=expose if b else None, base_ms=b))
        elif what == "tune_ai":
            args = [AI_MS.pop(0)]

            def fn(b):
                from vision_station.core import light_tuning
                g = lt.tune(grab, progress=progress, stop=stop, set_exposure=expose if b else None, base_ms=b)
                return [g["level"], g.get("exposure_ms"), g["ai"], light_tuning.describe(dict(g, seconds=7)), g["best"]["score"], [[x["level"], x["parts"], x["parts_found"], x["text"], x["score"]] for x in g["rows"]]]
        elif what == "test":
            args = [R.random() < .5]
            fn = lt.test
        else:
            fn = getattr(lt, what)
        try:
            out, err = fn(*args), None
        except (L.LightError, RuntimeError, ValueError) as e:
            out, err = None, str(e)
            if isinstance(e, ValueError) and "invalid literal" in err:
                return False                # a garbled read stops Python (note)
        if what == "read" and out:
            out = [[k, v] for k, v in out.items()]
        steps.append(dict(what=what, args=args, out=out, err=err, grabs=grabs, stop_at=stop_at, said=said, exposures=exposures, changes=changes[:], saved=saved[:], log=LOG[:], now=C.now,
                          state=[lt.is_on, lt.lit, lt.sent_level, lt.error, [[k, v] for k, v in lt.found.items()], lt.ctl is not None, lt.enabled, lt.wanted(), L.level_now(),
                                 lt.level(), lt.channels()], cfg=json.loads(json.dumps(lt.cfg))))
        for x in (changes, saved, LOG):
            x.clear()
    put("light", base=pic(base), ref=pic(ref), steps=steps, tape=json.loads(json.dumps(TAPE)))
    return True


def find_ports():
    global DEV
    for i in range(30):
        DEV = LightDev()
        TAPE.clear()
        C.__init__()
        if i % 3 == 0:
            DEV.trouble, DEV.left = R.choice(["silent", "refuse", "busy"]), 2
        ports = R.sample(["COM1", "COM3", "COM7", "COM9"], R.randint(0, 4))
        put("find", ports=ports, out=L.find_port(ports), tape=json.loads(json.dumps(TAPE)))


# ---------------------------------------------------------------- the reader
class ReaderDev:
    """A Keyence SR on one port, at one speed, with what can go wrong."""
    runs = True

    def __init__(self):
        self.at = (R.choice(["COM1", "COM4", "COM5"]), R.choice([9600] * 5 + [115200, 19200]), R.choice("EEENO"))
        self.board = None
        self.dead = False
        self.gone = False
        self.noise = b""                    # sent by itself: a hand scanner, a garbled line
        self.says_error = R.random() < .93  # a no-read answered
        self.repeats = R.random() < .25     # reads on and on until LOFF
        self.second = R.choice([None] * 5 + ["P/N 77"])
        self.params = R.choice([None, {"006": "0", "010": "0", "200": "0"}, {"006": "1", "010": "0", "200": "01"}, {"006": "00", "010": "1", "200": "0"}])
        self.refuses = R.random() < .2
        self.out, self.reading, self.any, self.s, self.turn = b"", False, False, None, 0

    def open(self, s):
        if self.gone and s.at[0] == self.at[0] or s.at[0] == "COM9":
            raise PortError("could not open port '%s': FileNotFoundError(2, 'The system cannot find the file specified.', None, 2)" % s.at[0])
        self.s, self.out, self.reading = s, b"", False
        return b"", .004

    def fits(self, s):
        return s.at == self.at and not self.dead

    def reset(self, s):
        self.out = b""
        return b"", 0.0

    def code(self):
        self.turn += 1
        return (self.second if self.second and self.turn % 2 else self.board).encode() + b"\r"

    def write(self, s, b):
        if self.gone:
            raise PortError("WriteFile failed (PermissionError(13, 'Access is denied.', None, 5))")
        if self.fits(s):
            t = b.decode("latin-1").strip()
            if t in ("LON", "GO?"):
                self.reading, self.any = True, False
            elif t in ("LOFF", "HALT"):
                if self.reading and not self.any and self.says_error:
                    self.out += R.choice([b"ERROR\r", b"ERROR\r", b"ERROR\r\n", b"OK,LOFF\r"])
                self.reading = False
            elif self.params is not None and t.startswith("RP,"):
                self.out += b"AB12\rOK,RP,%s\r" % self.params[t[3:]].encode() if self.turn % 2 else b"OK,RP,%s\r" % self.params[t[3:]].encode()
            elif self.params is not None and t.startswith("WP,"):
                if self.refuses:
                    self.out += b"ER,WP,22\r"
                else:
                    self.params[t[3:6]] = t[7:]
                    self.out += b"OK,WP\r"
            elif t in ("SAVE", "RESET") and self.params is not None:
                self.out += b"OK,SAVE\r" if t == "SAVE" else b"OK\r"
        return b"", .001

    def read(self, s, n):
        if self.gone:
            raise PortError("ClearCommError failed (PermissionError(13, 'The device does not recognize the command.', None, 22))")
        self.s = s
        return b"", s.timeout

    def late(self, got):
        """What there is when a read's time is over."""
        s = self.s
        if s is None or not TAPE_READ[0]:
            return got
        if self.fits(s):
            if self.reading and self.board and (not self.any or self.repeats):
                self.out += self.code()
                self.any = True
            self.out += self.noise
        self.noise = b""
        got, self.out = self.out[:256], self.out[256:]
        return got


TAPE_READ = [False]
_read = Serial.read


def read(self, n):
    TAPE_READ[0] = True
    try:
        return _read(self, n)
    finally:
        TAPE_READ[0] = False


Serial.read = read


def reader_cfg():
    c = {"mode": R.choice(["auto", "auto", "auto", "manual"]), "auto_read_ms": R.choice([1000, 200, 50, 0, "400"]), "auto_gap_ms": R.choice([300, 50, 10, 1500])}
    if R.random() < .35:
        c["auto_port"] = R.choice([DEV.at[0], DEV.at[0].lower() + " ", "COM9", "COM2"])
    if R.random() < .35:
        c.update(auto_baud=DEV.at[1], auto_parity=DEV.at[2])
    if R.random() < .4:
        c["auto_found"] = R.choice([list(DEV.at), list(DEV.at), ["COM5", 115200, "N"], ["COM8", DEV.at[1], DEV.at[2]], ["COM7", 9600, "E"], [1]])
    if R.random() < .1:
        c.update(auto_on="GOé", auto_off="HALT")
    if R.random() < .1:
        c["auto_noread"] = R.choice([" error ", "FIC1", ""])
    return c if R.random() < .1 else dict(rules.DEFAULTS, **c)


def reader_sessions():
    global DEV
    from vision_station.ui import barcode_panel as B
    S.AutoReader.start = lambda self: None
    ports, skip = [], []
    S.list_ports = lambda: list(ports)
    for _ in range(N):
        DEV = ReaderDev()
        TAPE.clear()
        C.__init__()
        told, answers, runs, nth = [], [], [], [0]
        sc = B.AutoScanner()

        def code(c):
            told.append([C.now, "code", c])
            a = R.choices(["take", "busy", "beside", "ignore"], [6, 3, 1, 2])[0]
            answers.append(a)
            if a in ("take", "busy"):
                sc.hold(c)
            if a == "beside":
                sc.hold(c, board=False)
            if a == "busy":
                sc.arm(False)
        sc.scanned.connect(code)
        sc.held.connect(lambda c: told.append([C.now, "held", c]))
        sc.stateChanged.connect(lambda s, t: told.append([C.now, s, t]))
        sc.found.connect(lambda f: told.append([C.now, "found", f]))
        ports[:] = R.choice([["COM1", "COM4", "COM5", "COM7"], ["COM5", "COM7", "COM9", "COM1"], [], [DEV.at[0]]])
        skip[:] = R.choice([["COM7"], ["com7", ""], []])
        for turn in range(R.choice([1, 1, 2])):
            cfg, script, start = reader_cfg(), [], C.now
            length = R.choice([4, 9, 20, 45])
            first = [list(ports), list(skip)]
            sc.start(cfg, skip_ports=lambda: list(skip))
            order = [[p, b, q] for p, b, q in sc.reader.candidates()]
            looks = []

            def look():
                looks.append([C.now, list(sc.state), sc.port, sc.armed, sc.held_code(), sc.describe()])

            def do(what, arg):
                {"arm": lambda: sc.arm(arg), "hold": lambda: sc.hold(*arg), "release": sc.release, "ports": lambda: ports.__setitem__(slice(None), arg), "stop": sc.stop,
                 "update": lambda: sc.reader.cfg.update(arg), "skip": lambda: skip.__setitem__(slice(None), arg)}[what]()
                look()

            def dev(k, v):
                setattr(DEV, k, v)
            events = [(0.0, "arm", True)] if R.random() < .9 else []
            for _ in range(R.randint(1, 12)):
                t = R.uniform(0, length)
                kind = R.choices(["arm", "hold", "release", "ports", "update", "board", "dead", "gone", "noise", "skip"], [6, 2, 2, 1, 1, 12, 1, 1, 4, 1])[0]
                if kind == "board":
                    C.at(start + t, lambda b=R.choice([None, "FIC1", "FIC2", "FIC3", "ÿ1"]): dev("board", b))
                elif kind == "noise":
                    C.at(start + t, lambda b=R.choice([b"FIC9\r", b"FIC8", b"\xfe\x01\r", b"ERROR\r", b"OK,X\r", b"A\nB\r\n", b"FIC9\rFIC9\r"]): dev("noise", b))
                elif kind in ("dead", "gone"):
                    C.at(start + t, lambda k=kind: dev(k, True))
                    C.at(start + t + R.uniform(1, 9), lambda k=kind: dev(k, False))
                else:
                    events.append((t, kind, {"arm": R.random() < .6, "hold": [R.choice(["FIC1", "FIC2", "FIC9"]), R.random() < .7], "release": None,
                                             "ports": R.choice([["COM1", "COM4", "COM5", "COM7"], ["COM2"], []]), "update": {"auto_gap_ms": 100, "auto_read_ms": 300}, "skip": R.choice([["COM7"], ["COM1"]])}[kind]))
            for t, what, arg in events + [(length, "stop", None)]:
                script.append([start + t, what, arg])
                C.at(start + t, lambda w=what, a=arg: do(w, a) if sc.reader is not None else None)
            with contextlib.redirect_stdout(io.StringIO()):
                sc.reader._run()
            runs.append(dict(cfg=cfg, ports=first[0], skip=first[1], order=order, script=script, looks=looks, held=sc.held_code(), end=C.now))
            C.later.clear()
        put("reader", runs=runs, told=told, answers=answers, tape=json.loads(json.dumps(TAPE)))


# ---------------------------------------------------------------- hand scanner, firewall
def hand_scanner():
    from PySide6 import QtSerialPort
    from vision_station.ui import barcode_panel as B

    class Sig:
        def connect(self, f):
            pass

    class Port:
        NoParity, EvenParity, OddParity, ReadOnly = "N", "E", "O", 1
        opens, data = True, b""

        def __init__(self, parent):
            self.readyRead, self.how = Sig(), {}
        setPortName = lambda self, v: self.how.update(name=v)
        setBaudRate = lambda self, v: self.how.update(baud=v)
        setParity = lambda self, v: self.how.update(parity=v)
        open = lambda self, m: Port.opens
        errorString = lambda self: "Access denied"
        close = deleteLater = lambda self: None

        def readAll(self):
            return types.SimpleNamespace(data=lambda: Port.data)
    QtSerialPort.QSerialPort = Port
    for i in range(150):
        s, told, steps = B.SerialScanner(), [], []
        s.scanned.connect(lambda c: told.append(["code", c]))
        s.error.connect(lambda c: told.append(["error", c]))
        Port.opens = i % 10 != 9
        parity = R.choice(["E", "O", "N", "x"])
        ok = s.open("COM3", R.choice([9600, 19200]), parity)
        how = s.port.how if ok else None
        for _ in range(R.randint(1, 8) if ok else 0):
            if R.random() < .3 and s._idle.isActive():
                s._idle.stop()
                s._flush()
                b = None
            else:
                Port.data = bytes(R.choice(b"FIC123 \r\n\r\x00\t\xe9") for _ in range(R.randint(1, 9)))
                b = Port.data.decode("latin-1")
                s._read()
            steps.append([b, told[:]])
            told.clear()
        put("hand", parity=parity, ok=ok, how=how, steps=steps, error=told[:])


def firewall():
    import ctypes
    real, F.sys = F.sys, types.SimpleNamespace(platform="win32", executable="C:\\App\\VisionStation.exe", frozen=True)
    F._quiet = lambda: {}
    path = F.os.path
    import ntpath
    for platform in ("win32", "darwin"):
        F.sys.platform = platform
        for prog in ("C:\\Program Files\\Vision Station\\VisionStation.exe", "D:\\py\\python.exe", "/usr/bin/tool"):
            for agrees in (True, False):
                for code in (0, 1, None):
                    ran, raised = [], []

                    def run(args, **k):
                        ran.append(args)
                        assert k["timeout"] == 10
                        if code is None:
                            raise OSError("no netsh")
                        return types.SimpleNamespace(returncode=code)

                    class Shell:
                        def ShellExecuteExW(self, p):
                            i = p._obj
                            raised.append([i.lpVerb, i.lpFile, i.lpParameters, i.nShow, i.fMask])
                            i.hProcess = 7
                            return agrees

                        def WaitForSingleObject(self, h, ms):
                            raised.append(ms)

                        def CloseHandle(self, h):
                            pass
                    ctypes.windll = types.SimpleNamespace(shell32=Shell(), kernel32=Shell())
                    F.subprocess.run, was = run, F.subprocess.run
                    F.os = types.SimpleNamespace(path=ntpath if "\\" in prog else path)
                    try:
                        put("firewall", windows=platform == "win32", prog=prog, agrees=agrees, code=code, name=F.rule_name(prog), has=F.has_rule(prog), allow=F.allow(prog), ran=ran, raised=raised)
                    finally:
                        F.subprocess.run, F.os = was, os
    put("words", explanation=F.EXPLANATION)
    F.sys = real


if AI:
    AI_MS = []
    # board, how bright, the camera's exposure, the picture that does not come, the one after which it is stopped
    for board, drive, ms, *AI_END in (("b0_640_0", 1, None, 99, 99), ("b1_640_0", 1, 10.0, 99, 99), ("b5_640_20", 1.6, 20.0, 99, 99), ("b2_640_0", .3, 10.0, 99, 99),
                                      ("b20_640_0", 1, None, 3, 99), ("b3_640_0", 1, 10.0, 99, 9)):
        img = shot(cv2.imread(os.path.join(PARTS, board + ".png")), drive)
        with contextlib.redirect_stdout(io.StringIO()):
            while True:
                AI_MS[:] = [ms]
                if light_session(img):
                    break
                LOG.clear()
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "ai.jsonl"), "w") as f:
        for r in rows["light"]:
            f.write(json.dumps(dict(kind="light", **r), separators=(",", ":")) + "\n")
            print([(s["args"], s["out"] and [s["out"][:5], len(s["out"][5])], s["err"]) for s in r["steps"] if s["what"] == "tune_ai"])
    sys.exit()
rules_alone()
find_ports()
with contextlib.redirect_stdout(io.StringIO()):
    made = stopped = 0
    while made < N:
        if light_session():
            made += 1
        else:
            stopped += 1
        LOG.clear()
reader_sessions()
hand_scanner()
firewall()
os.makedirs(OUT, exist_ok=True)
for name, part in (("rules", ["frame", "parse", "next", "measure", "ports", "load", "lines", "same", "find", "hand", "firewall", "words"]), ("light", ["light"]), ("reader", ["reader"])):
    with open(os.path.join(OUT, name + ".jsonl"), "w") as f:
        for k in part:
            for r in rows[k]:
                f.write(json.dumps(dict(kind=k, **r), separators=(",", ":")) + "\n")
print(", ".join("%s %d" % (k, len(v)) for k, v in rows.items()), "| garbled reads that stopped Python:", stopped)
