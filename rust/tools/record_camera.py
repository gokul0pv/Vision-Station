"""Records what the Python app does with a camera, for crates/vs-camera/src/agree.rs.

    python tools/record_camera.py <Python app's folder> <out.jsonl> [seed]

The app's own code runs against a fake pypylon whose cameras have generated
settings, limits and faults. Time is not real: every thread of a script takes
turns on one clock, so a script gives the same answer every time and hours of
waiting take none. Recorded: every value written to the camera and in which
order, what came back, what was printed, and the thread's state after each step."""
import importlib
import json
import os
import random
import sys
import threading
import types

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(sys.argv[1]))
R = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 1223)
OUT = open(sys.argv[2], "w")


def put(kind, **kw):
    OUT.write(json.dumps(dict(kind=kind, **kw), separators=(",", ":")) + "\n")


# ------------------------------------------------------------------ one clock
class Turns:
    """One thread runs at a time: the one whose sleep ends first."""

    def __init__(self):
        self.us, self.wake, self.at, self.next = 0, {0: 0}, 0, 1
        self.cv, self.me = threading.Condition(), threading.local()

    def now(self):
        return self.us / 1e6

    def _go(self):
        t = min(self.wake, key=lambda k: (self.wake[k], k))
        self.us, self.at = max(self.us, self.wake[t]), t
        self.cv.notify_all()

    def sleep(self, s):
        me = getattr(self.me, "id", 0)
        with self.cv:
            self.wake[me] = self.us + round(s * 1e6)
            self._go()
            self.cv.wait_for(lambda: self.at == me)

    def wait(self, timeout, done):
        end = self.now() + timeout
        while not done():
            if self.now() >= end:
                return False
            self.sleep(.001)
        return True

    def starting(self):
        with self.cv:
            i, self.next = self.next, self.next + 1
            self.wake[i] = self.us
            return i

    def begins(self, i):
        self.me.id = i
        with self.cv:
            self.cv.wait_for(lambda: self.at == i)

    def ends(self):
        with self.cv:
            del self.wake[self.me.id]
            self._go()


clock = Turns()


# --------------------------------------------------------------- fake pypylon
class Node:
    def __init__(self, cam, name, d):
        self.__dict__.update(d)
        self.cam, self.name = cam, name
        if d["options"] or name == "PixelFormat":
            self.Symbolics = list(d["options"])
        if d["says_readable"]:
            self.IsReadable = lambda: self.readable

    def IsWritable(self):
        return self.writable

    def GetValue(self):
        if not self.readable:
            raise RuntimeError("node is not readable")
        return self.value

    def _or(self, v, what):
        if v is None:
            raise RuntimeError("no " + what)
        return v

    def GetMin(self):
        return self._or(self.min, "minimum")

    def GetMax(self):
        return self._or(self.max, "maximum")

    def GetInc(self):
        return self._or(self.step, "step")

    def SetValue(self, v):
        if not self.writable:
            raise RuntimeError("node is read-only")
        if any(type(r) is type(v) and r == v for r in self.refuses) or (self.options and v not in self.options):
            raise RuntimeError("%s: value refused" % self.name)
        self.value = v
        self.cam.log.append(["set " + self.name, v])


class Map:
    def __init__(self, nodes):
        self.nodes = nodes

    def GetNode(self, n):
        return self.nodes.get(n)


class Info:
    def __init__(self, d=None):
        self.d = dict(d or {})

    GetVendorName = lambda s: s.d["vendor"]
    GetModelName = lambda s: s.d["model"]
    GetSerialNumber = lambda s: s.d["serial"]
    GetDeviceClass = lambda s: s.d["class"]
    GetIpAddress = lambda s: s.d["ip"]
    IsIpAddressAvailable = lambda s: bool(s.d["ip"])

    def SetIpAddress(self, t): self.d["ip"] = t
    def SetSerialNumber(self, t): self.d["serial"] = t
    def SetUserDefinedName(self, t): self.d["name"] = t
    def SetDeviceClass(self, t): pass


class Cam:
    """The device: what `spec` says, and how it misbehaves."""

    def __init__(self, spec):
        self.log, self.frames, self.flight, self.is_open, self.grabs = [], 0, [], False, False
        self.nodes = {n: Node(self, n, d) for n, d in spec["nodes"]}
        self.tl = {n: Node(self, n, d) for n, d in spec["transport"]}
        self.info = Info(spec["info"])
        self.__dict__.update(spec["behaviour"])

    def number(self, names, other):
        for n in names:
            if n in self.nodes:
                return float(self.nodes[n].value)
        return other


class Instant:
    def __init__(self, cam):
        self.c = cam
        for n, node in cam.nodes.items():
            setattr(self, n, node)

    def Open(self):
        c = self.c
        if c.open_delay_s > 0:
            clock.sleep(c.open_delay_s)
        if c.fail_opens > 0:
            c.fail_opens -= 1
            c.log.append(["open refused", None])
            raise RuntimeError(c.open_error)
        c.log.append(["open", None])
        c.is_open = True

    def Close(self):
        self.c.log.append(["close", None])
        self.c.is_open = self.c.grabs = False

    def DestroyDevice(self): self.c.log.append(["destroy", None])
    def IsOpen(self): return self.c.is_open
    def GetDeviceInfo(self): return self.c.info
    def GetNodeMap(self): return Map(self.c.nodes)
    def GetTLNodeMap(self): return Map(self.c.tl)
    def IsCameraDeviceRemoved(self): return self.c.removed
    def IsGrabbing(self): return self.c.grabs and not self.c.removed and not self.c.stalled

    def StartGrabbing(self, _s):
        self.c.log.append(["start", None])
        self.c.grabs = True

    def StopGrabbing(self):
        self.c.log.append(["stop", None])
        self.c.grabs = False

    def RetrieveResult(self, ms, _h):
        c, timeout = self.c, ms / 1000
        clock.sleep(timeout if c.silent else min(c.period_s, timeout))
        if c.silent or c.period_s > timeout:
            return None
        c.frames += 1
        if c.removed:
            raise RuntimeError("The camera device has been physically removed.")
        if c.grab_error:
            raise RuntimeError(c.grab_error)
        now = (c.number(["ExposureTime", "ExposureTimeAbs"], 5000.), c.number(["Gain", "GainAbs", "GainRaw"], 0.))
        c.flight.append(now)
        us, gain = c.flight.pop(0) if len(c.flight) > c.pipeline_depth else c.flight[0]
        if c.fail_every and c.frames % c.fail_every == 0:
            return Shot(None, c.frame_error)
        return Shot(painted(us, gain, c.frames))


class Shot:
    def __init__(self, img, error=""):
        self.img, self.error = img, error

    def GrabSucceeded(self): return self.img is not None
    def GetErrorDescription(self): return self.error
    def GetArray(self): return self.img
    def Release(self): pass


def painted(us, gain, n):
    img = np.zeros((6, 9, 3), np.uint8)
    img[:] = int(min(us / 1000, 255)), int(gain) % 256, n % 256
    img[0, 0] = 9
    return img


class Factory:
    devices = []

    @staticmethod
    def GetInstance(): return Factory

    @staticmethod
    def EnumerateDevices(): return [d.info for d in Factory.devices if not d.hidden]

    @staticmethod
    def CreateDevice(info):
        for d in Factory.devices:
            want = info.d
            if info is d.info or (want.get("ip") and want["ip"] == d.info.d["ip"] and "vendor" not in want) or \
                    ("vendor" not in want and not d.hidden and any(want.get(k) and want[k] == d.info.d[k] for k in ("serial", "name"))):
                return d
        raise RuntimeError("No device is available or no device contains the provided device info properties.\nmore")


pylon = types.ModuleType("pypylon.pylon")
pylon.TlFactory, pylon.DeviceInfo, pylon.InstantCamera = Factory, Info, Instant
pylon.ImageFormatConverter = type("Converter", (), {"Convert": lambda s, r: r})
for k in ("PixelType_BGR8packed", "OutputBitAlignment_MsbAligned", "GrabStrategy_LatestImageOnly", "TimeoutHandling_Return", "TimeoutHandling_ThrowException"):
    setattr(pylon, k, k)
sys.modules["pypylon"] = types.ModuleType("pypylon")
sys.modules["pypylon"].pylon = sys.modules["pypylon.pylon"] = pylon
camera = importlib.import_module("vision_station.hardware.camera")
assert camera.PYLON_AVAILABLE, camera.PYLON_ERROR


class Event:
    def __init__(self): self.on = False
    def set(self): self.on = True
    def is_set(self): return self.on
    def wait(self, timeout): return clock.wait(timeout, lambda: self.on)


SAID, HOLD = [], []
camera.threading = types.SimpleNamespace(Event=Event, Lock=threading.Lock, current_thread=threading.current_thread)
camera.time = types.SimpleNamespace(time=lambda: clock.now(), sleep=lambda s: clock.sleep(s))
camera.print = lambda t: SAID.append(t[len("[camera] "):])
real_who = camera.who_holds_camera
camera.who_holds_camera = lambda: list(HOLD)


class Thread(camera.CameraThread):
    going = False

    def is_alive(self): return self.going
    def join(self, timeout=None): clock.wait(timeout, lambda: not self.going)

    def start(self):
        self.going, self.turn = True, clock.starting()
        super().start()

    def run(self):
        clock.begins(self.turn)
        super().run()
        self.going = False
        clock.ends()


def said():
    out = list(SAID)
    SAID.clear()
    return out


def seen(img):
    """A picture as height, width and a sum that knows each pixel's place."""
    if img is None:
        return None
    b = np.ascontiguousarray(img).reshape(-1).astype(np.uint64)
    return [img.shape[0], img.shape[1], int((b * (np.arange(len(b), dtype=np.uint64) % 65521 + 1)).sum() % 4294967291)]


def noise(seed, n):
    x = (np.arange(n, dtype=np.uint64) + np.uint64(seed * 1000003)) * np.uint64(0x9E3779B97F4A7C15)
    x ^= x >> np.uint64(31)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    return (x >> np.uint64(40)).astype(np.uint8)


# ------------------------------------------------------------------ generated
def node(value, lo=None, hi=None, step=None, options=(), writable=True, readable=True, refuses=()):
    return dict(value=value, min=lo, max=hi, step=step, options=list(options), writable=writable, readable=readable,
                refuses=list(refuses), says_readable=R.random() < .7 or not readable)


AUTO = ["Off", "Once", "Continuous"]


def spec(calm=False):
    """A camera of any family, or of none."""
    n = {}
    p = lambda x: calm or R.random() < x
    if p(.9):
        for k in R.choice([["ExposureTime"], ["ExposureTimeAbs"], ["ExposureTime", "ExposureTimeAbs"]]):
            n[k] = node(5000.0, R.choice([20.0, 35.0, 35]), R.choice([1e6, 999999.0, 20000.0, 20000]))
    if p(.9):
        k = R.choice(["Gain", "GainAbs", "GainRaw", "GainRaw"])
        n[k] = node(0, R.choice([0, 0, 192]), R.choice([512, 1023])) if k == "GainRaw" else node(0.0, 0.0, R.choice([36.0, 24.0, 24]))
        if not calm and R.random() < .2:
            n["Gain"] = node(1.0, 0.0, 10.0, writable=False)
    for k in ("ExposureAuto", "GainAuto", "BalanceWhiteAuto"):
        if p(.8):
            n[k] = node("Off", options=R.choice([AUTO, AUTO, AUTO, ["Off", "Once"], []]) if not calm else AUTO)
    if p(.8):
        n["BalanceRatioSelector"] = node("Red", options=R.choice([["Red", "Green", "Blue"]] * 4 + [["Red", "Blue"]]) if not calm else ["Red", "Green", "Blue"])
        n[R.choice(["BalanceRatioAbs", "BalanceRatio"])] = node(1.25, R.choice([0.0, 0.5, 1.5, 1]), R.choice([15.98, 3.99, 1, 4]))
    if p(.8):
        f = R.sample(["Mono8", "BayerRG8", "BayerGB8", "BayerRG12", "YUV422Packed", "YUV422_YUYV_Packed", "RGB8Packed"], R.randint(2, 6))
        n["PixelFormat"] = node(R.choice(f), options=f, refuses=[x for x in f if x.startswith("Bayer") and R.random() < .3])
    if p(.8):
        w, h = R.choice([(5496, 3672), (1920, 1200), (659, 494)])
        sx, sy = R.choice([1, 2, 16, None]), R.choice([1, 2, None])
        n["Width"], n["Height"] = node(w - 24, 16, w, sx), node(h - 24, 16, h, sy)
        n["OffsetX"], n["OffsetY"] = node(12, 0, w - 16, R.choice([1, 2, 4])), node(12, 0, h - 16, 2)
        if R.random() < .7:
            n["WidthMax"], n["HeightMax"] = node(w, writable=False), node(h, writable=False, readable=R.random() < .8)
    for k in ("ReverseX", "ReverseY"):
        if p(.75):
            n[k] = node(False, refuses=[True] if not calm and R.random() < .15 else [])
    if p(.7):
        n["GammaEnable"], n["Gamma"] = node(True), node(1.0, 0.0, 3.99998)
        if R.random() < .7:
            n["GammaSelector"] = node("User", options=R.choice([["User", "sRGB"], ["sRGB"]]))
    if p(.7):
        k = R.choice(["BlackLevel", "BlackLevelAbs", "BlackLevelRaw"])
        n[k] = node(0, R.choice([0, 3]), 255, R.choice([1, 5, None])) if k.endswith("Raw") else node(0.0, 0.0, 31.75)
    if p(.7):
        n["AcquisitionFrameRateEnable"] = node(False)
        n[R.choice(["AcquisitionFrameRate", "AcquisitionFrameRateAbs"])] = node(29.0, .000288, R.choice([100000.0, 20]))
        n[R.choice(["ResultingFrameRate", "ResultingFrameRateAbs"])] = node(5.16, writable=False)
    if p(.8):
        o = R.choice([["AcquisitionStart", "FrameStart"], ["FrameStart"], ["FrameBurstStart", "FrameStart", "LineStart"], ["AcquisitionStart"], []])
        if R.random() < .85:
            n["TriggerSelector"] = node("FrameStart", options=o, refuses=[x for x in o if R.random() < .15])
        n["TriggerMode"] = node("Off", options=["Off", "On"])
        n["TriggerSource"] = node("Line1", options=["Line1", "Software"])
        n["TriggerActivation"] = node("RisingEdge", options=["RisingEdge", "FallingEdge"])
        n[R.choice(["TriggerDelay", "TriggerDelayAbs"])] = node(0.0, 0.0, 1e6)
    gige = p(.6)
    if gige:
        n["GevSCPSPacketSize"], n["GevSCPD"] = node(1500, 220, 16404, 4), node(0, 0, 65535)
        ip = R.choice([0xC0A80306, 0x0A000005])
        n["GevCurrentIPAddress"] = node(ip, writable=False)
        n["GevCurrentSubnetMask"] = node(0xFFFFFF00, writable=False)
        n["GevCurrentDefaultGateway"] = node(0, writable=False, readable=R.random() < .8)
        n["GevPersistentIPAddress"] = node(R.choice([ip, 0]))
        n["GevPersistentSubnetMask"] = node(R.choice([0xFFFFFF00, 0xFFFF0000]))
        if R.random() < .8:
            n["GevPersistentDefaultGateway"] = node(0)
        if R.random() < .7:
            n["GevCurrentIPConfiguration"] = node(R.choice([4, 5, 6, 7]), 0, 7, writable=R.random() < .8)
        if R.random() < .4:
            n["GevCurrentIPConfigurationPersistentIP"] = node(R.random() < .5, writable=R.random() < .7)
    if not calm:                                  # faults of any setting
        for d in n.values():
            x = R.random()
            if x < .04:
                d["writable"] = False
            elif x < .06:
                d["readable"], d["says_readable"] = False, True
            elif x < .08:
                d["min"] = None
            elif x < .09:
                d["max"] = None
    tl = {"HeartbeatTimeout": node(3000, 500, 600000, writable=R.random() < .9, readable=R.random() < .9)} if R.random() < .8 else {}
    order = list(n.items())
    R.shuffle(order)
    return dict(nodes=order, transport=list(tl.items()),
                info=dict(vendor="Basler", model=R.choice(["acA5472-5gc", "a2A1920-51gcPRO"]), serial=str(R.randint(10**7, 10**8)), name="top",
                          ip=R.choice(["10.0.0.5", "192.168.3.6"]) if gige else "", **{"class": R.choice(["BaslerGigE", "BaslerGigE", "BaslerGTC/Basler/GenTL_Producer_for_GigE"]) if gige else "BaslerUsb"}),
                behaviour=dict(hidden=False, fail_opens=0, open_error="The device is controlled by another application.\nmore", open_delay_s=0.0, period_s=.04,
                               fail_every=0, frame_error="The buffer was incompletely grabbed. See the manual.", grab_error=None, silent=False, removed=False,
                               stalled=False, pipeline_depth=0))


def settings(address="", few=False):
    """Mostly usual settings; `few`: a small change of the ones a job makes."""
    s = {}
    p = lambda x: R.random() < (x / 4 if few else x)
    if address or p(.1):
        s["address"] = address
    if p(.8): s["exposure_ms"] = R.choice([10.0, 22.75, .001, 5000.0, round(R.uniform(.1, 40), 3), 12, 2.5])
    if p(.25): s["auto_exposure"] = True
    if p(.7): s["gain_db"] = R.choice([0.0, 3.0, 6.5, 7.5, 100, 2000.0, round(R.uniform(0, 40), 2)])
    if p(.2): s["auto_gain"] = True
    if p(.6): s["auto_white_balance"] = False
    if p(.5): s["balance_red"], s["balance_blue"] = R.choice([2.2, 0.9, 20.0, 0.0]), R.choice([1.9, 0.1, 3.0])
    if p(.15): s["neutral_balance"] = True
    if p(.4): s["pixel_format"] = R.choice(["auto", "Mono8", "BayerRG8", "BayerRG12", "Nope", ""])
    if p(.4): s["gamma"] = R.choice([1.0, .7, 5.0, None, "", 1.0005])
    if p(.4): s["black_level"] = R.choice([12, 12.5, 13.5, 2, 300, None, ""])
    if p(.4): s["frame_rate"] = R.choice([4.0, 0.0, 50.0, None])
    if p(.35):
        s["trigger"] = R.choice(["hardware", "hardware", "free"])
        s["trigger_source"], s["trigger_edge"] = R.choice(["Line1", "Line3", "", "Software"]), R.choice(["FallingEdge", "RisingEdge", ""])
        s["trigger_delay_us"] = R.choice([0.0, 150.0, 5e6])
    if p(.4): s["roi"] = R.choice(["full", None, [101, 51, 2000, 1500], [0, 0, 640, 480], [7, 9, 100, 9000], [0, 0, 0, 0], [16, 4, 333.7, 77], ""])
    if few and s.get("roi") == "":           # to Python another nothing than None: it restarts the camera, Rust does not
        s["roi"] = None
    if p(.3): s["reverse_x"] = True
    if p(.3): s["reverse_y"] = True
    if p(.5): s["rotation"] = R.choice([180, 90, 270, 180.0, -180, 540, 0, 3.5, 356.3, -90])
    if p(.3): s["packet_size"] = R.choice([9000, 1500, 8193, 100000, 0])
    if p(.4): s["inter_packet_delay"] = R.choice([2000, 0, None, 10**6])
    if p(.3): s["heartbeat_ms"] = R.choice([1000, 0, 5000])
    return s


def told(f):
    """[answer, error]"""
    try:
        return [f(), None]
    except Exception as e:
        return [None, str(e)]


make = camera.CameraSettings.from_dict
FIELDS = list(camera.CameraSettings().to_dict())

# ------------------------------------------------------------------- settings
put("defaults", d=camera.CameraSettings().to_dict())
for k in range(250):
    a = dict(settings(), **({"other": 1} if k % 5 == 0 else {}))
    b = dict(a)
    for f in R.sample(FIELDS, R.randint(0, 2)):
        b[f] = make(settings()).to_dict()[f]
    put("settings", a=a, b=b, out=make(a).to_dict(), same=make(a).structural_key() == make(b).structural_key())
ips = ["1.2.3.4", " 192.168.3.6 ", "256.1.1.1", "1.2.3", "1.2.3.4.5", "", "a.b.c.d", "1..2.3", "0001.2.3.4", "255.255.255.255", "1.2.3.4x", "12345678", "1. 2.3.4", "-1.2.3.4"]
put("ips", rows=[[t, camera.is_ip(t)] for t in ips])

# ------------------------------------------------------------------- pictures
for k in range(160):
    h, w, c = R.randint(1, 60), R.randint(1, 80), R.choice([1, 3, 3])
    a = R.choice([0, 90, 180, 270, 360, -90, 45, 30, 60, .5, 356.3, -3.7, 720.25, round(R.uniform(-400, 400), 2)])
    img = noise(k, h * w * c).reshape((h, w) if c == 1 else (h, w, 3))
    put("turn", seed=k, h=h, w=w, c=c, angle=a, code=camera.turn_code(a), sensor=camera.turn_code(a, True), out=seen(camera.rotate_frame(img, a)))
for k in range(160):
    h, w = R.choice([(47, 53), (120, 160), (300, 417), (480, 640), (20, 20), (700, 1000)])
    lo, span = [[R.choice([0, 20, 90, 200]) for _ in range(3)], [R.choice([1, 9, 60, 256]) for _ in range(3)]]
    img = np.minimum(np.array(lo) + (noise(k, h * w * 3).reshape(h, w, 3).astype(int) * np.array(span) >> 8), 255).astype(np.uint8)
    put("white", seed=k, h=h, w=w, lo=lo, span=span, out=camera.white_patch(img))

# -------------------------------------------------------------- white balance
for k in range(300):
    base = [[R.choice([255, 200, 120, 40, 0, R.randint(30, 255)]) for _ in range(3)] for _ in range(2)]
    c = dict(base=base, gains=[round(R.uniform(.5, 4), 2), R.choice([1.0, 1.0, 1.5]), round(R.uniform(.5, 4), 2)], lamp=R.choice([.3, .6, 1.0, 2.0]),
             dims=R.choice([None, 0, 1, 5]), steps=R.choice([8, 8, 8, 1, 2]), can=R.random() > .06, sets=R.random() > .06,
             gone=R.choice([99] * 8 + [0, 2]), boom=R.choice([99] * 9 + [1, 2, 3]))
    st = dict(g=list(c["gains"]), lamp=c["lamp"], dims=c["dims"], shots=0, calls=0, log=[])

    class PC:
        def balance_ratios(self):
            st["calls"] += 1
            if st["calls"] == c["boom"]:
                raise camera.CameraError("the camera did not answer in time")
            return dict(zip(("Red", "Green", "Blue"), st["g"])) if c["can"] else None

        def set_balance_ratios(self, red, blue, green=1.0):
            st["calls"] += 1
            if st["calls"] == c["boom"]:
                raise camera.CameraError("the camera did not answer in time")
            st["log"].append([red, blue, green])
            if c["sets"]:
                st["g"] = [red, green, blue]
            return c["sets"]

    def grab():
        st["shots"] += 1
        if st["shots"] > c["gone"]:
            return None
        img = np.zeros((64, 80, 3), np.uint8)
        for half, rgb in ((slice(0, 32), base[0]), (slice(32, 64), base[1])):
            img[half] = [int(min(255.0, rgb[i] * st["g"][i] * st["lamp"])) for i in (2, 1, 0)]
        return img

    def dim():
        if not st["dims"]:
            return False
        st["dims"] -= 1
        st["lamp"] *= .6
        return True
    c["out"] = told(lambda: camera.balance_on_white(lambda f: f(PC()), grab, steps=c["steps"], dim=None if c["dims"] is None else dim))
    c.update(log=st["log"], shots=st["shots"], end=st["g"])
    put("balance", **c)

# ----------------------------------------------------------------- who has it
class Proc:
    def __init__(self, *i): self.info = dict(zip(("pid", "name", "cmdline"), i))


procs = [(10, "PylonViewerApp.exe", []), (11, "python.exe", ["python", "-m", "vision_station"]), (12, "Python", ["x", "run_job", "a"]), (13, "python3", ["other.py"]),
         (14, "pylonIPConfigurator.exe", None), (15, "MVS.exe", []), (16, "x", ["Machine Vision Software"]), (17, None, None), (18, "bash", ["pylon viewer"]),
         (os.getpid(), "python", ["vision_station"]), (19, "node", ["vision_station"]), (20, "python", ["a.vsp"])]
sys.modules["psutil"] = types.SimpleNamespace(process_iter=lambda _a: [Proc(*p) for p in procs])
put("who", me=os.getpid(), procs=[[p, n or "", " ".join(c or [])] for p, n, c in procs], out=real_who())


# ----------------------------------------------------------------- one camera
def ask(pc, what, arg):
    if what == "apply": return pc.apply_settings(make(arg[0]), arg[1])
    if what == "store_ip": return pc.store_ip(*arg)
    if what == "set_ratios": return pc.set_balance_ratios(*arg)
    if what == "ratios":
        r = pc.balance_ratios()
        return r and [r["Red"], r["Green"], r["Blue"]]
    if what == "gain_unit":
        r = pc.gain_unit()
        return None if r[0] is None else list(r)
    if what == "exposure_range":
        r = pc.exposure_range_us()
        return None if r[0] is None else list(r)
    if what == "grab": return seen(pc.grab(500))
    return {"open": pc.open, "describe": pc.describe, "ip": pc.ip_config, "neutral": pc.set_neutral_balance, "once": pc.white_balance_once,
            "start": pc.start, "stop": pc.stop, "close": pc.close, "removed": pc.removed, "grabbing": pc.grabbing}[what]()


for k in range(700):
    sp = spec()
    sp["behaviour"].update(fail_every=R.choice([0, 0, 2]), pipeline_depth=R.choice([0, 2]), fail_opens=R.choice([0] * 9 + [1, 3, 99]))
    if R.random() < .5:
        sp["behaviour"]["open_error"] = R.choice(["Access denied", "The camera is on fire", "Exclusive access\nx"])
    address = R.choice(["", "", sp["info"]["ip"], sp["info"]["serial"], " top ", "10.9.9.9", "nobody"])
    index = R.choice([0] * 12 + [1])
    hold = R.choice([[], ["Pylon Viewer (process 7)", "MVS (process 9)"]])
    HOLD[:] = hold
    clock = Turns()
    cam = Cam(sp)
    cam.hidden = sp["behaviour"]["hidden"] = R.random() < .1
    Factory.devices = [cam]
    pc = camera.PylonCamera(index, address)
    steps = [["probe", None], ["list", None], ["open", None]]
    for _ in range(3):
        steps.append(["apply", [settings(), R.random() < .6]])
        steps += [[x, None] for x in R.sample(["describe", "ip", "gain_unit", "exposure_range", "ratios", "neutral", "once"], 2)]
    steps += [["store_ip", R.choice([[], ["10.0.0.7", "255.255.0.0", "10.0.0.1"], [None, "255.0.0.0"]])], ["set_ratios", R.choice([[2.0, 3.0], [0.0, 99.0, 1.2]])],
              ["start", None], ["grab", None], ["grab", None], ["grab", None], ["stop", None], ["grab", None], ["start", None], ["removed", None], ["grabbing", None], ["close", None],
              ["removed", None]]
    out = []
    for what, arg in steps:
        if what == "probe":
            got = told(lambda: camera.probe_address(address))
        elif what == "list":
            got = told(camera.list_devices)
        else:
            got = told(lambda: ask(pc, what, arg or []))
        out.append(got + [pc.software_angle, pc.last_grab_error, cam.log[:], said()])
        cam.log.clear()
        if what == "open" and got[1]:
            break
    put("camera", spec=sp, address=address, index=index, hold=hold, steps=steps[:len(out)], out=out, end=clock.now())


# ------------------------------------------------------------------ the thread
def plain(s):
    """Nothing is nothing, however it is written."""
    d = s.to_dict()
    d["frame_rate"] = d["frame_rate"] or 0
    return dict(d, **{k: None if d[k] == "" else d[k] for k in ("gamma", "black_level", "roi")})


ADDRESS = ["", "", "10.0.0.5", "10.0.0.5", "10.0.0.5"]
for k in range(700):
    clock = Turns()
    camera._holders.clear()
    specs = [spec(calm=R.random() < .9) for _ in range(R.choice([1, 1, 1, 0]))]
    for sp in specs:
        sp["info"]["ip"] = "10.0.0.5"
        sp["behaviour"].update(period_s=R.choice([.005, .04, .2, .2, .7]), pipeline_depth=R.choice([0, 0, 2]), fail_opens=R.choice([0] * 8 + [2, 5, 99]),
                               open_delay_s=R.choice([0.0, .3, 1.5]), hidden=R.random() < .15, fail_every=R.choice([0, 0, 0, 3]))
    cams = Factory.devices = [Cam(sp) for sp in specs]
    driver = R.random() > .06
    camera.PYLON_AVAILABLE, camera.PYLON_ERROR = driver, "" if driver else R.choice(["OSError: no library", "ImportError: x"])
    video = R.choice([None, [0, 1, None, 2]])

    class Capture:
        def __init__(self, index, _api): self.n = 0
        def set(self, *_a): pass
        def isOpened(self): return video is not None
        def release(self): SAID.append("video released")

        def read(self):
            clock.sleep(.005)
            v = video[self.n % len(video)]
            self.n += 1
            return (False, None) if v is None else (True, painted(v * 1000, 1, v))
    camera.cv2 = types.SimpleNamespace(**{n: getattr(cv2, n) for n in dir(cv2) if not n.startswith("__")})
    camera.cv2.VideoCapture = Capture
    HOLD[:] = []
    threads, gens, steps, out = [], [], [], []

    def do(what, t=None, arg=None):
        th = threads[t] if t is not None else None
        if what == "new":
            threads.append(Thread(arg["index"], make(arg["settings"]), arg["pylon"]))
            return
        if what == "start": return th.start()
        if what == "sleep": return clock.sleep(arg)
        if what == "set":
            gens.append(th.update_settings(make(arg[0]), arg[1]))
            return gens[-1]
        if what == "after": return seen(th.frame_after(*arg))
        if what == "at": return seen(th.frame_at_exposure(arg[0], arg[1], arg[2], arg[3]))
        if what == "sequence": return [[a, seen(b)] for a, b in th.grab_sequence(arg[0], arg[1], arg[2]).items()]
        if what == "frame": return seen(th.get_frame())
        if what == "describe": return th.describe()
        if what == "slow":
            def f(pc):
                clock.sleep(arg)
                return pc is not None
            return th.call(f)
        if what == "boom":
            def g(pc):
                raise RuntimeError("boom")
            return th.call(g)
        if what == "ratios": return th.call(lambda pc: ask(pc, "ratios", None) if pc is not None else None)
        if what == "stop": return th.stop() if arg is None else th.stop(arg)
        if what == "device": return cams[0].__dict__.update(arg)

    def step(what, t=None, arg=None):
        got = told(lambda: do(what, t, arg))
        steps.append([what, t, arg])
        state = [[th.going, th.alive, th.backend, th.last_error, th._seq, th._gen, th._applied_gen, th._applied_seq, th.info, th.address, th.fresh_frames,
                  plain(th.base_settings) == plain(th.settings)] for th in threads]
        out.append([got[0], got[1], clock.now(), state, [c.log[:] for c in cams], said()])
        for c in cams:
            c.log.clear()

    address = R.choice(ADDRESS)
    new = lambda: dict(index=R.choice([0] * 9 + [1]), settings=settings(address, few=True), pylon=R.random() > .1)
    step("new", None, new())
    step("start", 0)
    step("sleep", None, R.choice([0.01, .1, 1.0, 3.0, 9.0]))
    for _ in range(R.randint(6, 14)):
        t = R.randrange(len(threads))
        x = R.random()
        if x < .1: step("sleep", None, round(R.uniform(.01, 2), 3))
        elif x < .24: step("set", t, [settings(address, few=True), R.random() < .3])
        elif x < .36: step("after", t, [R.choice([None, None] + gens), R.randint(0, 4), R.choice([.05, 1.0, 3.0])])
        elif x < .58: step("at", t, [R.choice([None, 25.0, 25, 10.0, 0.0, 400.0]), R.choice([1, 3]), R.choice([.3, 3.0]), R.choice([None, None, None, 2.0, 0.0, 9])])
        elif x < .66:
            caps = [dict({"id": i} if R.random() < .9 else {}, exposure_ms=R.choice([5, 30.0, None, 120.0]), **({"gain": R.choice([1.0, None, 7])} if R.random() < .4 else {}))
                    for i in R.choice([["a"], ["a", "b"], ["a", "b", "a"], []])]
            step("sequence", t, [caps, R.choice([1, 3]), R.choice([.2, 3.0])])
        elif x < .70: step("frame", t)
        elif x < .75: step(R.choice(["describe", "ratios", "boom"]), t)
        elif x < .78: step("slow", t, R.choice([.1, 7.0]))
        elif x < .88 and cams:
            step("device", None, R.choice([{"removed": True}, {"stalled": True}, {"stalled": False}, {"grab_error": "bad cable\nx"}, {"grab_error": None}, {"silent": True}, {"silent": False},
                                           {"fail_every": 1}, {"fail_every": 0}, {"fail_opens": 1}, {"removed": False}]))
        elif x < .92 and len(threads) < 3:
            step("new", None, new())
            step("start", len(threads) - 1)
        elif x < .97: step("stop", t, R.choice([None, None, .1]))
        else: step("sleep", None, 6.5)
    for t in range(len(threads)):
        step("stop", t, 60.0)
    assert not any(t.going for t in threads)
    put("thread", specs=specs, driver=None if driver else camera.PYLON_ERROR, video=video, steps=steps, out=out)
OUT.close()
