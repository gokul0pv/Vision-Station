"""Records conversations with the Python app's line server, for
crates/vs-line/tests/agree.rs.

    python tools/record_line.py <Python app's folder> <out.jsonl> [conversations]

Each is a list of steps - a client connects, sends, goes; the station finishes
a job or a run - with what every client had received after each."""
import json
import os
import random
import socket
import sys
import time

os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, os.path.abspath(sys.argv[1]))
from PySide6.QtCore import QCoreApplication, QObject, Signal
from vision_station.core.comms import LineServer

app = QCoreApplication([])
R = random.Random(1222)
JOBS = [("fan/front", "Front side"), ("fan/back_2", "Back"), ("plain", "PLAIN one"), ("fan/x", "front")]


class Gate:
    def __init__(self, on, pending):
        self.enabled, self.pending = on, pending

    def scan(self, text):
        return (True, text.upper(), "") if text.startswith("FIC") else (False, "", "Barcode not good: %s" % (text or "empty"))


class Station(QObject):
    jobResult, runError, runFinished, noPicture = Signal(str, dict), Signal(str, str), Signal(), Signal()

    def __init__(self, jobs, starts):
        super().__init__()
        self.jobs = [{"pid": a, "name": b} for a, b in jobs]
        self.running, self.starts, self.last, self.asked, self.barcode = False, starts, {}, [], None

    def run_once(self, pids):
        self.asked.append(list(pids))
        return self.starts


def pump(ms):
    end = time.monotonic() + ms / 1000
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(.0005)


def result(k):
    tools = [{"tool_id": "t%d" % i, "status": R.choice(["pass", "pass", "fail", "error"]), "score": round(R.random(), 4), "message": R.choice(["", "no part", "zu groß"]),
              "values": {"count": R.randint(0, 9), "width": R.choice([1.5, 1234567.891, .00001234, 100000.0, -.5, 3.14159265, 0.0]), "text": "AB 12", "ok": R.random() < .5,
                         "list": [1], "gone": None, "a.b": 7}} for i in range(R.randint(0, 3))]
    return {"verdict": R.choice(["PASS", "PASS", "FAIL", "WARN"]), "total_ms": R.choice([12.5, 13.5, 101.49, 0.0]), "tools": tools}


SAY = ["PING", "ping", "Version", "STATUS", "TRIGGER", "T", "TRIGGER front", "trigger Front side", "TRIGGER PLAIN one ID=a-1", "TRIGGER ID=7", "T back_2 id=x_9.b", "TRIGGER ID=",
       "TRIGGER ID=a/b", "TRIGGER ID=" + "a" * 33, "TRIGGER nowhere", "TRIGGER  fan/x   ID=2", "GET front.t0.width", "GET front.t0.count", "GET front.t0.score", "GET front.t0.ok",
       "GET front.t1.status", "GET front.t0.message", "GET front.t0.list", "GET front.t0.gone", "GET front.t0.a.b", "GET front.t9.x", "GET nowhere.t0.x", "GET a.b", "GET",
       "GET plain.t0.text", "CODE FIC123", "CODE", "CODE xyz", "code FICabc", "HELLO there", "  PING  ", "", "caf\u00e9 x", "PING extra", "\tSTATUS", "x" * 4000]
with open(sys.argv[2], "w") as f:
    for n in range(int(sys.argv[3]) if len(sys.argv) > 3 else 40):
        jobs = R.choice([JOBS, JOBS, JOBS[:1], []] if n % 7 == 0 else [JOBS, JOBS[:2]])
        st = Station(jobs, R.random() < .85)
        opt = {"broadcast": R.random() < .5, "max_clients": R.choice([1, 2, 3, 8])}
        gate = R.choice([None, None, [True, False], [True, True], [False, False]])
        st.barcode = gate and Gate(gate[0], "X" if gate[1] else None)
        s = LineServer(st, 0, host="127.0.0.1", **opt)
        assert s.start(), s.error
        clients, steps = {}, []
        for k in range(28):
            op = R.choice(["open", "say", "say", "say", "say", "result", "result", "error", "finished", "busy", "close", "split", "none"]) if clients else "open"
            who = R.choice(sorted(clients)) if clients else None
            step = {"op": op, "client": who}
            asked = len(st.asked)
            if op == "open":
                who = step["client"] = len(steps)
                clients[who] = socket.create_connection(("127.0.0.1", s.port))
                clients[who].setblocking(False)
            elif op in ("say", "split"):
                text = R.choice(SAY) if R.random() < .97 else "y" * 5000
                raw = (text + R.choice(["\n", "\r\n"])).encode("latin1")
                if op == "split":
                    raw += (R.choice(SAY) + "\n").encode("latin1")
                step["bytes"] = raw.decode("latin1")
                clients[who].sendall(raw)
            elif op == "result":
                pid = R.choice(JOBS)[0]
                step["job"], step["res"] = pid, result(k)
                st.last[pid] = step["res"]
                st.jobResult.emit(pid, step["res"])
            elif op == "error":
                step["job"], step["why"] = R.choice(JOBS)[0], R.choice(["camera not found", "no picture after 5 s, and the camera did not answer when it was asked again twice"])
                st.runError.emit(step["job"], step["why"])
            elif op == "finished":
                st.running = False
                st.runFinished.emit()
            elif op == "none":
                st.noPicture.emit()
            elif op == "busy":
                st.running = step["on"] = R.random() < .5
            elif op == "close":
                clients.pop(who).close()
            pump(25)                         # on a busy Mac 6 ms missed a client being refused
            got, gone = {}, []
            for c, sock in list(clients.items()):
                try:
                    data = sock.recv(1 << 16)
                    while data and not data.endswith(b"\n"):
                        data += sock.recv(1 << 16)
                    got[c] = data.decode("ascii")
                    if not data:
                        gone.append(c)
                    else:
                        try:
                            if sock.recv(1) == b"":
                                gone.append(c)
                        except BlockingIOError:
                            pass
                except BlockingIOError:
                    pass
                except ConnectionResetError:
                    gone.append(c)
            for c in gone:
                clients.pop(c).close()
                pump(3)
            step.update(got={str(c): t for c, t in got.items() if t}, gone=gone, asked=st.asked[asked:], clients=len(s.clients))
            steps.append(step)
        for c in clients.values():
            c.close()
        s.stop()
        pump(3)
        f.write(json.dumps({"jobs": jobs, "starts": st.starts, "gate": gate, "set": opt, "steps": steps}) + "\n")
print("done")
