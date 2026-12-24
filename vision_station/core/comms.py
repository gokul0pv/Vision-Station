"""Talking to the line: a TCP/IP interface for a PLC or robot controller.

VisionPro's Communication Explorer connects a job to the line; this is the
same role over the simplest thing every controller can do -- open a TCP socket
and exchange text lines (ending in \\n or \\r\\n, upper or lower case):

    TRIGGER                   inspect every job once
    TRIGGER <job>             inspect one job (its name or id)
    TRIGGER [<job>] ID=<tag>  the same, with the controller's own part/trigger
                              tag: every RESULT and DONE of that trigger ends
                              with ID=<tag>, so a late answer can never be
                              taken for the next part's (without ID: unchanged)
      -> RESULT <job> <PASS|FAIL|ERROR> <ms> <failed tools, or ->   one per job
      -> DONE <PASS|FAIL|INCOMPLETE> <number of jobs>
    GET <job>.<tool>.<value>  a value from the last run, e.g. frt_top.hole_spacing.value_px
      -> VALUE <value>
    STATUS                    -> READY or BUSY
    CODE <barcode>            -> CODE OK <code> | CODE NG <reason>   (barcode-gated
                                 inspection: the part's code, before TRIGGER)
    PING                      -> PONG
    VERSION                   -> VISIONSTATION <protocol version>

A trigger that arrives while an inspection is running is answered BUSY, never
queued silently: a controller has to know its trigger was not acted on. With
broadcast on, every run -- from the line, a button or continuous mode -- is
also sent to every connected client, for controllers that only listen.

Limits, so one misbehaving client cannot hurt the station: a line longer than
MAX_LINE bytes closes that connection, more than max_clients connections are
refused, an optional idle timeout closes a silent client, and the server can
listen on one address (the line's network card) instead of every one. No
passwords or TLS: a PLC cannot do them.
"""
import time

from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtNetwork import QHostAddress, QTcpServer

PROTOCOL_VERSION = 1
MAX_LINE = 4096                 # bytes without a newline before a client is dropped


class LineServer(QObject):
    clientsChanged = Signal(int)
    commandReceived = Signal(str)
    codeScanned = Signal(str)            # a valid barcode sent with CODE

    def __init__(self, station, port=3000, broadcast=False, host="",
                 max_clients=8, idle_s=0):
        super().__init__()
        self.station = station
        self.port = int(port)
        self.broadcast = bool(broadcast)
        self.host = (host or "").strip()          # "" = every network card
        self.max_clients = max(1, int(max_clients or 8))
        self.idle_s = float(idle_s or 0)          # 0 = never close a quiet client
        self._seen = {}
        self._idle = QTimer(self)
        self._idle.setInterval(1000)
        self._idle.timeout.connect(self._close_idle)
        self.server = QTcpServer(self)
        self.server.newConnection.connect(self._accept)
        self.clients = []
        self._buffers = {}
        self._pending = None                  # the trigger being answered
        self._run = {"results": {}, "errors": {}}
        station.jobResult.connect(self._on_result)
        station.runError.connect(self._on_error)
        station.runFinished.connect(self._on_finished)
        if hasattr(station, "noPicture"):
            station.noPicture.connect(self._no_picture)
        self.error = ""

    # ------------------------------------------------------------ server
    def start(self):
        if self.server.isListening():
            return True
        addr = QHostAddress(self.host) if self.host else QHostAddress(QHostAddress.Any)
        if self.host and addr.isNull():
            self.error = "not an address: %s" % self.host
            return False
        ok = self.server.listen(addr, self.port)
        self.error = "" if ok else self.server.errorString()
        if ok:
            self.port = self.server.serverPort()      # port 0 -> the one chosen
            if self.idle_s > 0:
                self._idle.start()
        return ok

    def stop(self):
        self._idle.stop()
        for sock in list(self.clients):
            sock.disconnectFromHost()
        self.clients.clear()
        self.server.close()
        self.clientsChanged.emit(0)

    def _accept(self):
        while self.server.hasPendingConnections():
            sock = self.server.nextPendingConnection()
            if len(self.clients) >= self.max_clients:
                sock.write(b"ERROR too many connections\r\n")
                sock.disconnectFromHost()
                sock.deleteLater()
                continue
            self.clients.append(sock)
            self._buffers[sock] = b""
            self._seen[sock] = time.monotonic()
            sock.readyRead.connect(lambda s=sock: self._read(s))
            sock.disconnected.connect(lambda s=sock: self._gone(s))
            self.clientsChanged.emit(len(self.clients))

    def _gone(self, sock):
        if sock in self.clients:
            self.clients.remove(sock)
        self._buffers.pop(sock, None)
        self._seen.pop(sock, None)
        if self._pending and self._pending["sock"] is sock:
            self._pending["sock"] = None      # finish the run, just nobody to tell
        sock.deleteLater()
        self.clientsChanged.emit(len(self.clients))

    def _send(self, sock, line):
        if sock is not None and sock in self.clients:
            sock.write((line + "\r\n").encode("ascii", "replace"))
            sock.flush()

    def _close_idle(self):
        now = time.monotonic()
        for sock in list(self.clients):
            if now - self._seen.get(sock, now) > self.idle_s:
                sock.disconnectFromHost()

    def _read(self, sock):
        if sock not in self.clients:
            return
        self._seen[sock] = time.monotonic()
        self._buffers[sock] = self._buffers.get(sock, b"") + bytes(sock.readAll())
        if len(self._buffers[sock]) > MAX_LINE and b"\n" not in self._buffers[sock][:MAX_LINE + 1]:
            # no newline in 4 KB: not the protocol; it must not grow memory
            self._buffers[sock] = b""
            self._send(sock, "ERROR line too long")
            sock.disconnectFromHost()
            return
        while sock in self._buffers and b"\n" in self._buffers[sock]:
            raw, self._buffers[sock] = self._buffers[sock].split(b"\n", 1)
            if len(raw) > MAX_LINE:
                self._send(sock, "ERROR line too long")
                continue
            line = raw.decode("ascii", "replace").strip()
            if line:
                self.commandReceived.emit(line)
                self._handle(sock, line)

    # ------------------------------------------------------------ commands
    def _job(self, name):
        """A job by display name, short id or full id; None if unknown."""
        for j in self.station.jobs:
            short = j["pid"].split("/")[-1]
            if name in (j["name"], short, j["pid"]) or name.lower() in (
                    j["name"].lower(), short.lower()):
                return j["pid"]
        return None

    def _handle(self, sock, line):
        cmd, _, arg = line.partition(" ")
        cmd, arg = cmd.upper(), arg.strip()
        if cmd == "PING":
            self._send(sock, "PONG")
        elif cmd == "VERSION":
            self._send(sock, "VISIONSTATION %d" % PROTOCOL_VERSION)
        elif cmd == "STATUS":
            self._send(sock, "BUSY" if self.station.running else "READY")
        elif cmd in ("TRIGGER", "T"):
            self._trigger(sock, arg)
        elif cmd == "GET":
            self._get(sock, arg)
        elif cmd == "CODE":
            # the part's barcode from the line, for barcode-gated inspection
            gate = getattr(self.station, "barcode", None)
            if gate is None or not gate.enabled:
                self._send(sock, "ERROR barcode checking is off")
            else:
                ok, code, why = gate.scan(arg)
                self._send(sock, ("CODE OK %s" % code) if ok else ("CODE NG %s" % why))
                if ok:
                    self.codeScanned.emit(code)
        else:
            self._send(sock, "ERROR unknown command: %s" % cmd)

    def _trigger(self, sock, arg):
        tag = ""
        words = arg.split()
        if words and words[-1].upper().startswith("ID="):
            tag = words[-1][3:]
            arg = " ".join(words[:-1])
            if not tag or len(tag) > 32 or not all(c.isalnum() or c in "-_." for c in tag):
                self._send(sock, "ERROR ID must be 1-32 letters, digits, - _ or .")
                return
        suffix = (" ID=%s" % tag) if tag else ""
        if self.station.running or self._pending is not None:
            self._send(sock, "BUSY" + suffix)
            return
        if arg:
            pid = self._job(arg)
            if pid is None:
                self._send(sock, "ERROR no job %s%s" % (arg, suffix))
                return
            pids = [pid]
        else:
            pids = [j["pid"] for j in self.station.jobs]
        if not pids:
            self._send(sock, "ERROR no application open" + suffix)
            return
        gate = getattr(self.station, "barcode", None)
        if gate is not None and gate.enabled and gate.pending is None:
            self._send(sock, "ERROR scan the barcode first, or send CODE <barcode>" + suffix)
            return
        self._pending = {"sock": sock, "pids": pids, "suffix": suffix}
        self._run = {"results": {}, "errors": {}}
        started = self.station.run_once(pids)
        if not started:
            self._finish()                     # nothing could be acquired at all

    def _get(self, sock, arg):
        parts = arg.split(".")
        if len(parts) < 3:
            self._send(sock, "ERROR use GET <job>.<tool>.<value>")
            return
        pid = self._job(parts[0])
        res = self.station.last.get(pid) if pid else None
        tool = next((t for t in (res or {}).get("tools", []) if t["tool_id"] == parts[1]), None)
        key = ".".join(parts[2:])
        if tool is None:
            self._send(sock, "ERROR no result for %s.%s" % (parts[0], parts[1]))
            return
        val = tool.get(key) if key in ("status", "score", "message") else \
            (tool.get("values") or {}).get(key)
        if val is None or isinstance(val, (list, dict)):
            self._send(sock, "ERROR no value %s" % arg)
        else:
            self._send(sock, "VALUE %s" % (("%.6g" % val) if isinstance(val, float) else val))

    # ------------------------------------------------------------ results
    @staticmethod
    def _short(pid):
        return pid.split("/")[-1]

    def _result_line(self, pid, res):
        failed = [t["tool_id"] for t in res["tools"] if t["status"] != "pass"]
        return "RESULT %s %s %.0f %s" % (self._short(pid), res["verdict"],
                                         res.get("total_ms", 0.0), ",".join(failed) or "-")

    def _on_result(self, pid, res):
        self._run["results"][pid] = res
        if self._pending is None:
            self._run["errors"].pop(pid, None)     # inspected after all
        if self.broadcast:
            for sock in self.clients:
                if not (self._pending and sock is self._pending["sock"]):
                    self._send(sock, self._result_line(pid, res))

    def _on_error(self, pid, msg):
        self._run["errors"][pid] = msg

    def _on_finished(self):
        if self._pending is not None:
            self._finish()
            return
        run, self._run = self._run, {"results": {}, "errors": {}}
        # a job without a picture has an error and no result: it counts too,
        # or a controller that only listens lets the part go
        pids = list(run["results"]) + [p for p in run["errors"] if p not in run["results"]]
        if self.broadcast and pids:
            verdict = self._verdict(pids, run["results"], run["errors"])
            for sock in self.clients:
                self._send(sock, "DONE %s %d" % (verdict, len(pids)))

    def _no_picture(self):
        """No job had a picture and the run never began (picture files). A
        client's trigger is answered by _trigger itself."""
        if self._pending is None:
            self._on_finished()

    @staticmethod
    def _verdict(pids, results, errors):
        if any(p in errors or p not in results for p in pids):
            return "INCOMPLETE"
        return "PASS" if all(results[p]["verdict"] == "PASS" for p in pids) else "FAIL"

    def _finish(self):
        pend, self._pending = self._pending, None
        results, errors = self._run["results"], self._run["errors"]
        sfx = pend.get("suffix", "")
        for pid in pend["pids"]:
            if pid in results:
                self._send(pend["sock"], self._result_line(pid, results[pid]) + sfx)
            else:
                why = errors.get(pid, "not inspected").replace(" ", "-")[:60]
                self._send(pend["sock"], "RESULT %s ERROR 0 %s%s" % (self._short(pid), why, sfx))
        verdict = self._verdict(pend["pids"], results, errors)
        self._send(pend["sock"], "DONE %s %d%s" % (verdict, len(pend["pids"]), sfx))
        if self.broadcast:
            for sock in self.clients:
                if sock is not pend["sock"]:
                    self._send(sock, "DONE %s %d" % (verdict, len(pend["pids"])))
        self._run = {"results": {}, "errors": {}}
