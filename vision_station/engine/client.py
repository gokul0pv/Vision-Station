"""The window's side of the engine process.

EngineClient gives the station the same signals its inspection thread gave
(done, failed, finished, warmed), so the board cycle, the result app and
everything listening to the station keep working unchanged. A reader thread
turns the engine's replies into those signals (Qt queues them to the
window's thread) and copies result pictures out of shared memory there, off
the window's thread.

An engine that dies mid-run fails that run's jobs ("engine stopped") and
finishes the run, so a board stays on the same side; a new engine is
started once and told to load the same jobs (`restarted`). If none can be
started, `alive` is False and the station inspects on its own thread again.
"""
import threading

from PySide6.QtCore import QObject, Signal

from vision_station.engine import host, shm

STOPPED = "engine stopped"


class EngineClient(QObject):
    done = Signal(int, str, object)          # sequence, job id, result
    failed = Signal(int, str, str)
    finished = Signal(int)
    warmed = Signal(float)
    loaded = Signal(int)
    reloaded = Signal(str)
    restarted = Signal(str)

    def __init__(self, workers=1, spawn=None):
        super().__init__()
        self.workers = workers
        self._spawn = spawn or host.spawn
        self.process = None
        self.conn = None
        self.alive = False
        self._closing = False
        self._restarts = 0
        self._app = None                     # (root, pids) to load again after a restart
        self._lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._outstanding = {}               # seq -> {pid: ArrayRef}
        self._reader = None

    # ---- the process ------------------------------------------------------
    def _start(self):
        try:
            self.process, self.conn = self._spawn(self.workers)
        except Exception as e:
            print("[engine] not started: %s" % e)
            self.process, self.conn, self.alive = None, None, False
            return False
        self.alive = True
        self._reader = threading.Thread(target=self._read, args=(self.conn, self.process),
                                        name="engine-reader", daemon=True)
        self._reader.start()
        return True

    def _send(self, msg):
        conn = self.conn
        if conn is None:
            return False
        with self._send_lock:
            try:
                conn.send(msg)
                return True
            except (BrokenPipeError, OSError, EOFError):
                return False

    # ---- asking ---------------------------------------------------------
    def load(self, root, pids):
        """The application's jobs, loaded by the engine from disk."""
        self._app = (root, list(pids))
        if self.process is None and not self._start():
            return False
        return self._send(("load", root, list(pids)))

    def reload(self, pid):
        return self._send(("reload", pid))

    def warm_up(self):
        """The engine warms itself up as it loads; kept for the station's API."""

    def run(self, seq, jobs):
        """jobs: [(pid, project, image, spec snapshot, code, rule)] -- the
        project is not sent; the engine has its own, loaded from disk."""
        with self._lock:
            out = self._outstanding.setdefault(seq, {})
        if not jobs:
            self.finished.emit(seq)
            return
        for job in jobs:
            pid, _project, image, spec = job[:4]
            code = job[4] if len(job) > 4 else None
            rule = job[5] if len(job) > 5 else None
            ref = shm.put(image)
            with self._lock:
                out[pid] = ref
            if not self._send(("inspect", seq, pid, tuple(ref), spec, code, rule)):
                self._job_over(seq, pid)
                self.failed.emit(seq, pid, STOPPED)
                self._maybe_finished(seq)

    # ---- replies ----------------------------------------------------------
    def _job_over(self, seq, pid):
        with self._lock:
            ref = self._outstanding.get(seq, {}).pop(pid, None)
        if ref is not None:
            shm.release(ref)

    def _maybe_finished(self, seq):
        with self._lock:
            over = seq in self._outstanding and not self._outstanding[seq]
            if over:
                del self._outstanding[seq]
        if over:
            self.finished.emit(seq)

    def _read(self, conn, proc):
        while True:
            try:
                msg = conn.recv()
            except (EOFError, OSError):
                break
            kind = msg[0]
            if kind == "done":
                _k, seq, pid, packed = msg
                taken = []
                try:
                    res = shm.unpack(packed, taken)
                except Exception as e:
                    res = None
                    self._send(("release", taken))
                    self._job_over(seq, pid)
                    self.failed.emit(seq, pid, "result lost: %s" % e)
                    self._maybe_finished(seq)
                    continue
                self._send(("release", taken))
                self._job_over(seq, pid)
                self.done.emit(seq, pid, res)
                self._maybe_finished(seq)
            elif kind == "failed":
                _k, seq, pid, text = msg
                self._job_over(seq, pid)
                self.failed.emit(seq, pid, text)
                self._maybe_finished(seq)
            elif kind == "loaded":
                self.loaded.emit(int(msg[1]))
            elif kind == "reloaded":
                self.reloaded.emit(msg[1])
            elif kind == "warmed":
                self.warmed.emit(float(msg[1]))
        if self._closing or conn is not self.conn:
            return
        self._died(proc)

    def _died(self, proc):
        """The engine went away mid-life: its runs failed and finished, and
        a new one started once with the same jobs."""
        try:
            proc.join(1)
        except Exception:
            pass
        self.alive = False
        with self._lock:
            pending = {seq: list(jobs) for seq, jobs in self._outstanding.items()}
        for seq, pids in pending.items():
            for pid in pids:
                self._job_over(seq, pid)
                self.failed.emit(seq, pid, STOPPED)
            self._maybe_finished(seq)
        if self._closing:
            return
        self._restarts += 1
        if self._start() and self._app is not None:
            self._send(("load",) + (self._app[0], self._app[1]))
            self.restarted.emit(STOPPED)

    # ---- closing ------------------------------------------------------------
    def close(self, timeout_s=10.0):
        """Stop the engine and wait for it; nothing is left running."""
        self._closing = True
        proc, conn = self.process, self.conn
        if conn is not None:
            self._send(("stop",))
        if proc is not None:
            proc.join(timeout_s)
            if proc.is_alive():
                proc.kill()
                proc.join(5)
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass
        with self._lock:
            pending = [ref for jobs in self._outstanding.values() for ref in jobs.values()]
            self._outstanding.clear()
        for ref in pending:
            shm.release(ref)
        self.alive = False
