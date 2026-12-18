"""The engine process: the jobs' recipes, models and inspections, away from
the window.

Inspections ran on a thread of the window's process: OpenCV and the networks
release Python's lock while they work, but the checks' Python code holds it,
and the window stuttered for as long as an inspection ran. Here they run in a
process of their own, so nothing they do can hold the window up.

The window keeps the camera, light and scanner; this process never imports
them (or any window code). It is started by `spawn()` and spoken to over a
pipe:

    in:  ("load", root, [pid, ...])       the application's jobs, from disk
         ("reload", pid)                   a job saved or retrained: read again
         ("inspect", seq, pid, ref, spec, code, rule)
                                           ref: the picture (shm.ArrayRef);
                                           spec: the recipe as it is now
         ("release", [block names])        result pictures the window has copied
         ("modules",) / ("held",)          for tests
         ("stop",)
    out: ("loaded", n, seconds) ("reloaded", pid) ("warmed", seconds)
         ("done", seq, pid, packed result) ("failed", seq, pid, text)
         ("modules", [names]) ("held", [names])
"""
import multiprocessing
import os
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor


def _apply_device():
    """The same GPU/CPU choice as the window (system_profile)."""
    try:
        from vision_station.core import system_profile
        system_profile.apply_device()
    except Exception as e:
        print("[engine] PC not profiled: %s" % e)


class _Engine:
    def __init__(self, conn, workers):
        self.conn = conn
        self.send_lock = threading.Lock()
        self.store = None
        self.projects = {}
        self.pool = ThreadPoolExecutor(max_workers=max(1, int(workers)),
                                       thread_name_prefix="inspect")

    def send(self, msg):
        with self.send_lock:
            try:
                self.conn.send(msg)
            except (BrokenPipeError, OSError, EOFError):
                pass                          # the window is gone

    # ---- jobs -------------------------------------------------------------
    def load(self, root, pids):
        from vision_station.core.engine import ProjectStore
        t0 = time.perf_counter()
        self.store = ProjectStore(root)

        def read(pid):
            # a job deleted while this ran: skipped, the engine stays up (12-18
            # one missing folder ended the whole engine process)
            try:
                return self.store.reload(pid)
            except Exception as e:
                print("[engine] %s not loaded: %s" % (pid, e))
                return None
        if len(pids) > 1:
            with ThreadPoolExecutor(min(8, len(pids)), thread_name_prefix="job-load") as ex:
                loaded = list(ex.map(read, pids))
        else:
            loaded = [read(pid) for pid in pids]
        self.projects = {pid: p for pid, p in zip(pids, loaded) if p is not None}
        self.send(("loaded", len(self.projects), time.perf_counter() - t0))
        threading.Thread(target=self.warm, name="engine-warm-up", daemon=True).start()

    def warm(self):
        """The slow engines started before the first part arrives."""
        t0 = time.perf_counter()
        try:
            from vision_station.tools import ocr_engine
            ocr_engine.status()
        except Exception:
            pass
        try:
            from vision_station.core import advanced
            w = advanced.warm(list(self.projects.values()))
            if w is not None and hasattr(w, "join"):
                w.join()
        except Exception:
            pass
        self.send(("warmed", time.perf_counter() - t0))

    def reload(self, pid):
        if self.store is not None:
            try:
                self.projects[pid] = self.store.reload(pid)
            except Exception as e:
                print("[engine] %s not reloaded: %s" % (pid, e))
        self.send(("reloaded", pid))

    # ---- inspecting ----------------------------------------------------
    def inspect(self, seq, pid, ref, spec, code, rule):
        from vision_station.engine import shm
        try:
            image = shm.take(shm.ArrayRef(*ref))
            p = self.projects[pid]
            tools = p.build_tools(spec) if spec is not None else None
            res = p.inspect(image, source="quickbuild", keep_images=True, tools=tools,
                            barcode=code, code_rule=rule)
            self.send(("done", seq, pid, shm.pack(res)))
        except Exception as e:
            traceback.print_exc()
            self.send(("failed", seq, pid, "%s: %s" % (type(e).__name__, e)))

    # ---- the loop ----------------------------------------------------------
    def serve(self):
        from vision_station.engine import shm
        while True:
            try:
                msg = self.conn.recv()
            except (EOFError, OSError):
                break                           # the window closed the pipe
            kind = msg[0]
            if kind == "stop":
                break
            if kind == "load":
                self.load(msg[1], list(msg[2]))
            elif kind == "reload":
                self.reload(msg[1])
            elif kind == "inspect":
                self.pool.submit(self.inspect, *msg[1:])
            elif kind == "release":
                for name in msg[1]:
                    shm.release(name)
            elif kind == "modules":
                self.send(("modules", sorted(n for n in sys.modules)))
            elif kind == "held":
                self.send(("held", shm.held()))
        self.pool.shutdown(wait=True)
        for name in shm.held():
            shm.release(name)


def serve(conn, workers=1):
    """The engine process's main: until ("stop",) or the pipe closes."""
    os.environ.setdefault("VS_ENGINE_PROCESS", "1")
    _apply_device()
    _Engine(conn, workers).serve()
    try:
        conn.close()
    except OSError:
        pass


def spawn(workers=1):
    """(process, connection) of a new engine process. The same Python (or,
    frozen, the same exe through multiprocessing's freeze support)."""
    ctx = multiprocessing.get_context("spawn")
    mine, theirs = ctx.Pipe(duplex=True)
    proc = ctx.Process(target=serve, args=(theirs, workers), name="vs-engine", daemon=True)
    proc.start()
    theirs.close()
    return proc, mine
