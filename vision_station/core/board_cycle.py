"""One scanned board through every job of the application, one job at a time.

An application with a job per side of a board needs one picture per job, and
the operator turns the board between them. A scan starts a cycle: job 1's
picture is taken and inspected, then job 2 waits for the board to be placed
and Capture to be pressed, and so on. A new barcode is refused until every
job of this board has its picture inspected.

Each picture belongs to exactly one job: a capture is started for the job
the cycle is on, and only that job's result is accepted back. A result for
any other job (a stale run, a job editor's run) is not this board's.

Undo takes the last job's result back -- the board was placed the wrong way
round -- and the cycle waits for that job again; the jobs before it keep
their pictures.
"""
import time


class BoardCycle:
    def __init__(self, code, jobs):
        """jobs: [{"pid", "name"}] in the order the pictures are taken.
        code: the board's barcode; None when barcodes are off and Run starts
        the board (one camera, a job per side: one side per Run)."""
        self.code = code
        self.jobs = [dict(j) for j in jobs]
        self.index = 0                 # the job waiting for its picture
        self.results = {}              # pid -> result
        self.saved = {}                # pid -> picture paths written for it
        self.capturing = None          # pid whose picture is being taken/inspected
        self.started = time.time()
        self.finished = None

    # ---- where the board is ------------------------------------------
    @property
    def total(self):
        return len(self.jobs)

    @property
    def label(self):
        """The board's name on screen: its code, or 'without barcode'."""
        return self.code if self.code else "without barcode"

    @property
    def taken(self):
        """Jobs whose picture has been inspected."""
        return len(self.results)

    @property
    def done(self):
        return self.index >= len(self.jobs) and self.capturing is None

    @property
    def busy(self):
        return self.capturing is not None

    def current(self):
        """The job waiting for (or having) its picture taken; None when done."""
        return self.jobs[self.index] if self.index < len(self.jobs) else None

    def name_of(self, pid):
        return next((j["name"] for j in self.jobs if j["pid"] == pid), pid)

    def state_of(self, pid):
        """'pass' / 'fail' (inspected), 'busy' (being inspected), 'next'
        (waiting for its picture), 'waiting' (later)."""
        if pid in self.results:
            return "pass" if self.results[pid].get("verdict") == "PASS" else "fail"
        if pid == self.capturing:
            return "busy"
        cur = self.current()
        if cur is not None and cur["pid"] == pid:
            return "next"
        return "waiting"

    # ---- taking pictures ---------------------------------------------
    def begin(self):
        """The job whose picture is taken now; None when one is already being
        taken or the board is done."""
        if self.capturing is not None:
            return None
        cur = self.current()
        if cur is None:
            return None
        self.capturing = cur["pid"]
        return cur["pid"]

    def accept(self, pid, result, saved=None):
        """A result came back. True when it is this board's, for the job being
        captured; anything else is ignored, so no picture lands on the wrong job."""
        if pid != self.capturing or pid in self.results:
            return False
        self.results[pid] = result
        self.saved[pid] = [p for p in (saved or []) if p]
        self.capturing = None
        self.index += 1
        if self.index >= len(self.jobs):
            self.finished = time.time()
        return True

    def failed(self, pid):
        """No picture for the job (camera error): the same job waits again."""
        if pid == self.capturing:
            self.capturing = None
            return True
        return False

    def cancel_capture(self):
        """The run never started (nothing grabbed): wait for the same job."""
        self.capturing = None

    # ---- going back ----------------------------------------------------
    def can_undo(self):
        return self.capturing is None and self.index > 0 and not self.done

    def undo(self):
        """(pid, result, saved paths) of the job taken back, or None. The
        cycle then waits for that job's picture again."""
        if not self.can_undo():
            return None
        self.index -= 1
        pid = self.jobs[self.index]["pid"]
        res = self.results.pop(pid, None)
        saved = self.saved.pop(pid, [])
        self.finished = None
        return pid, res, saved

    # ---- the board's verdict -------------------------------------------
    def verdict(self):
        """PASS only when every job was inspected and passed."""
        if len(self.results) < len(self.jobs):
            return "FAIL"
        return "PASS" if all(r.get("verdict") == "PASS" for r in self.results.values()) \
            else "FAIL"

    def summary(self):
        return [{"pid": j["pid"], "name": j["name"],
                 "verdict": (self.results.get(j["pid"]) or {}).get("verdict", "")}
                for j in self.jobs]
