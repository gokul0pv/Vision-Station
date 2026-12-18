"""The trainer (vforge.exe) never outlives the app, and never runs twice on
one job.

2026-12-11: the app died during a teaching run, its trainer kept going alone,
and the next teaching started a second one beside it on the same graphics
card and the same folder: each pass took 376-1022 s instead of ~110 s (3+
hours shown instead of ~75 min), and both wrote the same weight files.

Two guards, both always on:
  tie_to_app(proc)   Windows job object with KILL_ON_JOB_CLOSE: when this
                     process ends -- closed, crashed, ended in Task Manager --
                     Windows ends the trainer too.
  stop_stale(...)    before a teaching run touches its folder: any trainer
                     still working there (its pid file, or any process of the
                     trainer's name whose command line names the folder) is
                     ended and waited for.
"""
import os
import subprocess
import time

PID_FILE = "trainer.pid"
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_job = None          # the one job handle; kept open for the app's whole life


# -- Windows job object ------------------------------------------------------
def _kernel32():
    import ctypes
    from ctypes import wintypes
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype = wintypes.HANDLE
    k.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
    k.SetInformationJobObject.restype = wintypes.BOOL
    k.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int,
                                          ctypes.c_void_p, wintypes.DWORD)
    k.AssignProcessToJobObject.restype = wintypes.BOOL
    k.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    k.OpenProcess.restype = wintypes.HANDLE
    k.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    k.QueryFullProcessImageNameW.restype = wintypes.BOOL
    k.QueryFullProcessImageNameW.argtypes = (wintypes.HANDLE, wintypes.DWORD,
                                             wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD))
    k.GetExitCodeProcess.restype = wintypes.BOOL
    k.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
    k.CloseHandle.argtypes = (wintypes.HANDLE,)
    return ctypes, wintypes, k


def _make_job():
    ctypes, wintypes, k = _kernel32()

    class BASIC(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class IO(ctypes.Structure):
        _fields_ = [(n, ctypes.c_uint64) for n in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    class EXTENDED(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", BASIC), ("IoInfo", IO),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    job = k.CreateJobObjectW(None, None)
    if not job:
        return None
    info = EXTENDED()
    info.BasicLimitInformation.LimitFlags = 0x2000      # KILL_ON_JOB_CLOSE
    if not k.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
        k.CloseHandle(job)                              # 9 = ExtendedLimitInformation
        return None
    return job


def tie_to_app(proc):
    """The child process ends when this app ends, however it ends. True when
    tied (always False off Windows, where it is not needed for the line)."""
    global _job
    if os.name != "nt":
        return False
    try:
        if _job is None:
            _job = _make_job()
        if not _job:
            return False
        _, _, k = _kernel32()
        return bool(k.AssignProcessToJobObject(_job, int(proc._handle)))
    except Exception:
        return False


# -- leftover trainers -------------------------------------------------------
def _image_name(pid):
    """Lower-case file name of a running process, or None if it is gone."""
    if os.name == "nt":
        try:
            ctypes, wintypes, k = _kernel32()
            h = k.OpenProcess(0x1000, False, int(pid))  # QUERY_LIMITED_INFORMATION
            if not h:
                return None
            try:
                code = wintypes.DWORD()
                if k.GetExitCodeProcess(h, ctypes.byref(code)) and code.value != 259:
                    return None                         # 259 = STILL_ACTIVE
                buf = ctypes.create_unicode_buffer(1024)
                n = wintypes.DWORD(len(buf))
                if not k.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(n)):
                    return None
                return os.path.basename(buf.value).lower()
            finally:
                k.CloseHandle(h)
        except Exception:
            return None
    try:
        import psutil
        return psutil.Process(int(pid)).name().lower()
    except Exception:
        return None


def _kill_tree(pid):
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                           capture_output=True, timeout=15, creationflags=_NO_WINDOW)
        else:
            os.kill(int(pid), 9)
    except Exception:
        pass


def _scan(folder, exe_name):
    """pids of exe_name processes whose command line names folder (needs
    psutil; [] without it -- the pid file still covers the usual case)."""
    try:
        import psutil
    except ImportError:
        return []
    want = os.path.normcase(os.path.abspath(folder))
    found = []
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if (p.info["name"] or "").lower() != exe_name:
                continue
            line = os.path.normcase(" ".join(p.info["cmdline"] or []))
            if want in line and p.info["pid"] != os.getpid():
                found.append(p.info["pid"])
        except Exception:
            continue
    return found


def stop_stale(folder, exe, wait_s=10.0):
    """End every trainer still working in folder (a job's advanced folder),
    and wait until they are gone so their files can be deleted. exe is the
    trainer's program (its file name is what a leftover must be). Returns the
    pids ended."""
    if not exe:
        return []
    exe_name = os.path.basename(exe).lower()
    pids = set(_scan(folder, exe_name))
    pid_path = os.path.join(folder, PID_FILE)
    try:
        with open(pid_path, encoding="utf-8") as f:
            pid = int(f.read().split()[0])
        if pid != os.getpid() and _image_name(pid) == exe_name:
            pids.add(pid)
    except (OSError, ValueError, IndexError):
        pass
    ended = sorted(pids)
    for pid in ended:
        _kill_tree(pid)
    end = time.time() + wait_s
    while pids and time.time() < end:
        pids = {p for p in pids if _image_name(p) == exe_name}
        if pids:
            time.sleep(0.2)
    clear_pid(folder)
    return ended


def write_pid(folder, pid):
    try:
        with open(os.path.join(folder, PID_FILE), "w", encoding="utf-8") as f:
            f.write("%d\n" % pid)
    except OSError:
        pass


def clear_pid(folder):
    try:
        os.remove(os.path.join(folder, PID_FILE))
    except OSError:
        pass
