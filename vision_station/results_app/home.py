"""Where an opened package lives on this PC.

A package is unpacked once into its own folder, named by the package's
contents (SHA-256), under %LOCALAPPDATA%\\VisionResult\\apps. Opening the same
package again uses that folder -- with the image sources changed here still
changed. A new export of the application is a different package and starts
from what was taught.
"""
import hashlib
import json
import os
import shutil

APP_NAME = "VisionResult"


def base_folder():
    root = os.environ.get("VS_RESULT_HOME") or os.path.join(
        os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), APP_NAME)
    return os.path.join(root, "apps")


def _hash_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


def package_id(path):
    """The package's contents' id. Remembered by its path, size and time:
    hashing a 1 GB package took 4 s of every start (more with the disk
    cold) before the window appeared. A new export has another time and
    size, and is hashed."""
    try:
        st = os.stat(path)
    except OSError:
        return _hash_file(path)                 # raises as it always did
    key = "%s|%d|%d" % (os.path.normcase(os.path.abspath(path)), st.st_size, st.st_mtime_ns)
    index = os.path.join(base_folder(), "ids.json")
    try:
        with open(index, encoding="utf-8") as f:
            known = json.load(f)
    except (OSError, ValueError):
        known = {}
    if isinstance(known.get(key), str):
        return known[key]
    pid = _hash_file(path)
    known = {k: v for k, v in known.items()
             if not k.startswith(key.rsplit("|", 2)[0] + "|")}   # this path's older exports
    known[key] = pid
    try:
        from vision_station.core import atomic
        os.makedirs(os.path.dirname(index), exist_ok=True)
        atomic.write_json(index, known)
    except OSError:
        pass                                    # hashed again next time, that is all
    return pid


def unpack(path):
    """(projects root, app id, manifest) for package `path`, unpacked if it
    is not already. A half-unpacked folder (a crash) is unpacked again."""
    from vision_station.core import package
    from vision_station.core.vsruntime import read_manifest
    manifest = read_manifest(path)
    folder = os.path.join(base_folder(), package_id(path))
    root = os.path.join(folder, "projects")
    done = os.path.join(folder, "unpacked.json")
    if os.path.isfile(done):
        with open(done, encoding="utf-8") as f:
            info = json.load(f)
        if os.path.isdir(os.path.join(root, info.get("app_id", ""))):
            _touch(done)
            prune(keep=folder)
            return root, info["app_id"], manifest
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(root, exist_ok=True)
    app_id = package.import_package(path, root)
    with open(done, "w", encoding="utf-8") as f:
        json.dump({"app_id": app_id, "package": os.path.abspath(path)}, f)
    prune(keep=folder)
    return root, app_id, manifest


KEEP = 2      # unpacked packages kept: the one open and the one before


def _touch(path):
    try:
        os.utime(path, None)
    except OSError:
        pass


def prune(keep=None, n=KEEP):
    """Older unpacked packages deleted: every export opened was kept for
    ever (7 GB on the line PC, 12-11). The n most recently opened stay --
    their image sources changed here with them; `keep` always."""
    base = base_folder()
    try:
        entries = [os.path.join(base, d) for d in os.listdir(base)]
    except OSError:
        return []

    def used(d):
        try:
            return os.path.getmtime(os.path.join(d, "unpacked.json"))
        except OSError:
            return 0.0
    dirs = sorted((d for d in entries if os.path.isdir(d)), key=used, reverse=True)
    gone = []
    for d in dirs[n:]:
        if keep and os.path.normcase(os.path.abspath(d)) == os.path.normcase(os.path.abspath(keep)):
            continue
        shutil.rmtree(d, ignore_errors=True)
        gone.append(d)
    return gone
