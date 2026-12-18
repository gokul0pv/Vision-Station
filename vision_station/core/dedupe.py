"""Identical pictures in the projects folder kept once on disk (hard links).

Advanced training puts every good picture it took into each check's
training/<check>/ok folder -- as hard links: one file on disk under many
names. A copy of the folder (Explorer, a zip, the exe's projects folder)
makes each name a file of its own: a line job's 16 pictures x 94 checks
became 1,509 files, 40 GB, and the first run decoded every one of them
(51 s, 3.8 GB of memory, instead of 12 s and 1.7 GB).

link_duplicates() finds files with the same size, the same modification
time and the same name (an "advanced_" prefix aside), checks they are
byte for byte the same, and makes them one file again. Files already
linked are skipped without being read, so after the first pass it costs
a directory walk.
"""
import os
import threading

PICTURE_EXT = (".png", ".jpg", ".jpeg", ".avif", ".bmp", ".tif", ".tiff")
_CHUNK = 1 << 20


def _same_bytes(a, b):
    try:
        with open(a, "rb") as fa, open(b, "rb") as fb:
            while True:
                x, y = fa.read(_CHUNK), fb.read(_CHUNK)
                if x != y:
                    return False
                if not x:
                    return True
    except OSError:
        return False


def _key(path, st):
    name = os.path.basename(path).lower()
    if name.startswith("advanced_"):
        name = name[len("advanced_"):]
    return (st.st_size, st.st_mtime_ns, name)


def _link_over(keep, dup):
    """dup replaced by a hard link to keep; the old file kept until the link
    is in place (renamed aside), so a failure loses nothing."""
    aside = dup + ".dedupe-old"
    try:
        os.replace(dup, aside)
    except OSError:
        return False
    try:
        os.link(keep, dup)
    except OSError:
        try:
            os.replace(aside, dup)
        except OSError:
            pass
        return False
    try:
        os.remove(aside)
    except OSError:
        pass
    return True


def link_duplicates(root, stop=None):
    """(files linked, bytes freed) under root. stop: an Event that ends it."""
    groups = {}
    for d, _dirs, files in os.walk(root):
        for f in files:
            if f.endswith(".dedupe-old"):
                # left by a pass that was killed between rename and link
                p = os.path.join(d, f)
                orig = p[:-len(".dedupe-old")]
                try:
                    if os.path.exists(orig):
                        os.remove(p)
                    else:
                        os.replace(p, orig)
                except OSError:
                    pass
                continue
            if f == "model.pt" and os.path.basename(d) == "advanced" and                     os.path.isfile(os.path.join(d, "model.onnx")):
                # an earlier YOLO teaching's weights (~40 MB): nothing reads
                # them now -- the job runs model.onnx, a re-teach starts fresh
                try:
                    os.remove(os.path.join(d, f))
                except OSError:
                    pass
                continue
            if not f.lower().endswith(PICTURE_EXT):
                continue
            p = os.path.join(d, f)
            try:
                st = os.stat(p)
            except OSError:
                continue
            if st.st_size < 4096:
                continue
            groups.setdefault(_key(p, st), []).append((p, st))
    linked, freed = 0, 0
    for (size, _m, _n), items in groups.items():
        if stop is not None and stop.is_set():
            break
        if len(items) < 2:
            continue
        by_ino = {}
        for p, st in items:
            by_ino.setdefault((st.st_dev, st.st_ino), []).append(p)
        if len(by_ino) < 2:
            continue                       # all one file already
        # the inode with most names kept; the others linked to it if equal
        inodes = sorted(by_ino.values(), key=len, reverse=True)
        keep = inodes[0][0]
        for names in inodes[1:]:
            if stop is not None and stop.is_set():
                break
            if not _same_bytes(keep, names[0]):
                continue
            for dup in names:
                if _link_over(keep, dup):
                    linked += 1
            freed += size
    return linked, freed


_started = set()


def link_in_background(root):
    """link_duplicates(root) once per process on a low-priority daemon
    thread; never stops the application."""
    root = os.path.abspath(root)
    if root in _started or not os.path.isdir(root):
        return None
    _started.add(root)

    def work():
        try:
            n, b = link_duplicates(root)
            if n:
                print("[dedupe] %d identical pictures linked, %.1f GB freed in %s"
                      % (n, b / 1e9, root))
        except Exception as e:
            print("[dedupe] %s" % e)
    t = threading.Thread(target=work, name="dedupe", daemon=True)
    t.start()
    return t
