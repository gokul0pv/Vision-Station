"""Reads with the Python app what the Rust one wrote (crates/vs-package/tests/
agree.rs): its AVIF pictures and its packages. Ends with an error when Python
reads something else than was meant.

    python tools/check_package.py <Python app's folder> <recordings> [<folder the Rust test wrote>]"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO, CASES = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
RUST = os.path.abspath(sys.argv[3]) if len(sys.argv) > 3 else os.path.join(CASES, "rust")
os.environ["VS_OCR_MODELS"] = os.path.join(HERE, "models", "ocr")
os.environ["VISION_STATION_CACHE"] = os.path.join(RUST, "cache-python")
sys.dont_write_bytecode = True
sys.path.insert(0, REPO)
import cv2
import numpy as np
from vision_station import paths
paths.MODELS = os.path.join(HERE, "models")
from vision_station.core import imio, package, vsruntime

rows = [json.loads(line) for line in open(os.path.join(CASES, "package.jsonl"), encoding="utf-8")]
bad = []


def psnr(a, b):
    return 10 * np.log10(65025 / max(1e-9, float(np.mean((a.astype(float) - b.astype(float)) ** 2))))


def avif():
    """A picture written by Rust is at most this much worse than Python's of
    the same quality (dB), and at most this much larger."""
    worse, larger = 1.0, 1.6
    for r in rows:
        if r["kind"] != "avif" or "quality" not in r:
            continue
        name = os.path.join(CASES, r["name"])
        mine = os.path.join(RUST, os.path.basename(name) + ".avif")
        img, got = cv2.imread(name + ".png"), imio.imread(mine)
        a, b = psnr(img, imio.imread(name + ".avif")), psnr(img, got)
        size = [os.path.getsize(name + ".avif"), os.path.getsize(mine)]
        print("  avif %s q%s: python %.1f dB %d bytes, rust %.1f dB %d bytes" % (r["name"], r["quality"], a, size[0], b, size[1]))
        if b < a - worse or size[1] > size[0] * larger + 400 or imio.read_info(mine) != r["read"]:
            bad.append("%s: %s" % (r["name"], imio.read_info(mine)))


def bare(raw):
    raw = json.loads(json.dumps(raw, default=lambda o: o.item() if hasattr(o, "item") else None))
    for k in ("id", "timestamp", "total_ms", "images", "records", "input_image"):
        raw.pop(k, None)
    for t in raw["tools"]:
        t.pop("ms", None)
    return raw


def packages():
    """Every package Rust wrote is imported and run by Python: the same files
    as from Python's own package, the same results as recorded."""
    root = os.path.join(RUST, "python-imported")
    for d in (root, os.environ["VISION_STATION_CACHE"]):
        shutil.rmtree(d, ignore_errors=True)
    os.makedirs(root)

    def files(d):
        return {os.path.relpath(os.path.join(r, f), d): vsruntime._sha256_file(os.path.join(r, f))
                for r, _d, fs in os.walk(d) for f in fs}
    n = 0
    for r in rows:
        if r["kind"] != "export":
            continue
        name = "%s%s%s.vsp" % (r["app"], "_t" if r["training"] else "", "" if r["runtime"] else "_n")
        got = [files(os.path.join(root, package.import_package(os.path.join(d, "vsp", name), root))) for d in (CASES, RUST)]
        n += 1
        if got[0] != got[1] or not got[0]:
            bad.append("%s: files differ: %s" % (name, sorted(set(got[0].items()) ^ set(got[1].items()))[:4]))
    m = 0
    apps = {}
    for r in rows:
        if r["kind"] != "run":
            continue
        app = apps.setdefault(r["app"], vsruntime.load(os.path.join(RUST, "vsp", r["app"] + ".vsp")))
        raw = json.loads(json.dumps(bare(app.run(os.path.join(CASES, "pics", r["picture"]), r["job"]).raw)).replace(CASES, "<OUT>"))
        m += 1
        if raw != bare(r["raw"]):
            bad.append("%s %s %s: result differs" % (r["app"], r["job"], r["picture"]))
    print("  packages by Rust: %d imported, %d runs in Python" % (n, m))


avif()
packages()
print("%d differ" % len(bad))
for b in bad:
    print("  ", b)
sys.exit(bool(bad))
