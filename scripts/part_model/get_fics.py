"""FICS-PCB (trust-hub.org): only the DSLR pictures and their annotations of
boards s1..s31 (no s13 DSLR), pulled out of the zips by range requests.
python get_fics.py <out dir>        -> <out dir>/s*/DSLR/{img,annotation}
The dataset's licence is not stated (the paper is CC BY): fine in-house; ask
the authors before shipping a model trained on it."""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

OUT = sys.argv[1]
U = "https://www.trust-hub.org/downloads/resource/data/fics-pcb/s%d.zip"
ZIP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "remotezip.py")


def one(k):
    for flt in ("s%d/DSLR/annotation/" % k, "s%d/DSLR/img/" % k):
        r = subprocess.run([sys.executable, "-I", ZIP, "get", U % k, OUT, flt],
                           capture_output=True, text=True)
        print("s%d %s %s" % (k, flt, "ok" if r.returncode == 0 else r.stderr.strip()[-300:]),
              flush=True)


with ThreadPoolExecutor(4) as ex:
    list(ex.map(one, [k for k in range(1, 32) if k != 13]))
