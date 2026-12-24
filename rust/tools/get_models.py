"""Fetches the public networks and the model runtime this app runs with, into
models/ and runtime/, by the Python app's own download scripts.

    python tools/get_models.py <Python app's folder> [folder to put them in]

Run it with a Python that has onnxruntime installed (tools/check.sh makes one
in .check/venv): on a Mac the runtime is copied from that package. On Windows
put the DirectML build of onnxruntime.dll beside the program instead."""
import glob
import os
import shutil
import sys

repo = os.path.abspath(sys.argv[1])
to = os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(repo, "scripts"))
import get_cv_ai_models
import get_ocr_models

get_ocr_models.DEST = os.path.join(to, "models", "ocr")
get_cv_ai_models.DEST = os.path.join(to, "models", "cvai")
get_ocr_models.main(["--small"], say=lambda s: None if "%" in s else print(s))
get_cv_ai_models.main()
import onnxruntime
os.makedirs(os.path.join(to, "runtime"), exist_ok=True)
for f in glob.glob(os.path.join(os.path.dirname(onnxruntime.__file__), "capi", "libonnxruntime*.dylib")):
    shutil.copyfile(f, os.path.join(to, "runtime", "libonnxruntime.dylib"))
    print("runtime/libonnxruntime.dylib")
