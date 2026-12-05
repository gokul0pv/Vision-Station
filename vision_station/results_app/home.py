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


def package_id(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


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
            return root, info["app_id"], manifest
    shutil.rmtree(folder, ignore_errors=True)
    os.makedirs(root, exist_ok=True)
    app_id = package.import_package(path, root)
    with open(done, "w", encoding="utf-8") as f:
        json.dump({"app_id": app_id, "package": os.path.abspath(path)}, f)
    return root, app_id, manifest
