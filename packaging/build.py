"""Build the Windows application: dist/VisionStation/VisionStation.exe, and a
zip of that folder to copy to another PC.

    python packaging/build.py            build and zip
    python packaging/build.py --no-zip   build only
    python packaging/build.py --install-only
                                         put the last build in place (it is
                                         left in build/dist_new when the
                                         program was running), then zip

Needs PyInstaller (pip install pyinstaller) and the networks in models/
(scripts/get_ocr_models.py, scripts/make_backbone.py, scripts/make_part_model.py).
The target PC needs nothing installed: Python, Qt, OpenCV, ONNX Runtime and
the Basler camera driver are all inside the folder. A GPU is used through
DirectML when there is one.
"""
import os
import shutil
import subprocess
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WORK = os.path.join(ROOT, "build", "app")
DIST = os.path.join(ROOT, "dist")
sys.path.insert(0, ROOT)

README = """Vision Station {version}
=======================

Start:        VisionStation.exe
Classic UI:   VisionStation.exe --classic
Result only:  VisionResult.exe [package.vsp] -- runs an exported application
              (File > Export Package) on the line and shows its results;
              nothing can be taught there. It reopens the last package.
Your work:    the projects folder beside VisionStation.exe (created on first
              start, with a demo inside); logs in the logs folder.

Settings (the gear, top right) holds the camera's IP address and every camera
setting, where result pictures are saved, the line connection, appearance and
Operator Mode. Close Pylon Viewer before starting: a GigE camera accepts one
program at a time.

Trained models and text reading run on the graphics card when there is one.
To keep them on the CPU, start from a command prompt with
    set VS_DEVICE=CPU
    VisionStation.exe
"""

VERSION_FILE = """VSVersionInfo(
  ffi=FixedFileInfo(filevers=({v0}, {v1}, {v2}, 0), prodvers=({v0}, {v1}, {v2}, 0),
                    mask=0x3f, flags=0x0, OS=0x40004, fileType=0x1, subtype=0x0, date=(0, 0)),
  kids=[
    StringFileInfo([StringTable('040904B0', [
      StringStruct('CompanyName', 'Gokul PV'),
      StringStruct('FileDescription', 'Vision Station - machine-vision inspection'),
      StringStruct('FileVersion', '{version}'),
      StringStruct('InternalName', 'VisionStation'),
      StringStruct('LegalCopyright', '(c) 2026 Gokul PV - MIT licence'),
      StringStruct('OriginalFilename', 'VisionStation.exe'),
      StringStruct('ProductName', 'Vision Station'),
      StringStruct('ProductVersion', '{version}')])]),
    VarFileInfo([VarStruct('Translation', [1033, 1200])])
  ]
)
"""


def version():
    import vision_station
    return vision_station.__version__


def make_icon(path):
    """The application's icon (assets/icon, made by scripts/make_icon.py) as
    the .exe's .ico -- every size drawn at its own size."""
    import shutil
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import make_icon as mk
    shutil.copyfile(mk.main(), path)


def make_result_icon(path):
    """VisionResult.exe's own icon: the viewfinder mark (results_app/logo.py)."""
    from PySide6.QtGui import QGuiApplication
    app = QGuiApplication.instance() or QGuiApplication(["build"])
    from vision_station.results_app import logo
    logo.write_ico(path)
    del app


def write_stamp(fresh):
    """_internal/build_stamp.txt: when this was built, from which commit,
    and whether the source had uncommitted changes (paths.build_stamp()).
    The exes write it to crash.log and light.log at start."""
    import datetime
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "vision_station"],
                               cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        commit, dirty = "", ""
    stamp = "%s %s%s" % (datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
                         commit or "nogit", "+changes" if dirty else "")
    with open(os.path.join(fresh, "_internal", "build_stamp.txt"), "w", encoding="utf-8") as f:
        f.write(stamp + "\n")
    print("  stamp:       %s" % stamp)
    return stamp


def install(fresh, app_dir):
    """The new program files into app_dir; everything else there (projects,
    logs, anything the operator made) is left as it is. Returns the names
    kept."""
    os.makedirs(app_dir, exist_ok=True)
    # a running VisionStation.exe / VisionResult.exe: its files cannot be
    # replaced, and stopping half way would leave a broken program -- the
    # new build is left in build\dist_new instead
    for exe in ("VisionStation.exe", "VisionResult.exe"):
        path = os.path.join(app_dir, exe)
        if os.path.isfile(path):
            try:
                open(path, "r+b").close()
            except OSError:
                raise SystemExit("  %s is running - close it and build again (the new build "
                                 "is in %s, nothing in %s was changed)" % (exe, fresh, app_dir))
    # smoke() creates logs/engine-selftest.txt in the fresh build. Never
    # install that directory over the line's logs, or ship it in the zip.
    program = set(os.listdir(fresh)) - {"logs", "projects"}
    for name in program:
        old = os.path.join(app_dir, name)
        if os.path.isdir(old):
            shutil.rmtree(old)
        elif os.path.exists(old):
            os.remove(old)
        src = os.path.join(fresh, name)
        if os.path.isdir(src):
            shutil.copytree(src, old)
        else:
            shutil.copy2(src, old)
    return sorted(n for n in os.listdir(app_dir) if n not in program)


def smoke(app_dir):
    """The packed program checked before it goes anywhere: the engine
    process starts from the exe with no window code in it, and Qt Quick
    draws (the Inspect view). Written to build/packed-smoke.log."""
    lines, ok = [], True
    for name, flag, want in (("VisionStation.exe", "--engine-selftest", "engine ok"),
                             ("VisionStation.exe", "--quick-probe", "quick ok"),
                             ("VisionResult.exe", "--result-selftest", "result ok")):
        exe = os.path.join(app_dir, name)
        try:
            r = subprocess.run([exe, flag], capture_output=True, text=True, timeout=120,
                               cwd=app_dir)
            out = (r.stdout or "") + (r.stderr or "")
            log = os.path.join(app_dir, "logs", "engine-selftest.txt")
            if want not in out and flag == "--engine-selftest" and os.path.isfile(log):
                with open(log, encoding="utf-8") as f:   # the exe has no console
                    out += f.read()
            good = r.returncode == 0 and want in out
        except Exception as e:
            out, good = str(e), False
        ok = ok and good
        lines.append("%s %s -> %s\n%s" % (exe, flag, "ok" if good else "FAILED", out.strip()))
    os.makedirs(os.path.join(ROOT, "build"), exist_ok=True)
    with open(os.path.join(ROOT, "build", "packed-smoke.log"), "w", encoding="utf-8") as f:
        f.write("\n\n".join(lines) + "\n")
    print("  smoke:       %s (build/packed-smoke.log)" % ("ok" if ok else "FAILED"))
    return ok


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    v = version()
    os.makedirs(WORK, exist_ok=True)
    make_icon(os.path.join(WORK, "VisionStation.ico"))
    make_result_icon(os.path.join(WORK, "VisionResult.ico"))
    parts = (v.split(".") + ["0", "0", "0"])[:3]
    with open(os.path.join(WORK, "version.txt"), "w", encoding="utf-8") as f:
        f.write(VERSION_FILE.format(version=v, v0=parts[0], v1=parts[1], v2=parts[2]))
    for need in ("ocr", "backbone", "parts"):
        if not os.path.isdir(os.path.join(ROOT, "models", need)):
            print("  note: models/%s is missing - the application will run without it" % need)
    if not os.path.isfile(os.path.join(ROOT, "models", "forge", "vforge.exe")):
        print("  note: models/forge/vforge.exe is missing - Model teaching run will not "
              "be possible (copy vforge.exe and WebView2Loader.dll from the Vision on Rust "
              "build)")

    # Built beside, never in dist\VisionStation: PyInstaller --noconfirm
    # deletes its output folder whole, and the operator's work lives in
    # dist\VisionStation (projects\, logs\) -- a build there once deleted a
    # taught application. Only the program files are swapped in (install()).
    fresh_root = os.path.join(ROOT, "build", "dist_new")
    fresh = os.path.join(fresh_root, "VisionStation")
    if "--install-only" in argv:
        # the last build (left in build\dist_new while the program was
        # running) put in place, without building again
        if not os.path.isfile(os.path.join(fresh, "VisionStation.exe")):
            print("  nothing built yet in %s" % fresh)
            return 1
    else:
        cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean",
               "--distpath", fresh_root, "--workpath",
               os.path.join(ROOT, "build", "pyinstaller"),
               os.path.join(HERE, "vision_station.spec")]
        print("  building Vision Station %s ..." % v)
        r = subprocess.run(cmd, cwd=ROOT)
        if r.returncode:
            return r.returncode
        write_stamp(fresh)
    with open(os.path.join(fresh, "README.txt"), "w", encoding="utf-8") as f:
        f.write(README.format(version=v))
    shutil.copy(os.path.join(ROOT, "LICENSE"), os.path.join(fresh, "LICENSE.txt"))
    # checked before it replaces the working program in dist
    if not smoke(fresh):
        return 2
    app_dir = os.path.join(DIST, "VisionStation")
    kept = install(fresh, app_dir)
    print("  application: %s" % os.path.join(app_dir, "VisionStation.exe"))
    print("  result only: %s" % os.path.join(app_dir, "VisionResult.exe"))
    if kept:
        print("  kept:        %s" % ", ".join(kept))

    if "--no-zip" not in argv:
        # the program only: no one's projects or logs in the zip
        z = os.path.join(DIST, "VisionStation-%s-win64.zip" % v)
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for root, _dirs, files in os.walk(fresh):
                if root == fresh:
                    _dirs[:] = [d for d in _dirs if d not in ("logs", "projects")]
                for name in files:
                    full = os.path.join(root, name)
                    zf.write(full, os.path.join("VisionStation", os.path.relpath(full, fresh)))
        print("  zip:         %s  (%.0f MB)" % (z, os.path.getsize(z) / 1e6))
    return 0


if __name__ == "__main__":
    sys.exit(main())
