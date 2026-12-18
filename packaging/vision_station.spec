# PyInstaller recipe for VisionStation.exe and VisionResult.exe (the
# result-only program, vision_station/results_app) in one folder -- run
# through packaging/build.py, which makes the icon and version resource this
# file refers to.
#
# One folder, not one file: a single-file program unpacks a gigabyte of Qt,
# OpenCV and the camera driver into a temporary folder on every start.
import glob
import os

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
WORK = os.path.join(ROOT, "build", "app")          # icon and version file from build.py


# Ultralytics-made models (AGPL-3.0) a developer PC may still hold: the
# application ships only its own (Find parts: parts_general.onnx)
NOT_SHIPPED = {"parts_yoloe26s.onnx", "parts_trained.onnx", "parts_general_rust_2026-12-07.onnx",
               "parts_general_yolo11m_obb_2026-12-08.onnx",
               "parts_general_rust_p5_2026-12-09.onnx"}


def tree(src, dest, skip=("__pycache__", "results", "dataset")):
    """(file, folder-in-the-application) for every file under src."""
    out = []
    for root, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if d not in skip]
        for f in files:
            if f.endswith((".pyc", ".partial", ".bak")) or f in NOT_SHIPPED:
                continue
            rel = os.path.relpath(root, src)
            out.append((os.path.join(root, f), os.path.normpath(os.path.join(dest, rel))))
    return out


datas = []
datas += tree(os.path.join(ROOT, "assets"), "assets")
# the networks the application runs; forge = Vision on Rust (vforge.exe, the
# teaching run's trainer, + WebView2Loader.dll and any CUDA files beside it);
# cvai = OpenCV's AI QR reader and text upscaler (scripts/get_cv_ai_models.py)
for sub in ("ocr", "backbone", "parts", "forge", "cvai"):
    if os.path.isdir(os.path.join(ROOT, "models", sub)):
        datas += tree(os.path.join(ROOT, "models", sub), os.path.join("models", sub))
datas += tree(os.path.join(ROOT, "projects", "demo_led_panel"), os.path.join("demo", "demo_led_panel"))
# The runtime's sources, which File > Export Package copies into a .vsp so a
# line PC can run it with plain Python. The user interface is not part of it.
# They ship as ONE zip (vs_runtime_src.zip), not a loose .py tree: the
# application itself runs from compiled bytecode in the archive (see
# optimize=2 below), so no readable source is left lying in the folder for
# anyone to copy or change. core/package.py reads the .py out of this zip.
import zipfile as _zipfile
_src_zip = os.path.join(WORK, "vs_runtime_src.zip")
os.makedirs(WORK, exist_ok=True)
with _zipfile.ZipFile(_src_zip, "w", _zipfile.ZIP_DEFLATED) as _z:
    for f in glob.glob(os.path.join(ROOT, "vision_station", "**", "*.py"), recursive=True):
        rel = os.path.relpath(os.path.dirname(f), ROOT).replace("\\", "/")
        if rel.startswith(("vision_station/ui", "vision_station/glass",
                           "vision_station/results_app")):
            continue
        _z.write(f, os.path.relpath(f, ROOT).replace("\\", "/"))
datas.append((_src_zip, "."))

# the operator's Inspect view on Qt Quick (vision_station/ui/inspect/qml)
datas += tree(os.path.join(ROOT, "vision_station", "ui", "inspect", "qml"),
              os.path.join("vision_station", "ui", "inspect", "qml"))

# the result program's page (HTML, CSS, JavaScript)
datas += tree(os.path.join(ROOT, "vision_station", "results_app", "web"),
              os.path.join("vision_station", "results_app", "web"))

binaries = collect_dynamic_libs("pyzbar") + collect_dynamic_libs("pylibdmtx")
# the icon fonts (Phosphor) QtAwesome draws the interface's icons from
datas += collect_data_files("qtawesome")

# Installed on the build PC, never used by the application: Paddle (the app
# reads text with its own ONNX models), notebooks, plotting, other ML stacks.
excludes = [
    "paddle", "paddleocr", "paddlex", "torch", "torchvision", "tensorflow", "keras",
    "easyocr", "pytesseract", "openvino", "onnx", "pandas", "polars", "scipy", "sklearn",
    "matplotlib", "IPython", "jupyter", "notebook", "tkinter", "shapely", "ultralytics",
    "PyQt5", "PyQt6",
    "pytest", "PyInstaller",
    "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick",
    "PySide6.QtWebChannel", "PySide6.QtPdf", "PySide6.QtPdfWidgets",
    "PySide6.Qt3DCore", "PySide6.QtMultimedia", "PySide6.QtCharts",
    "PySide6.QtDataVisualization", "PySide6.QtSql", "PySide6.QtTest",
]

a = Analysis(
    [os.path.join(SPECPATH, "launcher.py")],
    pathex=[ROOT],
    binaries=binaries,
    datas=datas,
    # serial barcode scanners; qtawesome finds Qt through qtpy
    hiddenimports=["PySide6.QtSerialPort", "qtawesome", "qtpy",
                   # the scanner and the light on their COM ports (imported late)
                   "serial", "serial.tools.list_ports",
                   "vision_station.hardware.auto_scanner",
                   # result pictures saved as AVIF (core/imio.py): Pillow's codec
                   "PIL.Image", "PIL.AvifImagePlugin", "PIL._avif",
                   # the Inspect view (made late, ui/inspect): Qt Quick, its
                   # Shapes module (Stage.qml) and the engine process
                   "PySide6.QtQuick", "PySide6.QtQml", "PySide6.QtQuickWidgets",
                   "vision_station.ui.inspect.view", "vision_station.ui.inspect.models",
                   "vision_station.ui.inspect.images", "vision_station.ui.inspect.backend",
                   "vision_station.engine.host", "vision_station.engine.client"],
    excludes=excludes,
    noarchive=False,
    optimize=2,          # ship .pyc only, docstrings/asserts stripped, no .py
)


def _stray_pylon(entry):
    """A Basler pylon / GenICam library PyInstaller copied into the
    application's top folder. pypylon carries its own complete pylon runtime
    in its own folder; when the pylon SDK is installed on the build PC (and on
    PATH), the dependency scan also copied the SDK's libraries -- version 12.3
    beside pypylon's 12.5 -- into the top folder, where they were found first.
    pypylon then failed to load ("The specified procedure could not be
    found"), and VisionStation.exe saw no Basler camera at all while
    python -m vision_station opened it fine. Only pypylon's own set is kept."""
    dest = entry[0].replace("\\", "/")
    if "/" in dest:
        return False                       # inside a package folder: its own
    name = dest.lower()
    return ("pylon" in name or "basler" in name or name.startswith("gx") or
            name.startswith("ux") or name.startswith("log4cpp"))


a.binaries = [b for b in a.binaries if not _stray_pylon(b)]
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="VisionStation",
    icon=os.path.join(WORK, "VisionStation.ico"),
    version=os.path.join(WORK, "version.txt"),
    console=False,
    upx=False,
)

# VisionResult.exe: the same program without teaching, its page drawn by Qt
# WebEngine -- which Vision Station itself leaves out
web = ["PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebChannel",
       "PySide6.QtQuick", "PySide6.QtQml"]
r = Analysis(
    [os.path.join(SPECPATH, "launcher_result.py")],
    pathex=[ROOT],
    binaries=binaries,
    datas=[],
    hiddenimports=["PySide6.QtSerialPort", "qtawesome", "qtpy", "serial",
                   "serial.tools.list_ports",
                   "vision_station.hardware.auto_scanner",
                   "PIL.Image", "PIL.AvifImagePlugin", "PIL._avif"] + web,
    excludes=[e for e in excludes if e not in web and e != "PySide6.QtWebEngineQuick"],
    noarchive=False,
    optimize=2,
)
r.binaries = [b for b in r.binaries if not _stray_pylon(b)]
rexe = EXE(
    PYZ(r.pure),
    r.scripts,
    [],
    exclude_binaries=True,
    name="VisionResult",
    icon=os.path.join(WORK, "VisionResult.ico"),
    version=os.path.join(WORK, "version.txt"),
    console=False,
    upx=False,
)
coll = COLLECT(exe, rexe, a.binaries + r.binaries, a.datas + r.datas,
               name="VisionStation", upx=False)
