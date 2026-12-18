"""Which renderer the Qt Quick Inspect view uses.

Direct3D 11 on the graphics card when it works; Qt Quick's software
renderer when it does not (an old driver, a remote desktop, a PC with no
usable card). Whether Direct3D works is found once, in a child process --
a driver that crashes takes the child down, not the station -- and kept in
the settings (inspect/rhi), so later starts do not ask again.

    choose(settings)   call before the first Quick window is made
"""
import os
import subprocess
import sys

KEY = "inspect/rhi"
PROBE_ARG = "--quick-probe"


def _probe_cmd():
    if getattr(sys, "frozen", False):                # the exe: it answers the flag itself
        return [sys.executable, PROBE_ARG]
    return [sys.executable, "-m", "vision_station", PROBE_ARG]


def probe(timeout=25):
    """True when a Direct3D 11 Qt Quick window draws in a child process."""
    try:
        r = subprocess.run(_probe_cmd(), timeout=timeout, capture_output=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return r.returncode == 0 and b"quick ok" in r.stdout
    except Exception:
        return False


def run_probe():
    """The child's side of probe(): draw one small Direct3D 11 frame."""
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtQuick import QQuickView, QQuickWindow, QSGRendererInterface
    app = QGuiApplication.instance() or QGuiApplication([sys.argv[0]])
    QQuickWindow.setGraphicsApi(QSGRendererInterface.GraphicsApi.Direct3D11)
    view = QQuickView()
    view.setColor("#3D8BFD")                       # no QML needed: the clear colour is drawn
    view.setPosition(-10000, -10000)
    view.resize(16, 16)
    view.show()
    for _ in range(20):
        app.processEvents()
    img = view.grabWindow()
    ok = (not img.isNull() and img.width() > 0
          and QQuickWindow.graphicsApi() == QSGRendererInterface.GraphicsApi.Direct3D11)
    view.close()
    del view
    print("quick ok" if ok else "quick failed", flush=True)
    return 0 if ok else 1


def choose(settings=None):
    """Software when Direct3D 11 does not work here (or the platform has
    no screen); remembered in the settings."""
    from PySide6.QtQuick import QQuickWindow, QSGRendererInterface
    software = os.environ.get("QT_QPA_PLATFORM", "") in ("offscreen", "minimal")
    if not software:
        known = str(settings.value(KEY, "")) if settings is not None else ""
        if known not in ("d3d11", "software"):
            known = "d3d11" if probe() else "software"
            if settings is not None:
                settings.setValue(KEY, known)
        software = known == "software"
    if software:
        QQuickWindow.setGraphicsApi(QSGRendererInterface.GraphicsApi.Software)
    return "software" if software else "d3d11"
