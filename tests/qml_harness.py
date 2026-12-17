"""Showing the Qt Quick Inspect view in tests: offscreen, the software
renderer, a screenshot kept in build/inspect-shots/ for a look by eye."""
import os
import time

from PySide6.QtQuick import QQuickItem, QQuickWindow, QSGRendererInterface
from PySide6.QtWidgets import QApplication

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHOTS = os.path.join(HERE, "build", "inspect-shots")
_api_set = False


def pump(seconds=0.15):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        QApplication.processEvents()
        time.sleep(0.005)


def show(qb, model, size, dark=True, shot=None, settle=0.4):
    """(view, screenshot QImage). The view is the caller's to close()."""
    global _api_set
    if not _api_set:
        QQuickWindow.setGraphicsApi(QSGRendererInterface.GraphicsApi.Software)
        _api_set = True
    from vision_station.ui.inspect.view import make_view
    view = make_view(qb, model, dark=dark)
    view.resize(*size)
    view.show()
    pump(settle)
    img = view.grabWindow()
    if shot:
        os.makedirs(SHOTS, exist_ok=True)
        img.save(os.path.join(SHOTS, shot + ".png"))
    return view, img


def find(view, name):
    root = view.rootObject()
    if root is None:
        return None
    if root.objectName() == name:
        return root
    # Grid delegates are visual children but owned by the Repeater.
    todo = [root]
    while todo:
        item = todo.pop()
        if item.objectName() == name:
            return item
        todo.extend(item.childItems())
    return None


def close(view):
    view.close()
    view.setSource("")
    view.deleteLater()
    pump(0.05)
