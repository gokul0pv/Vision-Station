"""Run cyclic garbage collection at Qt event boundaries in desktop processes.

Automatic collection can finalize an unreachable PySide widget tree inside
an event filter or on the AI thread that happened to allocate a Python object.
Reference counting is unchanged. The separate inspection engine keeps its
normal collector.
"""
import gc

from PySide6.QtCore import QTimer, Slot


class GuiCollector(QTimer):
    def __init__(self, app):
        super().__init__(app)
        self._round = 0
        self._collecting = False
        self.timeout.connect(self.collect)
        app.aboutToQuit.connect(self.stop)
        self._enabled = gc.isenabled()
        if self._enabled:
            gc.disable()
            self.start(1000)

    @Slot()
    def collect(self):
        if self._collecting or self.thread().loopLevel() > 1:
            return
        self._collecting = True
        try:
            self._round += 1
            # Bound pauses on large installations while still sweeping old
            # cycles even if the user has stopped interacting with the UI.
            if self._round % 60 == 0:
                gc.collect(2)
            elif self._round % 10 == 0:
                gc.collect(1)
            elif gc.get_count()[0] >= gc.get_threshold()[0]:
                gc.collect(0)
        finally:
            self._collecting = False

    @Slot()
    def stop(self):
        super().stop()
        if self._enabled:
            gc.enable()
            self._enabled = False


def install(app):
    if not hasattr(app, "_vs_collector"):
        app._vs_collector = GuiCollector(app)
    return app._vs_collector
