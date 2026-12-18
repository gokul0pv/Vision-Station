"""Shared for every test: the parts library (core/part_library.py) is kept
beside the application; a test must never add to the real one."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Windows built by tests keep the widget run page unless a test asks for the
# Qt Quick Inspect view (tests/test_inspect_embed.py sets VS_INSPECT_QUICK=1)
os.environ.setdefault("VS_INSPECT_QUICK", "0")


@pytest.fixture(autouse=True)
def _own_part_library(tmp_path, monkeypatch):
    from vision_station.core import part_library
    monkeypatch.setattr(part_library, "FOLDER", str(tmp_path / "part_library"))
    part_library._CACHE.update(mtime=None, entries=[], pics={})
    yield


@pytest.fixture(autouse=True)
def _no_real_scanner(monkeypatch):
    """Barcode switched on in a test never opens the PC's COM ports (the
    reader on the line answers LON/LOFF); tests of the scanner use fakes."""
    from vision_station.ui import barcode_panel
    monkeypatch.setattr(barcode_panel.AutoScanner, "start",
                        lambda self, cfg, skip_ports=(): None)


@pytest.fixture(autouse=True)
def _reference_picker_takes_the_first(monkeypatch):
    """The AI reference image's picker (one of five pictures) takes the AI's
    choice in tests; tests of the picker itself drive the dialog."""
    from PySide6.QtWidgets import QDialog
    from vision_station.ui import main_window
    monkeypatch.setattr(main_window.ReferencePickerDialog, "exec",
                        lambda self: QDialog.Accepted)


def pytest_addoption(parser):
    parser.addoption("--engine", action="store", default="thread", choices=("thread", "process"),
                     help="where the station inspects: its own thread (fast tests) or the "
                          "engine process (vision_station/engine)")


@pytest.fixture(autouse=True)
def _engine_mode(request, monkeypatch):
    """VS_ENGINE for every station a test makes; a test may set its own."""
    monkeypatch.setenv("VS_ENGINE", request.config.getoption("--engine"))
    yield
