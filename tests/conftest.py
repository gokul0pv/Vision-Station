"""Shared for every test: the parts library (core/part_library.py) is kept
beside the application; a test must never add to the real one."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture(autouse=True)
def _own_part_library(tmp_path, monkeypatch):
    from vision_station.core import part_library
    monkeypatch.setattr(part_library, "FOLDER", str(tmp_path / "part_library"))
    part_library._CACHE.update(mtime=None, entries=[], pics={})
    yield
