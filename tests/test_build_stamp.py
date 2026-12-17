"""12-17: which build is running is written to the logs. The light switched
on at every close because the installed exe was older than the fix, and
nothing showed it.

    python -m pytest tests/test_build_stamp.py -q
"""
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from vision_station import paths  # noqa: E402


def test_from_source_the_stamp_says_so(monkeypatch):
    monkeypatch.setattr(paths, "FROZEN", False)
    assert paths.build_stamp() == "source"


def test_a_packed_build_reads_its_stamp(tmp_path, monkeypatch):
    (tmp_path / "build_stamp.txt").write_text("2026-12-17 09:00 abc1234\n", encoding="utf-8")
    monkeypatch.setattr(paths, "FROZEN", True)
    monkeypatch.setattr(paths, "RESOURCES", str(tmp_path))
    assert paths.build_stamp() == "2026-12-17 09:00 abc1234"


def test_a_packed_build_without_a_stamp_says_unknown(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "FROZEN", True)
    monkeypatch.setattr(paths, "RESOURCES", str(tmp_path))
    assert paths.build_stamp() == "unknown"


def test_the_light_log_names_the_build(tmp_path, monkeypatch):
    from vision_station.hardware import light
    monkeypatch.setattr(paths, "LOGS", str(tmp_path))
    monkeypatch.setattr(paths, "build_stamp", lambda: "B-17")
    light.log_start()
    text = (tmp_path / "light.log").read_text(encoding="utf-8")
    assert "B-17" in text and str(os.getpid()) in text
