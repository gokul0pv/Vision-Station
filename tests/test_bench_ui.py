"""The UI benchmark (benchmarks/bench_ui.py) reports every figure the
Inspect redesign is judged by: idle CPU, repaints with a board open, view
switch, resize and a two-side board."""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "benchmarks"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

KEYS = ("idle_cpu_pct", "board_open_paints_per_s", "switch_ms", "resize_ms", "board_ms")


@pytest.fixture
def _restore_bench_state(monkeypatch):
    """bench_ui sets VS_INSPECT_QUICK and replaces QuickBuild._settings for
    the process: put back after, or every later window got the Quick Run
    View (test_board_cycle's board panel was hidden)."""
    from vision_station.ui import main_window as V
    monkeypatch.setenv("VS_INSPECT_QUICK", os.environ.get("VS_INSPECT_QUICK", "0"))
    monkeypatch.setattr(V.QuickBuild, "_settings", V.QuickBuild._settings)
    yield


def test_measure_reports_every_metric(_restore_bench_state):
    import bench_ui
    m = bench_ui.measure(rounds=1, idle_s=0.5)
    for k in KEYS:
        assert k in m, k
        assert isinstance(m[k], float) and m[k] >= 0.0, (k, m[k])
    # a front and a back on one camera: one side per Run, every board inspected
    assert m["inspections"] >= 3.0, m
    assert m["board_ms"] > 20.0, m
