"""The Run view's verdict banner, design A (chosen 2026-12-15): a solid
verdict block, the failed checks as a table, the figures at the right.
The old one tinted the whole banner, and the word stayed grey: its colour
hung on the frame's tone, which the labels never saw again."""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from vision_station.ui import theme
    theme.apply(app) if hasattr(theme, "apply") else None
    return app


def test_reason_rows_split_value_and_limit():
    from vision_station.ui import simple_view as S
    res = {"tools": [
        {"tool_id": "part_a_01", "status": "fail", "message": "Match 0.07 below 0.65"},
        {"tool_id": "ok_one", "status": "pass", "message": ""},
        {"tool_id": "lot", "status": "fail", "message": "read 'X1' does not match /A.*/"}]}
    tools = [{"id": "part_a_01", "type": "presence", "name": "Part a 01"},
             {"id": "lot", "type": "ocr", "name": "Lot code"}]
    rows = S.reason_rows(res, tools)
    assert rows[0][1:] == ("Match 0.07", "min 0.65")
    assert rows[1][2] == "" and "does not match" in rows[1][1]
    assert len(rows) == 2


def test_reject_shows_the_block_and_the_failed_checks_panel_lists_them(qapp):
    from vision_station.ui import simple_view as S
    b = S.VerdictBanner()
    b.set("fail", "REJECT", "", sub="back · 92 of 93 checks failed", cycle_ms=8700)
    assert b.word.text() == "REJECT"
    assert b.word.property("tone") == "fail" and b.block.property("tone") == "fail"
    assert b.sub.text() == "back · 92 of 93 checks failed"
    assert b.cycleValue.text() == "8.7 s"
    f = S.FailedChecks()
    rows = [("back", "Part a %02d" % i, "Match 0.%02d" % i, "min 0.65") for i in range(1, 93)]
    f.set_rows(rows, title="back · 92")
    assert f.shown() == [r[1] for r in rows[:f.MAX_ROWS]]
    assert f.more.text().startswith("+ %d more" % (92 - f.MAX_ROWS))
    f.set_rows([])
    assert f.shown() == [] and f.empty.isVisibleTo(f)


def test_accept_says_so(qapp):
    from vision_station.ui import simple_view as S
    b = S.VerdictBanner()
    b.set("fail", "REJECT", "")
    b.set("pass", "ACCEPT", "", sub="2 jobs · 171 checks", cycle_ms=640)
    assert b.word.property("tone") == "pass" and b.block.property("tone") == "pass"
    assert b.cycleValue.text() == "640 ms"


def test_the_old_call_still_works(qapp):
    from vision_station.ui import simple_view as S
    b = S.VerdictBanner()
    b.set("idle", "READY", "Press Run to inspect one part.", "11:00:00 / last cycle 1.2 s")
    assert b.word.text() == "READY" and b.reason.isVisibleTo(b)
    assert b.reason.text() == "Press Run to inspect one part."


def test_keyboard_hints_are_off_unless_asked_for():
    from vision_station.ui import hints
    hints.set_enabled(False)
    want = "Press Run to inspect one part, or Continuous."
    assert hints.kb("Press Run (F5) to inspect one part, or Continuous (F6).") == want
    assert hints.kb("Watch parts being inspected  (Ctrl+1)") == "Watch parts being inspected"
    hints.set_enabled(True)
    assert hints.kb("Run (F5)") == "Run (F5)"
    hints.set_enabled(False)
