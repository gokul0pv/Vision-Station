"""Settings > XML > Edit layout: the XML each board's file is written in."""
import xml.etree.ElementTree as ET

import pytest

from vision_station.core import xml_report as X

JOBS = [{"name": "Top", "verdict": "PASS"}, {"name": "A&B <side>", "verdict": "FAIL"}]


def test_default_layout_is_the_built_in_one_byte_for_byte():
    for jobs in (JOBS, X.EXAMPLE["jobs"]):
        assert X.render(X.DEFAULT_TEMPLATE, "FIC1", "FAIL", jobs, "demo", when=1e9) == \
            X.build("FIC1", "FAIL", jobs, "demo", when=1e9)


def test_edited_layout_with_own_words_and_escaping():
    tpl = ('<Board sn="{SerialNo}" ok="{Result}" n="{JobCount}" d="{Date}" t="{Time}">\n'
           '  {each job}<Side n="{JobName}">{JobResult}</Side>{end}\n'
           '</Board>')
    data = X.render(tpl, 'S"1<', "PASS", JOBS, when=1e9, pass_word="OK", fail_word="NG")
    root = ET.fromstring(data)
    assert root.get("sn") == 'S"1<' and root.get("ok") == "OK" and root.get("n") == "2"
    sides = root.findall("Side")
    assert [(s.get("n"), s.text) for s in sides] == [("Top", "OK"), ("A&B <side>", "NG")]
    assert b"\n  <Side" in data                   # one job per line, same indent


@pytest.mark.parametrize("tpl, why", [
    ("<a>{Foo}</a>", "unknown placeholder"),
    ("<a><b></a>", "not well-formed"),
    ("<a>{each job}x</a>", "{end}"),
    ("no xml at all", "not well-formed"),
])
def test_bad_layouts_are_named(tpl, why):
    assert why in X.check(tpl)


def test_empty_layout_means_built_in():
    assert X.check("") == ""
    assert X.make({}, "FIC1", "PASS", JOBS, "demo", when=1e9) == \
        X.build("FIC1", "PASS", JOBS, "demo", when=1e9)


def test_broken_saved_layout_still_writes_the_result(tmp_path):
    cfg = {"enabled": True, "pickup_folder": str(tmp_path), "template": "<a>{Nope}</a>"}
    paths, errors = X.write(cfg, "FIC1", "FAIL", JOBS, "demo")
    assert len(paths) == 1 and errors and "cannot be used" in errors[0]
    assert ET.parse(paths[0]).getroot().findtext("Result") == "FAIL"   # built-in layout


def test_edited_layout_is_written(tmp_path):
    cfg = {"enabled": True, "pickup_folder": str(tmp_path),
           "template": "<R>{SerialNo}:{Result}</R>", "fail_word": "NG"}
    paths, errors = X.write(cfg, "FIC1", "FAIL", JOBS, "demo")
    assert not errors
    assert open(paths[0], encoding="utf-8").read().strip() == "<R>FIC1:NG</R>"


# ---------------------------------------------------------------- the page
@pytest.fixture
def page(tmp_path):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from vision_station.ui.settings_dialog import SettingsDialog
    qs = QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat)
    d = SettingsDialog(None, qs=qs, page="xml")
    yield d, qs
    d.deleteLater()


def test_page_edits_previews_and_saves(page):
    d, qs = page
    p = d.xmlPage
    assert p.editor.isHidden()
    p.editBtn.setChecked(True)
    assert not p.editor.isHidden()
    assert p.editor.toPlainText() == X.DEFAULT_TEMPLATE and p.values()["template"] == ""
    p.editor.setPlainText("<Board>{SerialNo} {Result}</Board>")
    p.passWord.setText("OK")
    assert "FIC12345678 OK" in p.example.text()
    assert p.layoutNote.text() == "Edited layout"
    d.apply_xml()
    saved = X.load(qs)
    assert saved["template"].startswith("<Board>") and saved["pass_word"] == "OK"


def test_page_refuses_a_broken_layout_and_keeps_the_last_preview(page):
    d, qs = page
    p = d.xmlPage
    before = p.example.text()
    p.editor.setPlainText("<Board>{SerialNo}</Bored>")
    assert p.layoutNote.text().startswith("Not valid")
    assert p.example.text() == before
    with pytest.raises(ValueError, match="not valid"):
        d.apply_xml()
    assert X.load(qs)["template"] == ""


def test_reset_goes_back_to_built_in(page):
    d, _qs = page
    p = d.xmlPage
    p.editor.setPlainText("<R>{Result}</R>")
    p.failWord.setText("NG")
    assert p.resetBtn.isEnabled()
    p.resetBtn.click()
    v = p.values()
    assert v["template"] == "" and v["fail_word"] == "FAIL"
    assert p.layoutNote.text() == "Built-in layout" and not p.resetBtn.isEnabled()
