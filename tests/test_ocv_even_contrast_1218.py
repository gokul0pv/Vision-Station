"""12-18: Verify text reads faint print with its contrast evened out.

Live on one unmoved board the same R15 and R50 passed and failed
from run to run (R read 0.26 between 2, 8 and R; sideways R50 read '058').
Recipes made before have no 'even_contrast' key: they get it on too."""
import cv2
import numpy as np

from vision_station.core.engine import Context
from vision_station.tools import make_tool
from vision_station.tools import ocr_engine, text


def _faint(h=60, w=90):
    img = np.full((h, w, 3), 80, np.uint8)
    cv2.putText(img, "R15", (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (68, 68, 68), 2)
    return img


def _seen(monkeypatch, params):
    got = []
    monkeypatch.setattr(ocr_engine, "read", lambda crop, detail="auto": got.append(crop.copy()) or [])
    monkeypatch.setattr(ocr_engine, "read_single_line", lambda crop: None)
    img = _faint()
    t = make_tool({"id": "t", "type": params.pop("type", "ocv"),
                   "params": dict({"roi": [0, 0, img.shape[1], img.shape[0]],
                                   "expect_text": "R15"}, **params)})
    t.run(img, Context(reference=img))
    return got[0]


def test_verify_evens_out_faint_print_by_default(monkeypatch):
    seen = _seen(monkeypatch, {})
    assert int(seen.max()) - int(seen.min()) >= 2 * 12, "the reader got the faint print as it was"


def test_it_can_be_switched_off_per_check(monkeypatch):
    seen = _seen(monkeypatch, {"even_contrast": False})
    assert int(seen.max()) - int(seen.min()) <= 12


def test_read_text_is_left_as_it_was(monkeypatch):
    seen = _seen(monkeypatch, {"type": "ocr"})
    assert int(seen.max()) - int(seen.min()) <= 12


def test_even_contrast_keeps_size_and_grey():
    c = _faint()
    out = text.even_contrast(c)
    assert out.shape == c.shape and out.dtype == np.uint8
    g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
    assert text.even_contrast(g).shape == g.shape


def test_the_setting_is_in_verify_texts_settings():
    from vision_station.core import schema
    keys = [r[0] for r in schema.SCHEMA["ocv"]]
    assert "even_contrast" in keys and schema.defaults("ocv")["even_contrast"] is True


def test_a_fail_read_evened_is_read_once_more_as_taken(monkeypatch):
    """Glare: the evened read lost a shiny R50 the picture as taken still had."""
    calls = []

    def read(crop, detail="auto"):
        evened = int(crop.max()) - int(crop.min()) > 12
        calls.append(evened)
        if evened:
            return []
        return [{"text": "R15", "confidence": 0.99, "char_conf": [0.99] * 3,
                 "poly": [[0, 0], [80, 0], [80, 50], [0, 50]], "box": [0, 0, 80, 50], "turn": 0}]
    monkeypatch.setattr(ocr_engine, "read", read)
    monkeypatch.setattr(ocr_engine, "read_single_line", lambda crop: None)
    img = _faint()
    t = make_tool({"id": "t", "type": "ocv", "params": {"roi": [0, 0, 90, 60], "expect_text": "R15"}})
    r = t.run(img, Context(reference=img))
    assert r.status == "pass" and calls[0] is True and False in calls
    # a part that fails both ways still fails, with the evened read's reason
    monkeypatch.setattr(ocr_engine, "read", lambda crop, detail="auto": [])
    assert t.run(img, Context(reference=img)).status == "fail"
