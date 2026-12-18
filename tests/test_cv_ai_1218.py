"""OpenCV AI networks (core/cv_ai.py): Read code's AI QR reader and the text
checks' "Sharpen small text (AI)". The tests that need models/cvai skip
without it (python scripts/get_cv_ai_models.py)."""
import os

import cv2
import numpy as np
import pytest

from vision_station.core import cv_ai, schema
from vision_station.core.engine import Context
from vision_station.tools.base import make_tool
from vision_station.tools.text import _unscaled

needs_qr = pytest.mark.skipif(not cv_ai.qr_available(), reason="models/cvai missing")
needs_sr = pytest.mark.skipif(not cv_ai.upscale_available(), reason="models/cvai missing")


def _blurred_qr(text="VS-TEST-12345-ABCDEFGHIJKLMNOP", module=3, blur=1.8):
    """A small QR, softly blurred and low in contrast: pyzbar and OpenCV's
    classic readers miss it, the WeChat reader does not."""
    qr = cv2.QRCodeEncoder.create().encode(text)
    qr = cv2.resize(qr, None, fx=module, fy=module, interpolation=cv2.INTER_NEAREST)
    img = np.full((qr.shape[0] + 120, qr.shape[1] + 160), 255, np.uint8)
    img[60:60 + qr.shape[0], 80:80 + qr.shape[1]] = qr
    if blur:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    img = (img.astype(np.float32) * 0.6 + 40).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def _run(tool_type, img, **params):
    h, w = img.shape[:2]
    tool = make_tool({"id": "t", "type": tool_type,
                      "params": {"roi": [0, 0, w, h], **params}})
    return tool.run(img, Context(reference=img, folder=os.getcwd()))


def test_settings_defaults():
    assert schema.defaults("code_read")["ai_qr"] is True
    for t in ("ocr", "ocv"):
        assert schema.defaults(t)["ai_upscale"] is False


def test_unscaled_maps_back():
    ln = {"text": "R15", "confidence": 0.9, "poly": [[10, 20], [50, 20], [50, 40], [10, 40]],
          "box": [10, 20, 40, 20]}
    back = _unscaled(ln, 2)
    assert back["box"] == [5, 10, 20, 10]
    assert back["poly"][2] == [25.0, 20.0]
    assert back["text"] == "R15" and ln["box"] == [10, 20, 40, 20]


@needs_sr
def test_upscale_grey_and_colour():
    for img in (np.zeros((40, 90), np.uint8), np.zeros((40, 90, 3), np.uint8)):
        out, s = cv_ai.upscale(img)
        assert s == 2 and out.shape[:2] == (80, 180) and out.ndim == img.ndim
    big = np.zeros((cv_ai.UPSCALE_MAX_SIDE + 1, 50), np.uint8)
    out, s = cv_ai.upscale(big)
    assert s == 1 and out is big


@needs_qr
def test_code_read_ai_qr_reads_what_the_others_miss():
    img = _blurred_qr()
    off = _run("code_read", img, ai_qr=False, datamatrix=False)
    on = _run("code_read", img, datamatrix=False)
    assert off.status == "fail"
    assert on.status == "pass"
    assert on.values["data"] == "VS-TEST-12345-ABCDEFGHIJKLMNOP"
    assert on.values["read_from"].endswith("AI QR reader")
    assert all(set(c) == {"data", "symbology"} for c in on.values["codes"])


@needs_qr
def test_code_read_sharp_code_still_read_by_classic_readers():
    r = _run("code_read", _blurred_qr(module=3, blur=0.0), datamatrix=False)
    assert r.status == "pass" and not r.values["read_from"].endswith("AI QR reader")


@needs_sr
def test_read_text_upscaled_boxes_stay_in_region():
    from vision_station.tools import ocr_engine
    if not ocr_engine.onnx_available():
        pytest.skip("OCR models missing")
    img = np.full((60, 220, 3), 30, np.uint8)
    cv2.putText(img, "AB12 R15", (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (235, 235, 235), 2)
    r = _run("ocr", img, ai_upscale=True, min_confidence=0.3)
    assert "AB12" in r.values["text"].replace(" ", "") or "R15" in r.values["text"]
    for b in r.values.get("blocks", []):
        x, y, w, h = b["box"]
        assert 0 <= x and 0 <= y and x + w <= 220 + 2 and y + h <= 60 + 2


@needs_qr
def test_package_carries_the_networks(tmp_path):
    """A line PC reads with the package alone: models/cvai travels in it."""
    import shutil
    import zipfile
    from vision_station import paths
    from vision_station.core.package import export_package
    demo = os.path.join(paths.ROOT, "projects", "demo_led_panel")   # has a Read text check
    if not os.path.isdir(demo):
        pytest.skip("demo project missing")
    shutil.copytree(demo, tmp_path / "p")
    vsp = tmp_path / "x.vsp"
    manifest = export_package(str(tmp_path / "p"), str(vsp))
    assert {"ocr", "ocv", "code_read"} & set(manifest["tool_types"])
    names = zipfile.ZipFile(vsp).namelist()
    for f in cv_ai.QR_FILES + (cv_ai.SR_FILE,):
        assert "runtime/models/cvai/" + f in names
        assert "runtime/models/cvai/" + f in manifest["files"]
