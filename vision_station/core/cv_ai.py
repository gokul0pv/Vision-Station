"""OpenCV's own small AI networks (models/cvai, scripts/get_cv_ai_models.py).

  read_qr(img)       the WeChat QR reader: a CNN finds the codes and a second
                     one sharpens small ones before decoding. Read code's last
                     try when pyzbar and OpenCV's classic readers find nothing.
  upscale(img)       2x ESPCN super-resolution, for "Sharpen small text (AI)".

Both answer None when the networks are missing, so the checks work as before
without them. One instance per thread: checks run side by side and OpenCV's
network objects are not safe to share.
"""
import os
import threading

import cv2

from .. import paths

QR_FILES = ("detect.onnx", "sr.onnx")
SR_FILE = "ESPCN_x2.onnx"
SR_SCALE = 2
# above this the text is already big enough to read, and a 2x network on
# millions of pixels only costs time
UPSCALE_MAX_SIDE = 1200

_local = threading.local()


def _path(name):
    return paths.model("cvai", name)


def qr_available():
    return hasattr(cv2, "wechat_qrcode_WeChatQRCode") and all(
        os.path.exists(_path(f)) for f in QR_FILES)


def upscale_available():
    return hasattr(cv2, "dnn_superres") and os.path.exists(_path(SR_FILE))


def _qr():
    q = getattr(_local, "qr", None)
    if q is None:
        q = cv2.wechat_qrcode_WeChatQRCode(*[_path(f) for f in QR_FILES])
        _local.qr = q
    return q


def _sr():
    s = getattr(_local, "sr", None)
    if s is None:
        s = cv2.dnn_superres.DnnSuperResImpl_create()
        s.readModel(_path(SR_FILE))
        s.setModel("espcn", SR_SCALE)
        _local.sr = s
    return s


def read_qr(img):
    """Every QR code the WeChat reader decodes in `img` (grey or BGR), as
    strings; None when the reader is not installed."""
    if not qr_available() or img is None or img.size == 0:
        return None
    texts, _pts = _qr().detectAndDecode(img)
    return [t for t in texts if t]


def upscale(img):
    """(img enlarged 2x by ESPCN, 2) -- the same kind of image back, grey or
    BGR -- or (img, 1) when the network is missing or the image is already
    large."""
    if not upscale_available() or img is None or img.size == 0:
        return img, 1
    h, w = img.shape[:2]
    if max(h, w) > UPSCALE_MAX_SIDE or min(h, w) < 4:
        return img, 1
    grey = img.ndim == 2
    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if grey else img
    out = _sr().upsample(bgr)
    if grey:
        out = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    return out, SR_SCALE
