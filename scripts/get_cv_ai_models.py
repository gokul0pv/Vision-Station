"""Fetch OpenCV's own small AI networks into models/cvai (about 1.1 MB).

    python scripts/get_cv_ai_models.py

  detect.onnx, sr.onnx    WeChat QR reader (opencv_contrib wechat_qrcode): a
                          CNN finds QR codes, a second one sharpens small ones.
                          Read code falls back to it when the other readers fail.
  ESPCN_x2.onnx           2x super-resolution (dnn_superres). Read text and
                          Verify text use it for "Sharpen small text (AI)".

OpenCV 5 loads ONNX only. The files are the ones OpenCV's own tests use
(opencv_extra testdata/dnn/download_models.py and testdata/cv/dnn_superres),
from GitHub, which this network reaches. Each is checked by SHA-256; a file
that does not match is deleted, never used. Licences: ESPCN Apache-2.0
(fannymonori/TF-ESPCN); WeChat QR models contributed by WeChatCV with the
Apache-2.0 opencv_contrib module.

A package exported with Read code or a text check carries these files with
it (core/package.py), so a line PC never needs this script.
"""
import hashlib
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEST = os.path.join(HERE, "models", "cvai")

FILES = {
    "detect.onnx": (
        "https://github.com/omrope79/opencv-test-models/releases/download/v1.1.0/detect.onnx",
        "a533c75ec6866759eb28ff8cfb11d30b4887f838124a9ff4ac477e25ad6c7f9f"),
    "sr.onnx": (
        "https://github.com/omrope79/opencv-test-models/releases/download/v1.1.0/sr.onnx",
        "125ab273d59717c5bf4c5dfb674aa9630d3df42e05b99d2d6fa5ffea32fe34f6"),
    "ESPCN_x2.onnx": (
        "https://raw.githubusercontent.com/opencv/opencv_extra/5.x/testdata/cv/dnn_superres/ESPCN_x2.onnx",
        "bbd9a189efaf43ce7c285db5e49d2ff0e98d0922740c1c4b4bc3ca65203d7ec1"),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    os.makedirs(DEST, exist_ok=True)
    bad = 0
    for name, (url, want) in FILES.items():
        path = os.path.join(DEST, name)
        if os.path.exists(path) and sha256(path) == want:
            print("ok      %s" % name)
            continue
        tmp = path + ".part"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "model-fetch"})
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
                f.write(r.read())
        except Exception as e:
            print("FAILED  %s: %s" % (name, e))
            bad += 1
            continue
        if sha256(tmp) != want:
            os.remove(tmp)
            print("FAILED  %s: SHA-256 does not match, file deleted" % name)
            bad += 1
            continue
        os.replace(tmp, path)
        print("fetched %s" % name)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
