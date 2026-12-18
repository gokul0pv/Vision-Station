"""Text and codes.

`ocr` reads whatever is there. `ocv` verifies against an expected pattern and is
what you actually want on a production line — a mark either matches the expected
format or the part is rejected, and OCV is far more reliable than open-ended OCR
on laser-etched and dot-peen marks.

Engine order: PaddleOCR (best on industrial marks) -> EasyOCR -> Tesseract.
Install at least one:  pip install paddleocr paddlepaddle
"""
import re
import time
import cv2
import numpy as np
from .base import Graphic, Tool, ToolResult, register

_ENGINE = {"name": None, "obj": None, "errors": {}}

# PaddleOCR 3 renamed and removed constructor arguments. This called it with
# the version 2 arguments, and version 3 rejects show_log outright -- so with
# the PaddleOCR that pip installs today, it never started, even with network,
# and every read silently fell back to Tesseract. Both are tried, newest first.
#
# On 3.x oneDNN is switched off: PaddlePaddle 3.3's oneDNN executor raises
# NotImplementedError (ConvertPirAttribute2RuntimeAttribute) on the first
# predict, after construction had succeeded -- so every text tool reported
# ERROR and every part was rejected. The document orientation and unwarping
# models are for photographed pages, not crops of a part; skipping them halves
# the start-up time.
#
# Without oneDNN the default server-size text detector took 1.2 s on a
# 640 x 160 crop, so one label of four lines cost 8 s. Finding where text is in
# a small crop does not need it: the mobile detector takes 0.17 s and finds the
# same lines. Reading is left to the full-size recogniser, which is where the
# accuracy is. Offline, without the mobile model on disk, the next entry -- the
# default models -- is used instead.
#
# Naming a model makes PaddleOCR ignore `lang`, so the fast entry is for
# English only; other languages start with the language's default models.
#
# PaddleOCR's text-line orientation model stays on. Without it, upside-down
# print reads as confident nonsense and the tools' orientation search never
# looks further. With it, a label is read correctly but the turn the tools
# record may say 0 when Paddle did the turning.
_FAST_DET = "PP-OCRv5_mobile_det"
_PADDLE_ARGS = (
    lambda lang: dict(use_textline_orientation=True, enable_mkldnn=False,
                      use_doc_orientation_classify=False, use_doc_unwarping=False,
                      text_detection_model_name=_FAST_DET) if lang == "en" else None,  # 3.x, fast
    lambda lang: dict(use_textline_orientation=True, lang=lang, enable_mkldnn=False,
                      use_doc_orientation_classify=False, use_doc_unwarping=False),   # 3.x
    lambda lang: dict(use_textline_orientation=True, lang=lang),          # early 3.x
    lambda lang: dict(use_angle_cls=True, lang=lang, show_log=False),     # 2.x
)


def _self_test(obj):
    """Read one synthetic line. An engine that constructs but cannot predict
    must not be chosen: the fallback to the next engine only happens here."""
    img = np.full((48, 200, 3), 255, np.uint8)
    cv2.putText(img, "AB12", (8, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    _paddle_lines(obj, img)


import threading
_ENGINE_LOCK = threading.Lock()


def _engine(lang="en"):
    """The best OCR engine that actually starts. Why a better one did not is
    kept in _ENGINE["errors"], so the installation check can say so instead of
    the fallback happening silently.

    Locked: the application warms the engine up on a background thread while
    the first inspection may already need it, and two threads must not start
    two engines."""
    if _ENGINE["obj"] is not None:
        return _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE["obj"] is not None:
            return _ENGINE
        return _start_engine(lang)


def _keep_torch_out():
    """PaddleOCR 3 imports PaddleX, which imports ModelScope, which imports
    PyTorch -- five seconds and a second Intel OpenMP runtime, PyTorch's
    libiomp5md.dll beside Paddle's own. Two OpenMP runtimes in one process
    make Intel's abort it ("OMP: Error #15"): the application closed without a
    word, about half a minute after it started, as the engine warmed up.

    ModelScope is only one of the hosts PaddleX can download a missing model
    from. A stand-in takes its place, so PyTorch is never loaded; a download
    from that one host reports that it is unavailable, and the others work.
    If PyTorch is already loaded by something else, OpenMP is told to accept
    the duplicate rather than abort."""
    import os
    import sys
    import types
    if "torch" in sys.modules:
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        return
    if "modelscope" in sys.modules:
        return
    ms = types.ModuleType("modelscope")
    ms.__path__ = []                     # a package, so 'import modelscope.x' fails cleanly

    def snapshot_download(*_a, **_k):
        raise RuntimeError("downloads from ModelScope are switched off in Vision Station")
    ms.snapshot_download = snapshot_download
    sys.modules["modelscope"] = ms


def _start_engine(lang):
    errors = _ENGINE["errors"]
    try:
        _keep_torch_out()
        from paddleocr import PaddleOCR
        import warnings
        for make in _PADDLE_ARGS:
            if make(lang) is None:
                continue
            try:
                with warnings.catch_warnings():
                    # the version 2 arguments warn on version 3; trying them
                    # as a fallback is deliberate, so the warning is noise
                    warnings.simplefilter("ignore", DeprecationWarning)
                    obj = PaddleOCR(**make(lang))
                _self_test(obj)
                _ENGINE.update(name="paddle", obj=obj)
                return _ENGINE
            except Exception as e:
                # the newest API's failure is the informative one; the older
                # arguments failing on a new install is expected
                errors.setdefault("paddle", "%s: %s" % (type(e).__name__,
                                                        str(e).splitlines()[0][:160]))
    except Exception as e:
        errors["paddle"] = "not installed (%s)" % type(e).__name__
    try:
        import easyocr
        _ENGINE.update(name="easyocr", obj=easyocr.Reader([lang], gpu=False))
        return _ENGINE
    except Exception as e:
        errors["easyocr"] = "%s: %s" % (type(e).__name__, str(e).splitlines()[0][:160] if str(e) else "")
    try:
        import pytesseract
        _ENGINE.update(name="tesseract", obj=pytesseract)
        return _ENGINE
    except Exception as e:
        errors["tesseract"] = "not installed (%s)" % type(e).__name__
    return _ENGINE


def _paddle_lines(obj, img):
    """[(text, confidence)] from either PaddleOCR generation. Version 3 answers
    predict() with result objects carrying rec_texts and rec_scores; version 2
    answers ocr(img, cls=True) with nested [box, (text, score)] lists."""
    lines = []
    if hasattr(obj, "predict"):
        for r in obj.predict(img) or []:
            d = r
            if not hasattr(d, "get"):
                d = getattr(r, "json", None) or {}
            if "rec_texts" not in d and hasattr(d, "get") and isinstance(d.get("res"), dict):
                d = d["res"]
            texts = d.get("rec_texts") or []
            scores = d.get("rec_scores") or [0.0] * len(texts)
            lines.extend((str(t), float(c)) for t, c in zip(texts, scores) if str(t).strip())
        return lines
    for page in (obj.ocr(img, cls=True) or []):
        for det in (page or []):
            lines.append((det[1][0], float(det[1][1])))
    return lines


def _preprocess(crop, p):
    """Order matters more than any individual step here, and this order was
    chosen by measurement rather than intuition.

    Denoise first, upscale second, close third, threshold last. The previous
    pipeline upscaled then ran CLAHE with no binarisation at all, which
    amplified sensor noise into texture the recogniser read as characters: on a
    noisy sample it returned ": : OB ee" for AB12345X, a character error rate
    over 100%.

    Adaptive thresholding rather than Otsu because a global threshold gives up
    entirely under glare -- one bright patch drags the threshold past the text
    on the dim side of the part. Measured across eight degradations, this
    pipeline with a character whitelist takes mean CER from 53.9% to 6.1%."""
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop

    if p.get("denoise", True):
        g = cv2.bilateralFilter(g, 7, 50, 50)   # smooths noise, keeps stroke edges

    up = float(p.get("upscale", 2.0))
    if up != 1.0:
        g = cv2.resize(g, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)

    if p.get("clahe", False):
        g = cv2.createCLAHE(3.0, (8, 8)).apply(g)

    k = int(p.get("close_dots", 0) or 0)
    if k > 0:                        # joins dot-matrix / laser dots into strokes
        g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))

    if p.get("binarize", True):
        blk = int(p.get("adaptive_block", 51)) | 1
        g = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY, blk,
                                  float(p.get("adaptive_c", -10)))

    if p.get("invert"):
        g = cv2.bitwise_not(g)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def estimate_skew(gray, max_deg=45.0):
    """Angle of the text baseline, from the minimum-area rectangle enclosing
    the ink.

    Only the ink: thresholding first and dilating horizontally merges the
    characters of a line into one elongated mass whose long axis is the
    baseline. Measuring the whole region instead would return the angle of the
    region, which is not the same thing and is usually zero."""
    g = gray
    if g.ndim == 3:
        g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
    g = cv2.bilateralFilter(g, 5, 40, 40)
    th = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 51, -10)
    if th.mean() > 127:                 # light text on dark: invert the sense
        th = cv2.bitwise_not(th)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, k)
    pts = cv2.findNonZero(th)
    if pts is None or len(pts) < 30:
        return 0.0
    (_c, (w, h), ang) = cv2.minAreaRect(pts)
    if w < h:                            # OpenCV's angle convention flips
        ang += 90.0
    while ang > 45.0:
        ang -= 90.0
    while ang < -45.0:
        ang += 90.0
    return 0.0 if abs(ang) > max_deg else float(ang)


def _rotate_keep(img, deg):
    """Rotate about the centre, growing the canvas so nothing is cut off."""
    if abs(deg) < 0.05:
        return img
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), deg, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nw / 2.0 - w / 2.0
    M[1, 2] += nh / 2.0 - h / 2.0
    return cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def read_any_orientation(crop, p, reader):
    """Read text without being told which way up it is.

    Plain OCR collapses past about five degrees of rotation: measured on
    synthetic marking, ten degrees returned nothing at all and forty-five
    degrees nothing again. Parts do not arrive aligned to the camera, so the
    tool estimates the skew, corrects it, and then tries the four right-angle
    orientations, keeping whichever reads with the highest confidence.

    The quarter turns are needed because deskew fixes the baseline angle but
    cannot tell upright text from upside-down text: both have a horizontal
    baseline.
    """
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    skew = estimate_skew(gray) if p.get("auto_rotate", True) else 0.0
    base = _rotate_keep(crop, skew) if abs(skew) > 0.2 else crop

    def attempt(img, turn):
        lines = reader(_preprocess(img, p), p)
        if not lines:
            return None, -1.0
        text = " ".join(w for w, _c in lines).strip()
        conf = float(np.mean([c for _w, c in lines]))
        # Additive, not multiplicative. Multiplying confidence by a length
        # factor collapses to zero whenever the engine reports zero confidence,
        # and Tesseract does exactly that on a noisy crop -- every orientation
        # scored 0.000, so length never broke the tie and a garbage upside-down
        # read beat a correct upright one.
        score = conf + 0.04 * min(len(text), 16)
        if turn == 0:
            score += float(p.get("upright_bias", 0.25))
        return lines, score

    def rotate(turn):
        return base if turn == 0 else cv2.rotate(
            base, {90: cv2.ROTATE_90_CLOCKWISE,
                   180: cv2.ROTATE_180,
                   270: cv2.ROTATE_90_COUNTERCLOCKWISE}[turn])

    best, best_conf, best_turn = [], -1.0, 0
    lines, score = attempt(base, 0)
    if lines:
        best, best_conf, best_turn = lines, score, 0

    # Only search the other three orientations when the upright read is poor.
    #
    # Trying all four every time made OCR 77% of the inspection cycle -- 504 ms
    # of a 652 ms total -- because it runs the recogniser four times on every
    # part. Text is upright on the overwhelming majority of parts, so the search
    # is a recovery path, not the normal one. A confident upright read is
    # accepted immediately and the other three turns are never attempted.
    good_enough = float(p.get("accept_upright_above", 0.55))
    if (p.get("try_quarter_turns", True)
            and (not lines or best_conf < good_enough + 0.25)):
        for t in (180, 90, 270):
            lines, score = attempt(rotate(t), t)
            if lines and score > best_conf:
                best, best_conf, best_turn = lines, score, t

    return best, {"skew_deg": round(skew, 2), "quarter_turn": best_turn}


def _tess_config(p):
    """Build the tesseract config, including a character whitelist.

    Restricting the alphabet is the single cheapest accuracy win available on
    industrial marking: you almost always know a lot code cannot contain
    lowercase or punctuation, and telling the recogniser removes a whole class
    of confusions."""
    cfg = p.get("tess_config") or "--psm %s" % int(p.get("psm", 7))
    wl = p.get("charset", "")
    if wl and "char_whitelist" not in cfg:
        cfg += " -c tessedit_char_whitelist=%s" % wl
    return cfg


def _only_charset(lines, p):
    """The allowed characters, for engines that take no whitelist. The
    setting reached Tesseract only: with PaddleOCR a letters-only field still
    read digits, and the control did nothing."""
    wl = p.get("charset", "")
    if not wl:
        return lines
    allowed = set(wl) | {" "}
    out = []
    for text, conf in lines:
        kept = "".join(ch for ch in text if ch in allowed).strip()
        if kept:
            out.append((kept, conf))
    return out


def _read(crop, p):
    """Preprocess, then recognise. Kept as one call for tools that do not care
    about orientation."""
    return _recognise(_preprocess(crop, p), p)


_ENGINE_CALL_LOCK = threading.Lock()


def _recognise(img, p):
    """Serialised for engines that are not safe to call from two threads at
    once (PaddleOCR, EasyOCR hold one model); Tesseract runs as a separate
    process per call and is left free, so jobs run in parallel still read
    text side by side."""
    if _engine(p.get("lang", "en"))["name"] == "tesseract":
        return _recognise_now(img, p)
    with _ENGINE_CALL_LOCK:
        return _recognise_now(img, p)


def _recognise_now(img, p):
    """Recognise text in an image that has ALREADY been preprocessed.

    Split out from _read so the orientation search can preprocess once per
    candidate rotation instead of the wrapper and the reader each doing it,
    which would upscale and threshold the same pixels twice."""
    e = _engine(p.get("lang", "en"))
    if e["obj"] is None:
        raise RuntimeError("no OCR engine installed — pip install paddleocr paddlepaddle")
    if e["name"] == "paddle":
        return _only_charset(_paddle_lines(e["obj"], img), p)
    if e["name"] == "easyocr":
        return _only_charset([(t, float(c)) for _, t, c in e["obj"].readtext(img)], p)
    # image_to_data gives per-word confidence. The previous code called
    # image_to_string and reported a hardcoded 0.5, which made min_confidence a
    # control that did nothing: set it above 0.5 and every read failed, at or
    # below and every read passed. That fake number also fed the margin report
    # in diagnostics, so a fragile OCR step looked perfectly healthy.
    cfg = _tess_config(p)
    try:
        data = e["obj"].image_to_data(img, config=cfg,
                                      output_type=e["obj"].Output.DICT)
    except Exception:
        txt = e["obj"].image_to_string(img, config=cfg).strip()
        return [(txt, 0.0)] if txt else []
    out = []
    for word, conf in zip(data.get("text", []), data.get("conf", [])):
        word = (word or "").strip()
        try:
            c = float(conf)
        except (TypeError, ValueError):
            c = -1.0
        if word and c >= 0:
            out.append((word, c / 100.0))
    return out


def _paddle_boxes(obj, img):
    """[(polygon, text, confidence)] from PaddleOCR on one image, either
    generation -- the positions as well as the text, which _paddle_lines
    throws away."""
    out = []
    if hasattr(obj, "predict"):
        for r in obj.predict(img) or []:
            d = r
            if not hasattr(d, "get"):
                d = getattr(r, "json", None) or {}
            if "rec_texts" not in d and hasattr(d, "get") and isinstance(d.get("res"), dict):
                d = d["res"]
            texts = d.get("rec_texts") or []
            scores = d.get("rec_scores") or [0.0] * len(texts)
            polys = d.get("rec_polys")
            if polys is None or len(polys) != len(texts):
                polys = d.get("dt_polys")
            if polys is None or len(polys) != len(texts):
                h, w = img.shape[:2]
                polys = [[[0, 0], [w, 0], [w, h], [0, h]]] * len(texts)
            for poly, t, c in zip(polys, texts, scores):
                out.append((np.float32(poly).reshape(-1, 2), str(t), float(c)))
        return out
    for page in (obj.ocr(img, cls=True) or []):
        for det in (page or []):
            out.append((np.float32(det[0]).reshape(-1, 2), det[1][0], float(det[1][1])))
    return out


def _latin_only(text):
    """The recogniser knows 18,000 characters, most of them Chinese, and a
    speck or a via on a board is sometimes read as one. For print in Latin
    script those are dropped; set Script to 'any' to keep them."""
    return "".join(ch for ch in text if ord(ch) < 0x250 or ch in "\u2103\u2126\u00b5\u2122").strip()


def _fit_charset(text, charset):
    """Keep the allowed characters. A list with capitals and no small letters
    means the marking is in capitals, so a small letter read is taken as its
    capital rather than dropped: 'Orion' against A-Z is ORION, not O."""
    if not charset:
        return text
    allowed = set(charset) | {" "}
    if not any(ch.islower() for ch in charset):
        text = text.upper()
    elif not any(ch.isupper() for ch in charset):
        text = text.lower()
    return "".join(ch for ch in text if ch in allowed).strip()


# Settings the earlier text tools were tuned with by hand. The reader no
# longer thresholds or rescales by hand, so these are ignored; a recipe that
# still carries them loads and runs.
LEGACY_TEXT_SETTINGS = ("upscale", "denoise", "binarize", "adaptive_block", "close_dots",
                        "clahe", "invert", "auto_rotate", "try_quarter_turns", "lang",
                        "turn", "orientation", "accept_score", "recognise_height",
                        "min_text_height", "min_text_width", "long_side", "read_text",
                        "model", "backend", "precision", "threshold")


# What a speck beside a marking is read as. Measured live on a real board: a
# sideways R15 with dark specks past its '5' read 'R15.' / 'R15,' in 14 of 40
# frames of one unmoved part, the speck pulling the line's confidence from
# 0.999 to 0.86-0.98 -- under a 0.99 minimum, and not 'R15' either.
SPECKS = ".,:;'\"`´‘’“”_-~^°"


STRAY_CUT = 0.7          # a letter or digit read less surely than this is a stray mark


def without_end_specks(line, specks):
    """The line with speck characters taken off its ENDS, and its confidence
    worked out again from the characters left (it is their mean). Inside the
    line they stay: '1.5' is not '15'. The line itself when nothing goes."""
    text = line.get("text", "")
    cc = list(line.get("char_conf") or [])
    if not specks or not text:
        return line
    lo, hi = 0, len(text)
    while lo < hi and (text[lo] in specks or text[lo] == " "):
        lo += 1
    while hi > lo and (text[hi - 1] in specks or text[hi - 1] == " "):
        hi -= 1
    if (lo, hi) == (0, len(text)):
        return line
    out = dict(line, text=text[lo:hi])
    if len(cc) == len(text):
        left = [c for ch, c in zip(text[lo:hi], cc[lo:hi]) if ch != " "] or [0.0]
        out["char_conf"] = cc[lo:hi]
        out["confidence"] = round(float(np.mean(left)), 4)
    if out.get("core"):
        out["core"] = out["core"].strip(specks + " ") or None
    return out


def _unscaled(line, scale):
    """A line read on an image enlarged `scale` times, in the coordinates of
    the image before enlarging."""
    x, y, w, h = line.get("box") or (0, 0, 0, 0)
    return dict(line,
                poly=[[px / scale, py / scale] for px, py in line.get("poly") or []],
                box=[int(round(x / scale)), int(round(y / scale)),
                     int(round(w / scale)), int(round(h / scale))])


def even_contrast(crop):
    """The print's contrast evened out over the region (CLAHE on lightness,
    2.0, 4 x 4 tiles), colour kept.

    12-18 live, one unmoved board, 25 frames: faint print on a dark
    body (R15, the R at 0.26 between 2, 8 and R) and a sideways R50 on a
    shiny body (read upside down as '058') flipped between runs with nothing
    but sensor noise changing -- averaging frames or more light did not
    help, glare made R50 worse. Read evened: R50 25/25 (20 before), every
    other region unchanged; on 695 region-pictures of the other jobs 12 more
    read right ('215' -> 'R15') and none read worse."""
    if crop.ndim == 2:
        return cv2.createCLAHE(2.0, (4, 4)).apply(crop)
    lab = cv2.cvtColor(crop[:, :, :3], cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(2.0, (4, 4)).apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def read_region(tool, image, ctx):
    """Every line of text in the tool's region:
    (lines, unsure, (ox, oy), engine).

    Each line is {'text', 'confidence', 'poly', 'box'} in the coordinates of
    the region's patch. Characters outside the tool's allowed set and lines
    under its minimum length are removed here, so every text tool filters the
    same way. Lines read with less than the minimum confidence come back
    separately as `unsure`: a tool that finds nothing it trusts can then say
    what it saw and how sure it was, instead of "no text"."""
    from . import ocr_engine
    crop, (ox, oy) = tool.crop(image, ctx)
    if crop is None or crop.size == 0:
        raise ValueError("empty region")
    p = tool.p
    even = getattr(tool, "_even_now", None)
    if even is None:
        even = p.get("even_contrast", getattr(tool, "_even_default", False))
    if even:
        crop = even_contrast(crop)
    # Ocv reads its pieces again as one line, in the region's own coordinates
    tool._read_crop = crop
    scale = 1
    if p.get("ai_upscale", False):
        # Sharpen small text (AI): read a 2x ESPCN enlargement; the lines'
        # coordinates are brought back to the region's own below
        from ..core import cv_ai
        crop, scale = cv_ai.upscale(crop)
    # set by Ocv: speck characters to take off line ends, and whether a line
    # whose reading without stray end marks is sure counts as sure
    specks = getattr(tool, "_specks", "") or ""
    sure_by_core = bool(getattr(tool, "_sure_by_core", False))
    detail = str(p.get("detail", "auto") or "auto")
    lines = ocr_engine.read(crop, detail)
    min_conf = float(p.get("min_confidence", 0.5) or 0.0)
    if not lines:
        # nothing located: a box drawn tightly round one marking leaves the
        # detector no background to find it against, so read the box whole
        one = ocr_engine.read_single_line(crop)
        if one is not None and one["confidence"] >= max(min_conf, 0.6):
            lines = [one]
    if scale != 1:
        lines = [_unscaled(ln, scale) for ln in lines]
    if p.get("ignore_stray_marks", True):
        # pad edges and neighbouring parts read as stray letters, differently
        # on each frame: removed, so one part gives one result every run
        lines = ocr_engine.clean_lines(lines)
    charset = p.get("charset", "") or ""
    min_chars = max(1, int(p.get("min_chars", 1) or 1))
    latin = str(p.get("script", "latin") or "latin") != "any"
    kept, unsure = [], []
    def fit(text):
        return _fit_charset(_latin_only(text) if latin else text, charset)

    for ln in lines:
        ln = without_end_specks(ln, specks)
        t = fit(ln["text"])
        if len(t) < min_chars:
            continue
        ln = dict(ln, text=t)
        if ln.get("core"):
            ln["core"] = fit(ln["core"]) or None
        sure = ln["confidence"] >= min_conf or (
            # verifying: the reading without its stray end marks is what is
            # compared, so its own sureness counts. 'R15. 1' read 0.999 for
            # R15 and 0.35-0.66 for the speck and stray '1' after it -- 0.75
            # in all, under a 0.99 minimum, on a perfectly printed part.
            # Only when what it leaves off is plainly stray (STRAY_CUT): R15
            # read with its '5' at 0.74 trims to 'R1', and that is a faint
            # 5, not a speck -- a check expecting R1 must not pass it.
            sure_by_core and ln.get("core") and ln.get("core_confidence", 0.0) >= min_conf
            and ln.get("core_cut", 1.0) < STRAY_CUT)
        (kept if sure else unsure).append(ln)
    return kept, unsure, (ox, oy), ocr_engine.engine_name()


def _readings(lines, norm):
    """What the region could be said to read, for comparing with an expected
    text: all the lines together, each line, and each line without its stray
    end characters (ocr_engine.core_text)."""
    each = [norm(ln["text"]) for ln in lines]
    cores = [norm(ln["core"]) for ln in lines if ln.get("core")]
    return each, cores


def _unsure_note(unsure, min_conf):
    """Why nothing was accepted, when something was seen."""
    best = max(unsure, key=lambda ln: ln["confidence"])
    # rounded down to 3 places: "%.2f" showed 0.987 as "0.99, below the
    # minimum 0.99" -- the right text, and a reason that read as no reason
    conf = int(best["confidence"] * 1000) / 1000.0
    return ("text read with confidence %.3f, below the minimum %.3f: '%s'"
            % (conf, min_conf, best["text"][:40]))


def _common_turn(lines):
    """The way up most of the lines were read: 0, 90, 180 or 270 degrees."""
    turns = [int(ln.get("turn", 0)) for ln in lines]
    return max(set(turns), key=turns.count) if turns else 0


def _line_graphics(lines, ox, oy, status="pass"):
    g = []
    for ln in lines:
        if ln.get("poly"):
            g.append(Graphic("poly", [(ox + x, oy + y) for x, y in ln["poly"]], status,
                             ln["text"][:28]))
    return g


def _blocks(lines, ox, oy):
    return [{"text": ln["text"], "confidence": round(ln["confidence"], 3),
             "box": ln["box"],
             "image_box": [int(ox + ln["box"][0]), int(oy + ln["box"][1]),
                           int(ln["box"][2]), int(ln["box"][3])]} for ln in lines]


def _scanned(tool, ctx):
    """The barcode scanned for this part, when this check compares with it
    and one was scanned (the barcode check on in Settings); else None."""
    if not tool.p.get("compare_barcode"):
        return None
    code = (getattr(ctx, "share", None) or {}).get("barcode")
    code = str(code).strip() if code else ""
    return code or None


def _compare_scanned(tool, ctx, read, exact=False):
    """{} when not comparing; else the comparison's values, with
    barcode_match False when the part does not carry the scanned code."""
    scanned = _scanned(tool, ctx)
    if scanned is None:
        return {}
    from vision_station.core import barcode as barcodes
    match = barcodes.code_matches(scanned, read, look_alike=(not exact) and
                                  bool(tool.p.get("look_alike", True)), exact=exact)
    return {"barcode_scanned": scanned, "barcode_match": bool(match)}


def _reader_error(tool, ctx, e, t0):
    msg = str(e) if isinstance(e, (RuntimeError, ValueError)) else \
        "%s: %s" % (type(e).__name__, e)
    return ToolResult(tool.id, tool.type_name, "error", 0.0, {},
                      tool.roi_graphic(ctx, "error"), msg,
                      (time.perf_counter() - t0) * 1000)


@register("ocr")
class Ocr(Tool):
    """Find every line of text in the region, at any angle, and read it.

    Passes when something is read -- or, with 'Must contain' set, when that
    text appears somewhere in the region."""

    def run(self, image, ctx):
        t0 = time.perf_counter()
        try:
            lines, unsure, (ox, oy), engine = read_region(self, image, ctx)
        except Exception as e:
            return _reader_error(self, ctx, e, t0)
        texts = [ln["text"] for ln in lines]
        text = self.p.get("join", " ").join(texts)
        # The score is what was measured, whatever the threshold: raising the
        # minimum confidence must not change the confidence reported.
        conf = float(np.mean([ln["confidence"] for ln in (lines or unsure)])) \
            if (lines or unsure) else 0.0
        want = (self.p.get("expect_contains") or "").strip()
        ok, why = bool(lines), "" if lines else "no text found in this region"
        if not lines and unsure:
            why = _unsure_note(unsure, float(self.p.get("min_confidence", 0.5) or 0.0))
        if lines and want:
            def squeeze(t):
                t = re.sub(r"\s+", "", t).upper()
                return look_alike(t) if self.p.get("look_alike", True) else t
            need = squeeze(want)
            ok = any(need in squeeze(t) for t in [text] + [ln["core"] for ln in lines
                                                            if ln.get("core")])
            why = "" if ok else "%r not found; read: %s" % (want, " | ".join(texts)[:200])
        cmp = _compare_scanned(self, ctx, [text] + texts +
                               [ln["core"] for ln in lines if ln.get("core")])
        if cmp and not cmp["barcode_match"]:
            ok = False
            why = "Barcode not good: scanned %s, read %s" % (
                cmp["barcode_scanned"], " | ".join(texts)[:120] or "nothing")
        st = "pass" if ok else "fail"
        g = self.roi_graphic(ctx, st, "" if lines else self.id) + \
            _line_graphics(lines, ox, oy, st) + _line_graphics(unsure, ox, oy, "warn")
        return ToolResult(self.id, self.type_name, st, conf,
                          {"text": text, "lines": texts, "texts": texts,
                           "blocks_found": len(lines), "blocks": _blocks(lines, ox, oy),
                           "confidence": round(conf, 3), "engine": engine,
                           "skew_deg": 0.0, "quarter_turn": _common_turn(lines or unsure),
                           **cmp},
                          g, why, (time.perf_counter() - t0) * 1000)


class _LegacyFinder(Ocr):
    """'Find and read all text' and 'AI text detection' were two more ways of
    doing what Read text now does. Recipes that use them still load: they run
    the same reader. Their minimum length and confidence were set to filter
    the noise the old finders produced, and are not carried over."""

    def __init__(self, tool_id, params):
        params = dict(params)
        params["min_chars"] = min(2, int(params.get("min_chars", 1) or 1))
        params["min_confidence"] = max(0.5, float(params.get("min_confidence", 0.0) or 0.0))
        super().__init__(tool_id, params)


register("ocr_auto")(type("OcrAuto", (_LegacyFinder,), {}))
register("text_detect")(type("TextDetect", (_LegacyFinder,), {}))


# Characters a reader confuses with one another in printed markings; each
# goes to one representative before an expected text is compared.
# The small letters are there because a glint on a printed 1 reads as 'i'
# ('RiS' for R15, measured on a real board), and small print read as s or z.
_LOOK_ALIKE = str.maketrans({"O": "0", "o": "0", "Q": "0",
                             "I": "1", "l": "1", "|": "1", "i": "1",
                             "S": "5", "s": "5", "B": "8", "Z": "2", "z": "2"})


def look_alike(text):
    return text.translate(_LOOK_ALIKE)


@register("ocv")
class Ocv(Tool):
    """Verify, don't just read. Give it a pattern or the exact text; the
    marking must match, either as the whole of what the region holds or as
    one of its lines."""

    # Verify reads the region with its contrast evened out unless its
    # settings say no ("even_contrast"): recipes made before 12-18 get it too
    _even_default = True

    def run(self, image, ctx):
        """Read evened (even_contrast); a fail is read once more as taken and
        stands only if that read fails too. Live 12-18: evened read 61/61
        frames right at the job's light levels (7 wrong as taken), but at
        nearly 3x the light glare on a shiny R50 lost it in 7 of 12 frames,
        where as taken it read 11."""
        self._even_now = None
        r = self._run(image, ctx)
        if r.status == "pass" or not self.p.get("even_contrast", True):
            return r
        self._even_now = False
        try:
            r2 = self._run(image, ctx)
        finally:
            self._even_now = None
        r2.ms += r.ms
        return r2 if r2.status == "pass" else r

    def _run(self, image, ctx):
        t0 = time.perf_counter()
        self._specks, self._sure_by_core = self._speck_chars(), True
        try:
            lines, unsure, (ox, oy), engine = read_region(self, image, ctx)
        except Exception as e:
            return _reader_error(self, ctx, e, t0)
        strip = self.p.get("strip_spaces", True)

        def norm(t):
            return re.sub(r"\s+", "", t) if strip else t

        each, cores = _readings(lines, norm)
        text = ("" if strip else " ").join(each)
        conf = float(np.mean([ln["confidence"] for ln in (lines or unsure)])) \
            if (lines or unsure) else 0.0

        # An empty string means "not set". Testing `is not None` treated the
        # blank default from the property sheet as a demand for empty text, so
        # every OCV tool created through the UI failed every part no matter what
        # was printed on it.
        pattern = (self.p.get("expect_regex") or "").strip()
        exact = norm((self.p.get("expect_text") or "").strip())
        matched = None
        if not lines:
            ok, why = False, "no text read"
            if unsure:
                why = _unsure_note(unsure, float(self.p.get("min_confidence", 0.5) or 0.0))
        elif exact:
            # O read for 0, l for 1 -- the reader's look-alikes are not a wrong
            # marking. A box shifted a fraction of a pixel read C01 as CO1 and
            # failed a good part on its own teach picture.
            same = (lambda a, b: look_alike(a) == look_alike(b)) \
                if self.p.get("look_alike", True) else (lambda a, b: a == b)
            matched = next((c for c in [text] + each + cores if same(c, exact)), None)
            ok, why = matched is not None, "read '%s', expected '%s'" % (text[:80], exact)
        elif pattern:
            try:
                rx = re.compile(pattern)
            except re.error as e:
                return _reader_error(self, ctx, ValueError(
                    "the expected pattern is not valid: %s" % e), t0)
            matched = next((c for c in [text] + each + cores if rx.fullmatch(c)), None)
            ok, why = matched is not None, "read '%s' does not match /%s/" % (text[:80], pattern)
        else:
            ok, why = True, ""
        merged_read = None
        if ok and matched is not None and len(lines) > 1 and matched == text \
                and matched not in each and matched not in cores:
            # Matched only by joining pieces: 'R8' + '5' made 'R85' for a part
            # printed R15. The pieces read as one line must say the same.
            from . import ocr_engine
            try:
                one = ocr_engine.read_merged(getattr(self, "_read_crop", None), lines)
            except Exception:
                one = None
            if one is not None and one["confidence"] >= 0.9:
                m2, t2 = self._judge_one(one, norm, exact, pattern)
                if m2 is None:
                    ok, matched, merged_read = False, None, t2
                    why = "pieces '%s' read together as '%s', expected '%s'" % (
                        text[:40], t2, exact or pattern)
        if not ok and merged_read is None and (exact or pattern) and (lines or unsure):
            # The marking may have been cut in pieces ('R8' and '5' for a
            # stacked 'R15', about one frame in six on a real board): read
            # once more as one line. It is still a reading -- a part printed
            # R85 reads R85 and fails -- and must be as sure as any line.
            matched, merged_read = self._read_as_one(lines + unsure, norm, exact, pattern)
            if matched is not None:
                ok, why = True, ""
        st = "pass" if ok else "fail"
        shown = matched if matched is not None else text
        g = self.roi_graphic(ctx, st, shown[:28] or "no read") + _line_graphics(lines, ox, oy, st)
        return ToolResult(self.id, self.type_name, st, conf,
                          {"text": shown, "lines": [ln["text"] for ln in lines],
                           "confidence": round(conf, 3), "engine": engine,
                           "skew_deg": 0.0, "quarter_turn": _common_turn(lines or unsure),
                           "expected": exact or pattern,
                           **({"read_as_one": merged_read} if merged_read else {})},
                          g, "" if ok else why, (time.perf_counter() - t0) * 1000)

    def _read_as_one(self, pieces, norm, exact, pattern):
        """(matched text or None, what was read) for the pieces read again as
        one line (ocr_engine.read_merged): as found, grown a little along the
        text, and the whole region. A match passes only when no reading --
        the first or one of these -- surely says something else."""
        from . import ocr_engine
        crop = getattr(self, "_read_crop", None)
        if any(self._sure_otherwise(ln, norm, exact) for ln in pieces):
            return None, None
        # the pieces together, then the whole region: the detector may have
        # boxed only part of the marking ('in' for the top of 'R15')
        tries = (lambda: ocr_engine.read_merged(crop, pieces),
                 lambda: ocr_engine.read_merged(crop, pieces, pad=0.35),
                 lambda: ocr_engine.read_merged(crop, pieces, pad=0.6),
                 lambda: ocr_engine.read_single_line(crop))
        found, seen = [], None
        for how in tries:
            try:
                one = how()
            except Exception:
                one = None
            if one is None:
                continue
            matched, t = self._judge_one(one, norm, exact, pattern)
            if matched is None and self._sure_otherwise(one, norm, exact):
                return None, t
            if matched is not None:
                found.append((one["confidence"], matched, t))
            seen = seen or t
        if found:
            _c, matched, t = max(found)
            return matched, t
        return None, seen

    SURE_LINE = 0.95             # a reading this sure, of every character, stands

    def _sure_otherwise(self, line, norm, exact):
        """Whether a reading is sure and whole (SURE_LINE for each character,
        as long as the expected text) -- one that no other reading may
        overrule. Measured live on sideways R15s: a box grown round one read
        '815' (the 8 at 0.63) and another 'RI' (the I at 0.35), passing
        checks that expected 815 and R1, while the first reading or the whole
        region said 'R15' at 0.997-0.999. The rescues are for parts whose
        readings are all weak fragments ('un', '5', '0') but one."""
        want = len(exact) if exact else 1
        ln = without_end_specks(line, getattr(self, "_specks", ""))
        cc = [c for ch, c in zip(ln["text"], ln.get("char_conf") or []) if ch != " "]
        return (len(norm(ln["text"])) >= want and ln["confidence"] >= self.SURE_LINE
                and (not cc or min(cc) >= self.SURE_LINE))

    def _speck_chars(self):
        """The speck characters (SPECKS) an expected text does not hold. A
        pattern can mean anything, so with one nothing is taken as a speck."""
        exact = (self.p.get("expect_text") or "").strip()
        if not exact or (self.p.get("expect_regex") or "").strip():
            return ""
        return "".join(ch for ch in SPECKS if ch not in exact)

    def _judge_one(self, one, norm, exact, pattern):
        """(matched text or None, text) for one line read as a whole."""
        one = without_end_specks(one, getattr(self, "_specks", ""))
        t = _fit_charset(_latin_only(one["text"]) if str(self.p.get("script", "latin")
                                                         or "latin") != "any" else one["text"],
                         self.p.get("charset", "") or "")
        t = norm(t)
        if not t or one["confidence"] < max(float(self.p.get("min_confidence", 0.5) or 0.0),
                                            0.6):
            return None, t or None
        if exact:
            same = look_alike(t) == look_alike(exact) if self.p.get("look_alike", True) \
                else t == exact
            return (t if same else None), t
        try:
            return (t if re.fullmatch(pattern, t) else None), t
        except re.error:
            return None, t


def _code_variants(crop):
    """The region as taken, then the versions that rescue a poor code: small
    codes enlarged, low contrast stretched, uneven lighting thresholded away.
    Tried in order and stopped at the first that decodes, so a good code
    costs one attempt."""
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    h, w = g.shape[:2]
    long_side = max(h, w)
    if long_side > 2400:                       # decoders crawl on huge regions
        f = 2400.0 / long_side
        g = cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
        long_side = 2400
    yield "as taken", g
    if long_side < 900:
        up = cv2.resize(g, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        yield "enlarged", up
    else:
        up = g
    yield "contrast", cv2.createCLAHE(3.0, (8, 8)).apply(up)
    blur = cv2.GaussianBlur(up, (0, 0), 1.2)
    yield "sharpened", cv2.addWeighted(up, 1.8, blur, -0.8, 0)
    blk = max(31, (min(up.shape[:2]) // 8) | 1)
    yield "thresholded", cv2.adaptiveThreshold(up, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                               cv2.THRESH_BINARY, blk, 8)
    yield "inverted", 255 - up                 # light code on a dark part


def _decode_codes(img, datamatrix, timeout_ms, engines, ai_qr=False):
    """Every code the installed decoders find in one image. ai_qr: OpenCV's
    WeChat QR reader (core/cv_ai.py) after the classic readers -- a CNN finds
    the code and a second sharpens it, so blurred and tiny QR codes read."""
    found = []
    try:
        from pyzbar.pyzbar import decode as zdecode
        engines.add("pyzbar")
        for d in zdecode(img):
            found.append({"data": d.data.decode("utf-8", "replace"), "symbology": d.type})
    except ImportError:
        pass
    except Exception:
        pass                          # a decode failure is a genuine no-read
    if not found:
        try:
            engines.add("opencv")
            ok, texts, _pts, _ = cv2.QRCodeDetector().detectAndDecodeMulti(img)
            if ok:
                found.extend({"data": t, "symbology": "QRCODE"} for t in texts if t)
        except Exception:
            pass
    if not found and hasattr(cv2, "barcode"):
        try:
            out = cv2.barcode.BarcodeDetector().detectAndDecodeMulti(img)
            texts, kinds = (out[1], out[2]) if len(out) == 4 else (out[0], out[1])
            for t, k in zip(texts or [], kinds or []):
                if t:
                    found.append({"data": t, "symbology": str(k)})
        except Exception:
            pass
    if not found and ai_qr:
        from ..core import cv_ai
        try:
            texts = cv_ai.read_qr(img)
        except Exception:
            texts = None              # a broken network is a no-read, not an error
        if texts is not None:
            engines.add("wechat_qr")
            # marked for the caller's 'read_from'; taken off there
            found.extend({"data": t, "symbology": "QRCODE", "ai": True} for t in texts)
    if not found and datamatrix:
        try:
            from pylibdmtx.pylibdmtx import decode as dmdecode
            engines.add("pylibdmtx")
            for d in dmdecode(img, timeout=int(timeout_ms)):
                found.append({"data": d.data.decode("utf-8", "replace"),
                              "symbology": "DATAMATRIX"})
        except ImportError:
            pass
        except Exception:
            pass
    return found


@register("code_read")
class CodeRead(Tool):
    """DataMatrix / QR / 1D. DataMatrix is everywhere in semiconductor
    traceability. pyzbar and pylibdmtx do most of the reading; OpenCV's own
    QR and barcode readers are always there as well."""

    def run(self, image, ctx):
        t0 = time.perf_counter()
        crop, _ = self.crop(image, ctx)
        if crop is None or crop.size == 0:
            return ToolResult(self.id, self.type_name, "error", 0.0, {},
                              self.roi_graphic(ctx, "error"), "empty region",
                              (time.perf_counter() - t0) * 1000)
        found, engines, how = [], set(), ""
        dm = bool(self.p.get("datamatrix", True))
        budget = int(self.p.get("timeout_ms", 800))
        ai_qr = bool(self.p.get("ai_qr", True))
        for how, img in _code_variants(crop):
            found = _decode_codes(img, dm, budget, engines, ai_qr)
            if found:
                if [f.pop("ai") for f in found if "ai" in f]:
                    how += ", AI QR reader"
                break
            if (time.perf_counter() - t0) * 1000 > 6 * budget:
                break                 # a region with no code must not stall the line

        pattern = (self.p.get("expect_regex") or "").strip()
        ok = bool(found)
        why = "" if found else "no code found in this region"
        data = found[0]["data"] if found else None
        if found and pattern:
            try:
                hit = next((f for f in found if re.fullmatch(pattern, f["data"])), None)
            except re.error as e:
                return ToolResult(self.id, self.type_name, "error", 0.0, {},
                                  self.roi_graphic(ctx, "error"),
                                  "the expected pattern is not valid: %s" % e,
                                  (time.perf_counter() - t0) * 1000)
            ok = hit is not None
            data = hit["data"] if hit else data
            why = "" if ok else "read '%s', which does not match /%s/" % (data[:60], pattern)
        cmp = _compare_scanned(self, ctx, [f["data"] for f in found], exact=True)
        if cmp and not cmp["barcode_match"]:
            ok = False
            why = "Barcode not good: scanned %s, read %s" % (
                cmp["barcode_scanned"], ", ".join(f["data"] for f in found)[:120] or "no code")
        label = data if found else "no read"
        return ToolResult(self.id, self.type_name, "pass" if ok else "fail",
                          1.0 if found else 0.0,
                          {"codes": found, "data": data, "count": len(found),
                           "read_from": how if found else "", **cmp},
                          self.roi_graphic(ctx, "pass" if ok else "fail", str(label)[:40]),
                          why, (time.perf_counter() - t0) * 1000)


def line_for_recognition(gray, box, pad=3, scale=None, target_h=48):
    """One detected line of print, prepared for the recogniser: cropped with a
    margin, upscaled, smoothed, thresholded to dark print on a light ground and
    bordered. None when the box is empty.

    Both text detectors had their own copy, and the copies had drifted: only
    one turned light-on-dark print the right way round, so the classic finder
    passed white-on-black text to the recogniser inverted.

    scale: a fixed upscale factor; otherwise the line is brought to target_h
    pixels tall, since a 12 px line is below what any recogniser handles well."""
    x, y, w, h = box
    H, W = gray.shape[:2]
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
    patch = gray[y0:y1, x0:x1]
    if patch.size == 0:
        return None
    f = scale if scale else max(1.0, target_h / float(max(1, patch.shape[0])))
    sub = cv2.resize(patch, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    sub = cv2.bilateralFilter(sub, 5, 40, 40)
    binar = cv2.adaptiveThreshold(sub, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY, 31, 9)
    if binar.mean() < 110:                # recognisers want dark on light
        binar = 255 - binar
    return cv2.copyMakeBorder(binar, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
