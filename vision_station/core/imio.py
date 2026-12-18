"""Image files on any path.

OpenCV's imread and imwrite take the path as narrow bytes, so on Windows a
path with a character outside the system code page -- a user folder named
"Gökul", a project under "Документы" -- fails: imread returns None and imwrite
returns False, and neither says why. A job saved there lost its reference image
without a word, and every grab of a part image was an acquisition error.

These go through Python's own file handling instead, which takes any path, and
let OpenCV do only the encoding.
"""
import os

import cv2
import numpy as np


def imread(path, flags=cv2.IMREAD_COLOR):
    """cv2.imread for any path: the image, or None when it cannot be read."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except (OSError, ValueError, TypeError):
        return None
    if data.size == 0:
        return None
    img = cv2.imdecode(data, flags)
    if img is None and is_avif(data[:32].tobytes()):
        img = _avif_decode(data.tobytes(), flags)
    return img


# ---------------------------------------------------------------- AVIF
# Result pictures (Settings > Results): a 20 MP board picture is 24 MB as
# PNG, 16.7 MB even as lossless WebP -- the camera's noise at 35 dB gain is
# most of it and cannot be packed. AVIF at quality 55 is 0.9 MB, and differs
# from the original less than a 1-pixel blur (the noise alone) does: SSIM
# 0.957 against 0.959 (12-11, D:\Results). OpenCV's wheel has no AVIF; Pillow
# has, and is used for it only.
AVIF_QUALITY = 0x7A51            # imwrite params key: [AVIF_QUALITY, 0..100]


def is_avif(head):
    return len(head) >= 12 and head[4:8] == b"ftyp" and head[8:12] in (b"avif", b"avis")


def _avif_decode(data, flags=cv2.IMREAD_COLOR):
    try:
        import io
        from PIL import Image
        im = Image.open(io.BytesIO(data))
        if flags == cv2.IMREAD_GRAYSCALE:
            return np.asarray(im.convert("L")).copy()
        if flags == cv2.IMREAD_UNCHANGED and im.mode == "RGBA":
            return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGBA2BGRA)
        return cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def _avif_encode(image, params, info=None):
    import io
    from PIL import Image
    q = 55
    p = list(params or [])
    for i in range(0, len(p) - 1, 2):
        if p[i] in (AVIF_QUALITY, getattr(cv2, "IMWRITE_AVIF_QUALITY", -1)):
            q = int(p[i + 1])
    if image.ndim == 2:
        im = Image.fromarray(image)
    else:
        im = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    kw = {"quality": max(0, min(100, q)), "speed": 8}
    if info:
        import json
        ex = Image.Exif()
        ex[0x010E] = (_KEY + b":").decode() + json.dumps(info, separators=(",", ":"))
        kw["exif"] = ex.tobytes()
    b = io.BytesIO()
    im.save(b, "AVIF", **kw)
    return b.getvalue()


def imwrite(path, image, params=None, info=None):
    """cv2.imwrite for any path. True when the file was written. info: a
    small dict kept inside the file (PNG text chunk, JPEG comment) -- the
    light level a camera picture was taken at -- read back by read_info."""
    ext = os.path.splitext(path)[1] or ".png"
    if ext.lower() == ".avif":
        try:
            data = _avif_encode(image, params, info)
        except Exception:
            return False
    else:
        try:
            ok, buf = cv2.imencode(ext, image, list(params or []))
        except cv2.error:
            return False
        if not ok:
            return False
        data = buf.tobytes()
        if info:
            data = _with_info(data, info)
    try:
        with open(path, "wb") as f:
            f.write(data)
    except OSError:
        return False
    return True


# ---------------------------------------------------------------- picture info
_KEY = b"VisionStation"
_PNG = bytes([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])
_NUL = bytes([0])
_SOI = bytes([0xFF, 0xD8])
_COM = bytes([0xFF, 0xFE])


def _with_info(data, info):
    import json
    import struct
    import zlib
    text = json.dumps(info, separators=(",", ":")).encode("utf-8")
    if data[:8] == _PNG:
        # a tEXt chunk right after IHDR (8 signature + 25 chunk bytes)
        body = b"tEXt" + _KEY + _NUL + text
        chunk = struct.pack(">I", len(body) - 4) + body + \
            struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
        return data[:33] + chunk + data[33:]
    if data[:2] == _SOI:
        com = _KEY + b":" + text
        if len(com) + 2 < 65536:
            return data[:2] + _COM + struct.pack(">H", len(com) + 2) + com + data[2:]
    return data


def read_info(path):
    """The info dict imwrite kept in a picture ({} when none): e.g.
    {"light_level": 12} for a picture saved from the camera."""
    import json
    import struct
    try:
        with open(path, "rb") as f:
            head = f.read(65536)
    except (OSError, TypeError, ValueError):
        return {}
    try:
        if is_avif(head[:32]):
            from PIL import Image
            with Image.open(path) as im:
                v = str(im.getexif().get(0x010E) or "")
            tag = (_KEY + b":").decode()
            return dict(json.loads(v[len(tag):])) if v.startswith(tag) else {}
        if head[:8] == _PNG:
            i = 8
            while i + 8 <= len(head):
                n = struct.unpack(">I", head[i:i + 4])[0]
                kind = head[i + 4:i + 8]
                if kind == b"tEXt":
                    k, _, v = head[i + 8:i + 8 + n].partition(_NUL)
                    if k == _KEY:
                        return dict(json.loads(v.decode("utf-8")))
                if kind == b"IDAT":
                    break
                i += 12 + n
        elif head[:2] == _SOI:
            i = 2
            while i + 4 <= len(head) and head[i] == 0xFF:
                kind, n = head[i + 1], struct.unpack(">H", head[i + 2:i + 4])[0]
                tag = _KEY + b":"
                if kind == 0xFE and head[i + 4:i + 4 + len(tag)] == tag:
                    return dict(json.loads(head[i + 4 + len(tag):i + 2 + n].decode("utf-8")))
                if kind == 0xDA:
                    break
                i += 2 + n
    except (ValueError, struct.error, UnicodeDecodeError, OSError, ImportError):
        pass
    return {}


def light_info():
    """{"light_level": n} for a camera picture taken now, or None."""
    try:
        from vision_station.hardware import light
        lv = light.level_now()
    except Exception:
        return None
    return {"light_level": lv} if lv is not None else None
