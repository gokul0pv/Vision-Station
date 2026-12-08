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
    return cv2.imdecode(data, flags)


def imwrite(path, image, params=None, info=None):
    """cv2.imwrite for any path. True when the file was written. info: a
    small dict kept inside the file (PNG text chunk, JPEG comment) -- the
    light level a camera picture was taken at -- read back by read_info."""
    ext = os.path.splitext(path)[1] or ".png"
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
    except (ValueError, struct.error, UnicodeDecodeError):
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
