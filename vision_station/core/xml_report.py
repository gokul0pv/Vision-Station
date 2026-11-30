"""Settings > XML: one XML file per scanned board, once every job of the
application has its picture inspected.

    <InspectionResult>
      <SerialNo>FIC12345678</SerialNo>      the scanned barcode
      <Result>PASS</Result>                 PASS only when every job passed
      <DateTime>2026-11-30T14:35:02</DateTime>
      <Application>demo_led_panel</Application>
      <Jobs><Job name="Top" result="PASS"/>...</Jobs>
    </InspectionResult>

Written to two folders:

    pickup     for the company's system. It takes each file and deletes it
               when it has read it; nothing here deletes from it.
    archive    a copy kept on this PC; files older than keep_days (90 = three
               months) are deleted from it automatically.

Each file is written under a temporary name and renamed when complete, so a
system watching the pickup folder never reads half a file.
"""
import json
import os
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime

DEFAULTS = {
    "enabled": False,
    "pickup_folder": "",     # the company's system fetches (and deletes) from here
    "archive_folder": "",    # kept here for keep_days, then deleted
    "keep_days": 90,         # three months
}
MIN_KEEP_DAYS = 90           # "at least three months"
TMP_SUFFIX = ".part"


def load(qs):
    out = dict(DEFAULTS)
    if qs is None:
        return out
    raw = qs.value("xml/settings")
    if raw:
        try:
            out.update(json.loads(str(raw)))
        except (TypeError, ValueError):
            pass
    out["keep_days"] = max(MIN_KEEP_DAYS, int(out.get("keep_days") or MIN_KEEP_DAYS))
    return out


def save(qs, cfg):
    cfg = dict(DEFAULTS, **(cfg or {}))
    cfg["keep_days"] = max(MIN_KEEP_DAYS, int(cfg.get("keep_days") or MIN_KEEP_DAYS))
    qs.setValue("xml/settings", json.dumps(cfg))
    qs.sync()


def _safe(name):
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(name or "")).strip(" .")
    return s or "no_code"


def build(serial, result, jobs=None, application="", when=None):
    """The XML text (bytes, UTF-8) for one board. jobs: [{"name", "verdict"}]."""
    when = when or time.time()
    root = ET.Element("InspectionResult")
    ET.SubElement(root, "SerialNo").text = str(serial)
    ET.SubElement(root, "Result").text = "PASS" if result == "PASS" else "FAIL"
    ET.SubElement(root, "DateTime").text = datetime.fromtimestamp(when).isoformat(
        timespec="seconds")
    if application:
        ET.SubElement(root, "Application").text = str(application)
    if jobs:
        js = ET.SubElement(root, "Jobs")
        for j in jobs:
            ET.SubElement(js, "Job", name=str(j.get("name", "")),
                          result="PASS" if j.get("verdict") == "PASS" else "FAIL")
    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="utf-8", xml_declaration=True) + b"\n"


def file_name(serial, when=None):
    """<serial>_<yyyymmdd>_<hhmmss>.xml"""
    dt = datetime.fromtimestamp(when or time.time())
    return "%s_%s.xml" % (_safe(serial), dt.strftime("%Y%m%d_%H%M%S"))


def _write_atomic(folder, name, data):
    os.makedirs(folder, exist_ok=True)
    stem, ext = os.path.splitext(name)
    path, n = os.path.join(folder, name), 1
    while os.path.exists(path):                # the same board twice in one second
        path = os.path.join(folder, "%s_%d%s" % (stem, n, ext))
        n += 1
    tmp = path + TMP_SUFFIX
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return path


def write(cfg, serial, result, jobs=None, application="", when=None):
    """Write the board's XML to the pickup and archive folders.
    (paths written, errors) -- an error in one folder never stops the other."""
    cfg = dict(DEFAULTS, **(cfg or {}))
    if not cfg.get("enabled"):
        return [], []
    when = when or time.time()
    data = build(serial, result, jobs, application, when)
    name = file_name(serial, when)
    written, errors = [], []
    folders = [cfg.get("pickup_folder"), cfg.get("archive_folder")]
    seen = set()
    for folder in folders:
        folder = (folder or "").strip()
        if not folder:
            continue
        key = os.path.normcase(os.path.abspath(folder))
        if key in seen:                        # one folder chosen twice: one file
            continue
        seen.add(key)
        try:
            written.append(_write_atomic(folder, name, data))
        except OSError as e:
            errors.append("%s: %s" % (folder, e))
    if not folders[0] and not folders[1]:
        errors.append("no folder chosen for the XML files (Settings > XML)")
    return written, errors


def purge(folder, keep_days=MIN_KEEP_DAYS, now=None):
    """Delete the XML files in folder older than keep_days (never fewer than
    MIN_KEEP_DAYS). Only .xml files directly in the folder are touched.
    Returns how many were deleted."""
    if not folder or not os.path.isdir(folder):
        return 0
    keep = max(MIN_KEEP_DAYS, int(keep_days or MIN_KEEP_DAYS))
    cutoff = (now or time.time()) - keep * 86400
    n = 0
    for name in os.listdir(folder):
        if not name.lower().endswith((".xml", ".xml" + TMP_SUFFIX)):
            continue
        p = os.path.join(folder, name)
        try:
            if os.path.isfile(p) and os.path.getmtime(p) < cutoff:
                os.remove(p)
                n += 1
        except OSError:
            pass
    return n
