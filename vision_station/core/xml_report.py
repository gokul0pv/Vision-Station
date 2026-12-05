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

The layout can be edited (Settings > XML > Edit layout): a template with
placeholders, every value XML-escaped when it is put in --

    {SerialNo} {Result} {DateTime} {Date} {Time} {Application} {JobCount}
    {each job} ... {JobName} {JobResult} ... {end}     repeated once per job

and the words for a pass and a fail (PASS / FAIL unless changed). A template
that is not well-formed XML is refused when saved; no template means the
built-in layout above.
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
    "template": "",          # "" = the built-in layout (build)
    "pass_word": "PASS",
    "fail_word": "FAIL",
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


DEFAULT_TEMPLATE = """<?xml version='1.0' encoding='utf-8'?>
<InspectionResult>
  <SerialNo>{SerialNo}</SerialNo>
  <Result>{Result}</Result>
  <DateTime>{DateTime}</DateTime>
  <Application>{Application}</Application>
  <Jobs>
    {each job}<Job name="{JobName}" result="{JobResult}" />{end}
  </Jobs>
</InspectionResult>
"""
FIELDS = ("SerialNo", "Result", "DateTime", "Date", "Time", "Application", "JobCount")
JOB_FIELDS = ("JobName", "JobResult")
_EACH = re.compile(r"\{each job\}(.*?)\{end\}", re.S)
_FIELD = re.compile(r"\{([A-Za-z]+)\}")
EXAMPLE = {"serial": "FIC12345678", "result": "PASS", "application": "demo_led_panel",
           "jobs": [{"name": "Top", "verdict": "PASS"}, {"name": "Bottom", "verdict": "PASS"}]}


def _esc(v):
    return (str(v).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace('"', "&quot;").replace("'", "&apos;"))


def render(template, serial, result, jobs=None, application="", when=None,
           pass_word="PASS", fail_word="FAIL"):
    """The XML (bytes, UTF-8) from an edited layout. ValueError when the
    template is not usable (see check)."""
    dt = datetime.fromtimestamp(when or time.time())
    word = lambda v: (pass_word or "PASS") if v == "PASS" else (fail_word or "FAIL")
    jobs = list(jobs or [])
    values = {"SerialNo": serial, "Result": word(result),
              "DateTime": dt.isoformat(timespec="seconds"),
              "Date": dt.strftime("%Y-%m-%d"), "Time": dt.strftime("%H:%M:%S"),
              "Application": application or "", "JobCount": len(jobs)}

    def fill(text, vals):
        def one(m):
            if m.group(1) not in vals:
                raise ValueError("unknown placeholder {%s}" % m.group(1))
            return _esc(vals[m.group(1)])
        return _FIELD.sub(one, text)

    def each(m):
        # one job per line, at the indentation the block starts at
        line_start = m.string.rfind("\n", 0, m.start()) + 1
        indent = m.string[line_start:m.start()]
        indent = indent if not indent.strip() else ""
        return ("\n" + indent).join(
            fill(m.group(1), dict(values, JobName=j.get("name", ""),
                                  JobResult=word(j.get("verdict"))))
            for j in jobs)

    if template.count("{each job}") != template.count("{end}"):
        raise ValueError("every {each job} needs its {end}")
    text = fill(_EACH.sub(each, template), values)
    data = text.encode("utf-8")
    try:
        ET.fromstring(data)
    except ET.ParseError as e:
        raise ValueError("not well-formed XML: %s" % e)
    return data if data.endswith(b"\n") else data + b"\n"


def check(template, pass_word="PASS", fail_word="FAIL"):
    """What is wrong with a layout, or "" when it makes well-formed XML."""
    if not (template or "").strip():
        return ""
    try:
        render(template, EXAMPLE["serial"], EXAMPLE["result"], EXAMPLE["jobs"],
               EXAMPLE["application"], pass_word=pass_word, fail_word=fail_word)
    except ValueError as e:
        return str(e)
    return ""


def make(cfg, serial, result, jobs=None, application="", when=None):
    """The board's XML from the settings: the edited layout when there is
    one, else the built-in one."""
    cfg = dict(DEFAULTS, **(cfg or {}))
    tpl = (cfg.get("template") or "").strip()
    if not tpl:
        return build(serial, result, jobs, application, when)
    try:
        return render(cfg["template"], serial, result, jobs, application, when,
                      cfg.get("pass_word"), cfg.get("fail_word"))
    except ValueError as e:
        raise ValueError("the XML layout in Settings > XML cannot be used: %s" % e)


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
    written, errors = [], []
    try:
        data = make(cfg, serial, result, jobs, application, when)
    except ValueError as e:
        # a broken layout must not lose the board's result: the built-in
        # layout is written instead, and the problem shown
        errors.append(str(e))
        data = build(serial, result, jobs, application, when)
    name = file_name(serial, when)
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
