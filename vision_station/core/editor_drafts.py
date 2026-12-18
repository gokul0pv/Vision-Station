"""Crash recovery for accepted recipe edits. Only the editor reads drafts.

Keep them outside the application folders so inspection, export and training
continue to use the last explicitly saved recipe.
"""
import hashlib
import json
from pathlib import Path

from vision_station.core import atomic


def path(root, pid):
    key = hashlib.sha256(pid.encode("utf-8")).hexdigest()
    return Path(root) / ".recovery" / (key + ".json")


def _base(project):
    recipe = Path(project.path).read_bytes()
    ref = Path(project.folder) / json.loads(recipe).get("reference_image", "reference.png")
    try:
        stat = ref.stat()
        stamp = [stat.st_mtime_ns, stat.st_size]
    except FileNotFoundError:
        stamp = None
    return [hashlib.sha256(recipe).hexdigest(), stamp]


def write(root, pid, project, *, note=""):
    target = path(root, pid)
    target.parent.mkdir(exist_ok=True)
    atomic.write_json(target, dict(pid=pid, base=_base(project), spec=project.spec,
                                   note=note), indent=None)


def read(root, pid, project):
    try:
        data = json.loads(path(root, pid).read_text(encoding="utf-8"))
        if data["pid"] != pid or data["base"] != _base(project):
            return None
        spec = data["spec"]
        if not isinstance(spec, dict) or spec == project.spec:
            return None
        if not isinstance(spec.get("tools"), list):
            return None
        project.build_tools(spec)
        return spec, str(data.get("note", ""))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def clear(root, pid):
    path(root, pid).unlink(missing_ok=True)
