"""Export the Python app's settings tables: python tools/export_schema.py <Python app's folder> <out.json>"""
import json, sys
sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])
from vision_station.core import schema as s
t = {"schema": s.SCHEMA, "questions": s.QUESTIONS, "groups": s.GROUPS, "labels": s.LABELS, "legacy_types": s.LEGACY_TYPES,
     "advanced_types": sorted(s.ADVANCED_TYPES), "fixed_types": sorted(s.FIXED_TYPES), "essential": s.ESSENTIAL, "exclusive": s.EXCLUSIVE,
     "help": [[k[0], k[1], v] if isinstance(k, tuple) else [None, k, v] for k, v in s.HELP.items()]}
json.dump(t, open(sys.argv[2], "w", encoding="utf-8"), indent=1, ensure_ascii=False)
