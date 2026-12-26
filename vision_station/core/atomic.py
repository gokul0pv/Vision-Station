"""Files written whole or not at all.

A recipe written in place with open(path, "w") is empty for a moment, then
half written: a power cut or a full disk at that moment left a taught job
that would not load, and the line stopped. Here the new text goes to a file
beside it, is forced to disk, and then takes the old one's place in one step
(os.replace is atomic on the same volume). Either the old file or the new
one is there afterwards, never a piece of one.
"""
import json
import os
import threading


def read_json(path):
    """A job.json or project.json. With or without the mark Windows Notepad
    puts at the start of a file it saves: such a file was refused."""
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def write_text(path, text, encoding="utf-8"):
    # per thread: two threads saving one file must not share the half-written one
    tmp = "%s.%d.%d.tmp" % (path, os.getpid(), threading.get_ident())
    try:
        with open(tmp, "w", encoding=encoding) as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise


def write_json(path, obj, indent=2, **kw):
    # serialised first: an object json cannot write fails before any file is touched
    write_text(path, json.dumps(obj, indent=indent, **kw))
