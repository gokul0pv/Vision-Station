"""Keyboard hints in the window's wording -- "Press Run (F5)", "(Ctrl+1)" --
shown only when Settings > General > Show keyboard shortcuts in hints is on
(off by default since 2026-12-15: an operator presses the buttons, and the
keys made every sentence longer). Menus keep their shortcuts: Qt shows them
on the right, as every program does."""
import re

_ENABLED = False
_KEYS = re.compile(r"\s*\((?:F\d{1,2}|(?:Ctrl|Shift|Alt)\+[^()]{1,16})\)")


def set_enabled(on):
    global _ENABLED
    _ENABLED = bool(on)


def enabled():
    return _ENABLED


def kb(text):
    """text with its key hints taken out, unless they are wanted."""
    if _ENABLED or not text:
        return text
    return _KEYS.sub("", text)
