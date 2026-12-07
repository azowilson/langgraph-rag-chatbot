"""Deterministic input cleaning (no AI). Length is checked before storage, not here."""

import html
import re

# Control characters (except tab/newline/CR), DEL, zero-width and bidi marks, line/paragraph
# separators and the BOM. Built from code points so the source stays plain ASCII.
_CONTROL_CODEPOINTS = [
    *range(0x09),
    0x0B,
    0x0C,
    *range(0x0E, 0x20),
    0x7F,
    *range(0x200B, 0x2010),
    0x2028,
    0x2029,
    0xFEFF,
]
_CONTROL = re.compile("[" + "".join(re.escape(chr(c)) for c in _CONTROL_CODEPOINTS) + "]")
_TAGS = re.compile(r"<[^>]{0,200}>")
_SPACES = re.compile(r"[ \t]+")
_NEWLINES = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    t = html.unescape(text)
    t = _TAGS.sub(" ", t)
    t = _CONTROL.sub("", t).replace("\r\n", "\n").replace("\r", "\n")
    t = _SPACES.sub(" ", t)
    t = _NEWLINES.sub("\n\n", t)
    return "\n".join(line.strip() for line in t.split("\n")).strip()
