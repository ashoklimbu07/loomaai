"""Clean video caption text (.txt files made from .srt / .vtt captions).

Light cleaning only: removes noise, keeps every spoken word.
Works for any language (English, Nepali, ...).
"""
import re
import unicodedata
from pathlib import Path

CLEAN_SUFFIX = ".clean.txt"

TAGS = re.compile(r"<[^>]+>|\{\\[^}]*\}")                    # <i>, <c.color>, <00:01.000>, {\an8}
SOUND_NOTES = re.compile(r"\[[^\]]*\]|\((?:music|applause|laughter|laughs|inaudible|silence|noise)[^)]*\)", re.I)
MUSIC_SYMBOLS = re.compile(r"[♪♫♬]+")
SPEAKER_ARROWS = re.compile(r"^\s*>>+\s*")                    # ">> " speaker change marks
HTML_ENTITIES = {"&amp;": "&", "&lt;": "<", "&gt;": ">", "&quot;": '"', "&#39;": "'", "&nbsp;": " "}
SPACES = re.compile(r"[ \t ]+")
SENTENCE_END = re.compile(r"(?<=[.!?।])\s+")                  # । = Devanagari danda (Nepali/Hindi full stop)


def clean_line(line: str) -> str:
    for entity, char in HTML_ENTITIES.items():
        line = line.replace(entity, char)
    line = TAGS.sub("", line)
    line = SOUND_NOTES.sub("", line)
    line = MUSIC_SYMBOLS.sub("", line)
    line = SPEAKER_ARROWS.sub("", line)
    return SPACES.sub(" ", line).strip()


def clean_text(raw: str, sentences: bool = True) -> str:
    """Return cleaned text.

    sentences=True  -> broken caption lines are joined, one full sentence per line.
    sentences=False -> original caption lines are kept, just cleaned.
    """
    raw = unicodedata.normalize("NFC", raw.lstrip("﻿"))
    lines = []
    for line in raw.splitlines():
        line = clean_line(line)
        if line and (not lines or line != lines[-1]):         # drop empty and back-to-back duplicate lines
            lines.append(line)

    text = "\n".join(lines)
    if sentences and SENTENCE_END.search(" ".join(lines)):   # no punctuation at all -> keep caption lines
        text = "\n".join(s.strip() for s in SENTENCE_END.split(" ".join(lines)) if s.strip())
    return text + "\n" if text else ""


def find_txt_files(path: Path) -> list[Path]:
    """A single .txt file, or every .txt under a folder (already-cleaned files are skipped)."""
    if path.is_file():
        return [path]
    return sorted(p for p in path.rglob("*.txt") if not p.name.endswith(CLEAN_SUFFIX))


def clean_file(src: Path, inplace: bool = False, sentences: bool = True) -> Path:
    dst = src if inplace else src.with_name(src.name.removesuffix(".txt") + CLEAN_SUFFIX)
    dst.write_text(clean_text(src.read_text(encoding="utf-8", errors="replace"), sentences), encoding="utf-8")
    return dst
