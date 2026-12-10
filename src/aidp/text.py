"""Text cleaning and sentence-aware chunking with overlap."""

from __future__ import annotations

import html
import re
import unicodedata
from collections.abc import Iterable

_TAG = re.compile(r"<[^>]+>")
_SPACES = re.compile(r"[ \t\f\v]+")
_BLANK_LINES = re.compile(r"\n{3,}")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
# typographic quotes/dashes, no-break and zero-width spaces -> ASCII (code points, not literals)
_QUOTES = str.maketrans(
    {
        0x2018: "'",
        0x2019: "'",
        0x201C: '"',
        0x201D: '"',
        0x2013: "-",
        0x2014: "-",
        0xA0: " ",
        0x200B: "",
    }
)


def clean_text(text: str, drop_line_patterns: Iterable[str] = ()) -> str:
    """Normalise unicode, strip markup and boilerplate lines, collapse whitespace.

    Paragraph breaks are preserved because they are useful chunk boundaries.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", html.unescape(text)).translate(_QUOTES)
    text = _TAG.sub(" ", text)
    patterns = [re.compile(p, re.IGNORECASE) for p in drop_line_patterns]
    lines = []
    for line in text.splitlines():
        line = _SPACES.sub(" ", line).strip()
        line = line.lstrip("#").strip() if line.startswith("#") else line  # markdown headings
        if any(p.match(line) for p in patterns):
            continue
        lines.append(line)
    return _BLANK_LINES.sub("\n\n", "\n".join(lines)).strip()


def split_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = " ".join(paragraph.split())
        if paragraph and paragraph[-1] not in ".!?:;\"'":
            paragraph += "."  # headings/titles become their own sentence
        if paragraph:
            sentences.extend(s.strip() for s in _SENTENCE_END.split(paragraph) if s.strip())
    return sentences


def chunk_text(
    text: str, chunk_size: int = 120, overlap: int = 30, min_words: int = 0
) -> list[str]:
    """Pack whole sentences into chunks of at most ``chunk_size`` words.

    Consecutive chunks share roughly ``overlap`` words (whole trailing sentences of the
    previous chunk) so that facts spanning a boundary remain retrievable. Sentences longer
    than ``chunk_size`` are split on word boundaries.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    units: list[list[str]] = []
    for sentence in split_sentences(text):
        words = sentence.split()
        for start in range(0, len(words), chunk_size):
            units.append(words[start : start + chunk_size])

    chunks: list[str] = []
    current: list[list[str]] = []
    current_len = 0
    for unit in units:
        if current and current_len + len(unit) > chunk_size:
            chunks.append(" ".join(w for u in current for w in u))
            # carry trailing sentences forward as overlap
            carried: list[list[str]] = []
            carried_len = 0
            for prev in reversed(current):
                if (
                    carried_len + len(prev) > overlap
                    or carried_len + len(prev) + len(unit) > chunk_size
                ):
                    break
                carried.insert(0, prev)
                carried_len += len(prev)
            current, current_len = carried, carried_len
        current.append(unit)
        current_len += len(unit)
    if current:
        tail = " ".join(w for u in current for w in u)
        if not chunks or len(tail.split()) >= min_words:
            chunks.append(tail)
    return chunks
