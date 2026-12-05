"""Degenerate-answer check, following paper [1]: a row is degenerate if it is empty,
shorter than 20 characters, or fails the repetition test. A condition with more than
20% degenerate rows is reported but excluded from go/no-go decisions."""

from __future__ import annotations

import re

MIN_CHARS = 20
CELL_THRESHOLD = 0.20


def repetitive(text: str) -> bool:
    """True when the answer is mostly a repeated loop: among answers of 60+ words,
    fewer than 30% distinct word trigrams, or one 30+ character span repeated 4+ times."""
    words = re.findall(r"\w+", text.lower())
    if len(words) >= 60:
        tri = list(zip(words, words[1:], words[2:]))
        if len(set(tri)) / len(tri) < 0.30:
            return True
    return bool(re.search(r"(.{30,}?)\1{3,}", text, re.S))


def is_degenerate(text: str | None) -> tuple[bool, str]:
    if text is None or not text.strip():
        return True, "empty"
    if len(text.strip()) < MIN_CHARS:
        return True, "short"
    if repetitive(text):
        return True, "repetition"
    return False, ""
