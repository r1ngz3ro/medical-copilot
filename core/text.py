"""Text normalisation shared by search, catalog matching and evaluation."""

from __future__ import annotations

import re
import unicodedata


def fold(s: str) -> str:
    """Lower case, no accents, single spaces: 'Lévothyroxine  SODIQUE' -> 'levothyroxine sodique'."""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    return re.sub(r"\s+", " ", s).strip()
