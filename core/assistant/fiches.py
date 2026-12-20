"""Parser for Markdown reference sheets ("fiches"), e.g. demo/posologie_demo.md.

Each sheet is a level-2 section headed "## P<n> · <title>"; everything up to
the next "## " belongs to it. Text before the first sheet (document intro)
is not indexed. Each sheet becomes one self-contained retrievable record,
cited by the assistant as [P<n>].
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_HEADING = re.compile(r"^## (P\d+) · (.+?)\s*$")


@dataclass(frozen=True)
class Fiche:
    ref: str  # "P3"
    title: str  # "Amoxicilline — Clamoxyl"
    body: str  # section text without the heading line

    @property
    def number(self) -> int:
        return int(self.ref[1:])

    def to_text(self) -> str:
        return f"Fiche posologie {self.ref} — {self.title}\n{self.body}"


def parse_fiches(path: str | Path) -> list[Fiche]:
    fiches: list[Fiche] = []
    current: tuple[str, str] | None = None
    body: list[str] = []
    seen: set[str] = set()

    def flush() -> None:
        if current:
            text = "\n".join(body).strip()
            if not text:
                raise ValueError(f"fiche {current[0]} is empty")
            fiches.append(Fiche(ref=current[0], title=current[1], body=text))

    for lineno, line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(), start=1
    ):
        if line.startswith("## "):
            m = _HEADING.match(line)
            if not m:
                raise ValueError(
                    f"line {lineno}: sheet headings must read '## P<n> · <title>'"
                )
            if m.group(1) in seen:
                raise ValueError(f"line {lineno}: duplicate sheet {m.group(1)}")
            flush()
            seen.add(m.group(1))
            current, body = (m.group(1), m.group(2)), []
        elif current:
            body.append(line)
    flush()
    return fiches
