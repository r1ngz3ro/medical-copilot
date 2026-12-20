"""Parser for an RCP page of the BDPM site (/medicament/<CIS>/extrait).

The page is Word-exported HTML: section headings are <p class=AmmAnnexeTitre2>
("4.2. Posologie et mode d'administration"), sub-headings AmmAnnexeTitre3,
body text AmmCorpsTexte*, dosing often in <table>s. The patient notice follows
the RCP on the same page (AmmNoticeTitre1), and is ignored.

parse_rcp(html) -> {"updated": "25/08/2025" | None,
                    "sections": [{"num": "4.2", "title": ..., "text": ...}, ...]}

Section text keeps one block per line; sub-headings become "— Posologie —"
lines and table rows "cell | cell | cell".
"""

from __future__ import annotations

import html as html_lib
import re
from html.parser import HTMLParser

KEEP_SECTIONS = ("4.1", "4.2", "4.3", "4.4", "4.5", "4.6", "4.7")
_SECTION = re.compile(r"^(\d+\.\d+)\.?\s+(.*)$")
_BLOCKS = {"p", "li", "h1", "h2", "h3", "h4", "h5", "h6"}


class _Blocks(HTMLParser):
    """Flattens the page into (css class, text) blocks in document order;
    a table row becomes one ("row", "a | b | c") block."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[tuple[str, str]] = []
        self._cls: str | None = None
        self._buf: list[str] = []
        self._cells: list[str] | None = None
        self._cell: list[str] | None = None
        self._skip = 0  # inside <script>/<style>

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip += 1
        elif tag == "tr":
            self._flush()
            self._cells = []
        elif tag in ("td", "th") and self._cells is not None:
            self._cell = []
        elif tag in _BLOCKS and self._cell is None:
            self._flush()
            self._cls = dict(attrs).get("class") or tag
        elif tag == "br":
            self._data(" ")

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self._skip = max(0, self._skip - 1)
        elif tag in ("td", "th") and self._cell is not None:
            text = _clean("".join(self._cell))
            if self._cells is not None:
                self._cells.append(text)
            self._cell = None
        elif tag == "tr" and self._cells is not None:
            cells = [c for c in self._cells if c]
            if cells:
                self.blocks.append(("row", " | ".join(cells)))
            self._cells = None
        elif tag in _BLOCKS and self._cell is None:
            self._flush()
        elif tag in ("td", "th"):
            pass

    def handle_data(self, data):
        if not self._skip:
            self._data(data)

    def _data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)
        elif self._cls is not None:
            self._buf.append(data)

    def _flush(self) -> None:
        if self._cls is not None:
            text = _clean("".join(self._buf))
            if text:
                self.blocks.append((self._cls, text))
        self._cls, self._buf = None, []

    def close(self):
        super().close()
        self._flush()


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", html_lib.unescape(s).replace("\xa0", " ")).strip()


def parse_rcp(page: str, keep: tuple[str, ...] = KEEP_SECTIONS) -> dict:
    p = _Blocks()
    p.feed(page)
    p.close()

    sections: list[dict[str, str]] = []
    current: dict | None = None
    lines: list[str] = []

    def close_section() -> None:
        if current is not None and current["num"] in keep:
            text = "\n".join(lines).strip()
            if text:
                sections.append({**current, "text": text})

    for cls, text in p.blocks:
        if "AmmNoticeTitre" in cls:  # the patient notice starts: RCP is over
            break
        if "AmmAnnexeTitre1" in cls or "AmmAnnexeTitre2" in cls:
            m = _SECTION.match(text)
            close_section()
            current = {"num": m[1], "title": m[2].strip()} if m else None
            lines = []
            continue
        if current is None:
            continue
        if "Titre" in cls:
            lines.append(f"— {text} —")
        elif text not in ("Redirection vers le haut de page",):
            lines.append(text)
    close_section()

    m = re.search(r"Mis à jour le\s*:\s*(\d{2}/\d{2}/\d{4})", _clean(page))
    return {"updated": m[1] if m else None, "sections": sections}
