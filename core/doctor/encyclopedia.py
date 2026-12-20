"""Parse the RecoMédicales offline encyclopedia (one big Markdown file) into
retrieval chunks for the doctor step.

File layout (scrape/build_recomedicales.py):

    # Recommandations                          <- part
    <!-- topic: … | specialite: A, B | updated: 2026-02-16 | url: https://… -->
    <a id="reco-angine"></a>
    ## Angine                                  <- page
    *Recommandation 2025 · ORL · Sources : … *  <- header (meta, "En bref", keywords)
    ### Résumé des recommandations …           <- section
    #### …                                     <- subsection (kept inside the section)
    ---

Chunks are cut at ### sections, and long sections are split again on blank
lines. Every chunk starts with "Page › Section [› Subsection]" so an excerpt
like "Posologie" still says which disease it is about.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_PARTS = ("Recommandations", "Scores et outils cliniques")
# Bibliographies and training links: keyword noise, no clinical content.
SKIP_SECTIONS = ("Sources", "FMC gratuites")

_PART_RE = re.compile(r"^# (.+?)\s*$")
_PAGE_RE = re.compile(r"^## (.+?)\s*$")
_SECTION_RE = re.compile(r"^### (.+?)\s*$")
_SUB_RE = re.compile(r"^#{4,6} (.+?)\s*$")
_META_RE = re.compile(r"^<!--\s*(.*?)\s*-->\s*$")
_ANCHOR_RE = re.compile(r'^<a id="([^"]+)"></a>\s*$')
_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")


@dataclass
class Page:
    anchor: str
    title: str
    part: str
    specialties: str = ""
    updated: str = ""
    url: str = ""
    header: str = ""  # text between "## Title" and the first ### section
    sections: list[tuple[str, str]] = field(default_factory=list)  # (heading, body)


@dataclass
class Chunk:
    anchor: str
    title: str
    section: str
    part: str
    specialties: str
    updated: str
    url: str
    seq: int
    text: str

    @property
    def chunk_id(self) -> str:
        return f"{self.anchor}#{self.seq}"


def clean(text: str) -> str:
    """Drop link targets and image URLs (noise for BM25 and embeddings)."""
    text = _IMAGE_RE.sub(lambda m: m.group(1), text)
    return _LINK_RE.sub(lambda m: m.group(1), text)


def _parse_meta(comment: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for part in comment.split(" | "):
        key, sep, value = part.partition(":")
        if sep:
            out[key.strip()] = value.strip()
    return out


def parse_pages(
    path: Path, parts: tuple[str, ...] | None = DEFAULT_PARTS
) -> list[Page]:
    """Return the pages of the kept parts (None keeps every part)."""
    pages: list[Page] = []
    part = ""
    meta: dict[str, str] = {}
    anchor = ""
    page: Page | None = None
    heading: str | None = None  # current ### heading; None while in the header
    buf: list[str] = []

    def flush_block() -> None:
        nonlocal buf
        if page is not None:
            body = "\n".join(buf).strip()
            if heading is None:
                page.header = body
            elif body:
                page.sections.append((heading, body))
        buf = []

    def close_page() -> None:
        nonlocal page, heading
        flush_block()
        if page is not None and (parts is None or page.part in parts):
            pages.append(page)
        page, heading = None, None

    for line in path.read_text(encoding="utf-8").splitlines():
        if m := _PART_RE.match(line):
            close_page()
            part, meta, anchor = m.group(1), {}, ""
        elif m := _META_RE.match(line):
            meta = _parse_meta(m.group(1))
        elif m := _ANCHOR_RE.match(line):
            anchor = m.group(1)
        elif m := _PAGE_RE.match(line):
            close_page()
            title = m.group(1)
            page = Page(
                anchor=anchor or re.sub(r"\W+", "-", title.lower()).strip("-"),
                title=title,
                part=part,
                specialties=meta.get("specialite", ""),
                updated=meta.get("updated", ""),
                url=meta.get("url", ""),
            )
            meta, anchor = {}, ""
        elif page is None:
            continue
        elif m := _SECTION_RE.match(line):
            flush_block()
            heading = m.group(1)
        elif line.strip() == "---":
            continue  # page separator
        else:
            buf.append(line)
    close_page()
    return pages


def _split_long(body: str, max_chars: int, overlap: int) -> list[tuple[str, str]]:
    """Split a section body into (subheading, text) pieces of <= ~max_chars.

    Packs blank-line-separated blocks; a block that is itself too long (big
    tables, long lists) is cut at line, then character, boundaries. Each new
    piece repeats the tail of the previous one (about `overlap` chars) so a
    sentence cut at the boundary stays readable.
    """
    blocks: list[str] = []
    for block in re.split(r"\n\s*\n", body):
        block = block.strip()
        if not block:
            continue
        if len(block) <= max_chars:
            blocks.append(block)
            continue
        line_buf = ""
        for ln in block.split("\n"):
            while len(ln) > max_chars:
                if line_buf:
                    blocks.append(line_buf)
                    line_buf = ""
                blocks.append(ln[:max_chars])
                ln = ln[max_chars:]
            if line_buf and len(line_buf) + 1 + len(ln) > max_chars:
                blocks.append(line_buf)
                line_buf = ln
            else:
                line_buf = f"{line_buf}\n{ln}" if line_buf else ln
        if line_buf:
            blocks.append(line_buf)

    pieces: list[tuple[str, str]] = []
    sub = ""
    cur, cur_sub = "", ""
    for block in blocks:
        if m := _SUB_RE.match(block.split("\n", 1)[0]):
            sub = m.group(1)
        if cur and len(cur) + 2 + len(block) > max_chars:
            pieces.append((cur_sub, cur))
            tail = cur[-overlap:]
            nl = tail.find("\n")
            tail = tail[nl + 1 :] if 0 <= nl < len(tail) - 1 else ""
            cur = f"{tail}\n\n{block}" if tail else block
            cur_sub = sub
        else:
            if not cur:
                cur_sub = sub
            cur = f"{cur}\n\n{block}" if cur else block
    if cur:
        pieces.append((cur_sub, cur))
    return pieces


def chunk_page(page: Page, max_chars: int = 1800, overlap: int = 200) -> list[Chunk]:
    def make(seq: int, section: str, sub: str, body: str) -> Chunk:
        crumbs = " › ".join(x for x in (page.title, section, sub) if x)
        return Chunk(
            anchor=page.anchor,
            title=page.title,
            section=section,
            part=page.part,
            specialties=page.specialties,
            updated=page.updated,
            url=page.url,
            seq=seq,
            text=f"{crumbs}\n{body}",
        )

    chunks: list[Chunk] = []
    header = clean(page.header).strip()
    if header:
        chunks.append(make(0, "", "", header[:max_chars]))
    for heading, body in page.sections:
        if heading.startswith(SKIP_SECTIONS):
            continue
        for sub, piece in _split_long(clean(body), max_chars, overlap):
            chunks.append(make(len(chunks), heading, sub, piece))
    return chunks


def load_chunks(
    path: Path,
    parts: tuple[str, ...] | None = DEFAULT_PARTS,
    anchors: set[str] | None = None,
    max_chars: int = 1800,
) -> list[Chunk]:
    pages = parse_pages(path, parts)
    if anchors:
        pages = [p for p in pages if p.anchor in anchors]
    return [c for p in pages for c in chunk_page(p, max_chars=max_chars)]
