"""RCPs of EU (centrally) authorised medicines, from the EMA product information.

The BDPM page of a centrally authorised medicine (Ozempic, Jardiance...) only
links to the EMA. The EMA publishes each medicine's product information in
every EU language as one PDF: Annex I is the RCP ("résumé des caractéristiques
du produit"), with the same numbered sections as a BDPM RCP.

    pdf_url(slug)        French product information PDF of an EMA medicine
    pdf_text(data)       text of the RCP part of that PDF (pypdf)
    parse_smpc(text)     {"sections": [{num, title, text}]}, like parse_rcp

Source: European Medicines Agency, product information (EPAR). Reproduction is
authorised provided the source is acknowledged.
"""

from __future__ import annotations

import io
import re

from core.bdpm.catalog import fold
from core.bdpm.rcp import KEEP_SECTIONS

EMA = "https://www.ema.europa.eu"
MAX_PAGES = 40  # sections 4.1-4.7 of the first RCP are well within this

# "4.2 Posologie et mode d'administration", "5. PROPRIÉTÉS..."; the title must
# start with a capital so page numbers and "(voir rubrique 4.4)" never match.
_HEADING = re.compile(r"^\s*(4\.\d|5\.\d?)\.?\s+([A-ZÀ-Ý].*?)\s*$", re.M)


_START = re.compile(r"R[ÉE]SUM[ÉE]\s+DES\s+CARACT[ÉE]RISTIQUES\s+DU\s+PRODUIT", re.I)


# Standard titles, compared without spaces (some PDFs split words: "I ndications").
TITLES = {
    "4.1": ("indication",),
    "4.2": ("posologie",),
    "4.3": ("contre-indication", "contreindication"),
    "4.4": ("mise", "precaution"),
    "4.5": ("interaction",),
    "4.6": ("fertilite", "fecondite", "grossesse"),
    "4.7": ("effet", "aptitude"),
    "4.8": ("effetsindesirables", "effetindesirable"),
    "4.9": ("surdosage",),
    "5": ("proprietes",),
    "5.1": ("proprietes",),
}


def pdf_url(slug: str) -> str:
    return (
        f"{EMA}/fr/documents/product-information/{slug}-epar-product-information_fr.pdf"
    )


def ema_slug(medicine_url: str) -> str:
    """'https://www.ema.europa.eu/en/medicines/human/EPAR/ozempic' -> 'ozempic'."""
    return medicine_url.rstrip("/").rsplit("/", 1)[-1]


def pdf_text(data: bytes) -> str:
    """Text of the first pages, up to the end of section 4.8 of the first RCP."""
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    pages = []
    for page in reader.pages[:MAX_PAGES]:
        pages.append(page.extract_text() or "")
        if re.search(r"(?m)^\s*4\.9\.?\s", pages[-1]):
            break
    return "\n".join(pages)


def _paragraphs(lines: list[str]) -> str:
    """PDF lines -> paragraphs: wrapped lines are joined, blank lines split,
    page numbers dropped."""
    out: list[str] = []
    current: list[str] = []
    for raw in lines:
        line = raw.strip()
        if not line or line.isdigit():
            if current:
                out.append(" ".join(current))
                current = []
            continue
        current.append(line)
    if current:
        out.append(" ".join(current))
    return "\n".join(re.sub(r"\s+", " ", p).strip() for p in out if p.strip())


def parse_smpc(text: str, keep: tuple[str, ...] = KEEP_SECTIONS) -> dict:
    """Sections of the first RCP in the EMA product information text."""
    start = _START.search(text)
    body = text[start.start() :] if start else text
    sections: list[dict] = []
    # Section 5 ends the clinical part; other "5." lines are numbered steps
    # inside a section ("5. Avaler le mélange immédiatement.").
    # A heading carries its standard title: "4.2 Des corticoïdes..." at the
    # start of a line is a cross-reference, not section 4.2.
    heads = [
        m
        for m in _HEADING.finditer(body)
        if fold(m.group(2))
        .replace(" ", "")
        .startswith(TITLES.get(m.group(1).rstrip("."), ("~",)))
    ]
    seen: set[str] = set()
    for i, m in enumerate(heads):
        num = m.group(1).rstrip(".")
        if num in seen or num.startswith("5"):
            break  # section 5, or a second RCP (other strength or form)
        seen.add(num)
        if num not in keep:
            continue
        end = heads[i + 1].start() if i + 1 < len(heads) else len(body)
        content = _paragraphs(body[m.end() : end].splitlines())
        if content:
            sections.append({"num": num, "title": m.group(2).strip(), "text": content})
    return {"sections": sections}
