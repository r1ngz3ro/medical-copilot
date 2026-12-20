"""French RCP dataset (scripts/build_rcp.py) for the pharmacist step.

No vector search: a medication request names its drug, so the RCP is looked
up by substance, and the pharmacist gets the sections that matter for the
patient. Long sections are cut down to the passages that mention a patient
factor (current medicines, kidney, liver, age, pregnancy, comorbidities...),
so the pharmacist sees, e.g., the clopidogrel paragraph of omeprazole's
section 4.5 rather than its 6,000 characters.

    find_rcp(dci)                        -> entry | None
    rcp_records(entry, request, case)    -> records shaped like retriever hits
"""

from __future__ import annotations

import gzip
import json
import re
import threading
from pathlib import Path
from typing import Any

from core.config import settings
from core.bdpm.catalog import fold, same_substance

ROOT = Path(__file__).resolve().parents[2]

# Section number -> (max characters, filtered by patient keywords when longer)
SECTION_RULES = {
    "4.1": 1500,  # indications
    "4.2": 9000,  # posology: kept whole up to this size
    "4.3": 3000,  # contraindications
    "4.4": 3000,  # warnings
    "4.5": 3000,  # interactions
    "4.6": 3000,  # pregnancy, breastfeeding (only when relevant)
    "4.7": 1200,  # driving
}
ALWAYS_WHOLE = ("4.1", "4.2", "4.3", "4.7")  # truncated, never filtered

# Checked in order: "sous-cut" before "cutan", which it contains.
ROUTE_HINTS = {
    "sous-cut": "sous-cutanée",
    "nasal": "nasale",
    "inhal": "inhalée",
    "collyre": "ophtalmique",
    "ophtalm": "ophtalmique",
    "auricul": "auriculaire",
    "intramusc": "intramusculaire",
    "intraveine": "intraveineuse",
    "injectable": "intraveineuse",
    "suppositoire": "rectale",
    "rectal": "rectale",
    "vagin": "vaginale",
    "sublingu": "sublinguale",
    "cutan": "cutanée",
    "creme": "cutanée",
    "pommade": "cutanée",
    "per os": "orale",
    "oral": "orale",
}
STOP = {
    "avec",
    "sans",
    "dans",
    "pour",
    "chez",
    "depuis",
    "traitement",
    "patient",
    "patiente",
    "antecedent",
    "antecedents",
    "connu",
    "connue",
    "aucun",
    "aucune",
    "demande",
    "matin",
    "jour",
    "fois",
    "prise",
    "leger",
    "legere",
    "traite",
    "traitee",
}

_lock = threading.Lock()
_cache: dict[Path, list[dict[str, Any]]] = {}


def dataset_path() -> Path | None:
    """RCP_DATASET, relative to the repo root; None when disabled."""
    if not settings.rcp_dataset:
        return None
    path = Path(settings.rcp_dataset)
    return path if path.is_absolute() else ROOT / path


def _read(path: Path) -> dict[str, Any]:
    """The dataset JSON, plain or gzip-compressed (snapshot/rcp_fr.json.gz)."""
    data = path.read_bytes()
    if path.suffix == ".gz":
        data = gzip.decompress(data)
    return json.loads(data.decode("utf-8"))


def load_entries(path: Path | None = None) -> list[dict[str, Any]]:
    path = path or dataset_path()
    if path is None:
        return []
    with _lock:
        if path not in _cache:
            _cache[path] = _read(path)["entries"] if path.exists() else []
        return _cache[path]


# Route and form words a drug name may carry ("héparine crème", "insuline
# glargine sous-cutanée"); they are not part of the substance name.
_FORM_WORDS = re.compile(
    r"\b(voie|per os|par voie|en spray|spray|sous-cutanee|cutanee|nasale?|"
    r"inhalee?|orale?|injectable|intraveineuse|intramusculaire|ophtalmique|"
    r"collyre|creme|gel|pommade|suppositoire|rectale?|vaginale?|sublinguale?|"
    r"comprimes?|gelules?|sachets?|solution|buvable|locale?)\b"
)


def _split_dci(dci: str) -> tuple[list[str], str | None, str]:
    """'Béclométasone (voie nasale)' -> (['beclometasone'], 'nasale', 'beclometasone')."""
    text = fold(dci)
    hints = " ".join(re.findall(r"\(([^)]*)\)", text)) + " " + text
    route = next((r for k, r in ROUTE_HINTS.items() if k in hints), None)
    base = re.sub(r"\([^)]*\)", " ", text)
    base = _FORM_WORDS.sub(" ", base)
    base = re.sub(r"\s+", " ", base).strip(" ,;-")
    parts = [p.strip() for p in re.split(r"\s*(?:/|\+|,|\bet\b)\s*", base) if p.strip()]
    return parts, route, base


def find_rcp(
    dci: str, entries: list[dict[str, Any]] | None = None
) -> dict[str, Any] | None:
    """The RCP entry for a drug name as the doctor step writes it, or None.
    Several substances ('amoxicilline/acide clavulanique') must all match;
    a route hint ('(voie nasale)') picks between entries of one substance."""
    entries = load_entries() if entries is None else entries
    parts, route, base = _split_dci(dci)
    if not parts:
        return None

    def matches(e: dict[str, Any]) -> bool:
        if base in e["aliases"]:
            return True
        keys = e["keys"]
        return len(keys) == len(parts) and all(
            any(same_substance(k, p) or same_substance(p, k) for p in parts)
            for k in keys
        )

    found = [e for e in entries if matches(e)]
    if not found:
        return None
    wanted = set(re.findall(r"[a-z]+", " ".join(parts)))

    def extra_words(e: dict[str, Any]) -> int:
        """Words of the entry's substances the request does not have
        ('insuline' is closer to 'insuline humaine' than to 'insuline
        glargine + lixisenatide')."""
        return len(set(re.findall(r"[a-z]+", " ".join(e["keys"]))) - wanted)

    # Ties keep the dataset order: the curated list comes first. Fallback
    # entries (EMA medicines not chosen as a reference) only answer when no
    # other entry has the substance, unless their brand name was asked.
    return min(
        found,
        key=lambda e: (
            base not in e["aliases"],
            e.get("fallback", False),
            route is not None and fold(e["route"]) != fold(route),
            route is None and fold(e["route"]) != "orale",
            extra_words(e),
        ),
    )


def patient_keywords(request: dict[str, Any], case: dict[str, Any]) -> set[str]:
    """Words whose mention makes an RCP passage relevant to this patient."""
    words: set[str] = set()

    def add_text(value: Any, first_only: bool = False) -> None:
        for item in value if isinstance(value, list) else [value]:
            if not item:
                continue
            tokens = re.findall(r"[a-z]{5,}", fold(str(item)))
            tokens = [t for t in tokens if t not in STOP]
            words.update(tokens[:1] if first_only else tokens)

    add_text(case.get("current_meds"), first_only=True)  # the drug, not its dose
    add_text(case.get("allergies"))
    add_text(case.get("comorbidities"))
    add_text(request.get("patient_factors"))
    if case.get("renal"):
        words |= {"renal", "renale", "clairance", "dialyse"}
    if case.get("hepatic"):
        words |= {"hepatique", "cirrhose"}
    age = case.get("age")
    if isinstance(age, (int, float)) and age >= 65:
        words |= {"sujet age", "sujets ages", "personnes agees", "patients ages"}
    if case.get("pregnancy"):
        words |= {"grossesse", "enceinte", "trimestre", "allaitement"}
    return words


def _filter(text: str, keywords: set[str], limit: int) -> tuple[str, bool]:
    """(text, shortened?) — the whole text when short enough, else the lines
    that mention a keyword, each with its sub-heading and the next line."""
    if len(text) <= limit:
        return text, False
    lines = text.split("\n")
    keep: set[int] = set()
    heading = None
    for i, line in enumerate(lines):
        if line.startswith("— ") or line.startswith("+ "):
            heading = i
        if any(k in fold(line) for k in keywords):
            keep.update({i, i + 1})
            if heading is not None:
                keep.add(heading)
    picked = [lines[i] for i in sorted(keep) if i < len(lines)]
    out = "\n".join(picked)
    if not out:
        out = text[: limit // 3]
    return out[:limit], True


def rcp_records(
    entry: dict[str, Any], request: dict[str, Any], case: dict[str, Any]
) -> list[dict[str, Any]]:
    """The sections to send the pharmacist, as records shaped like retriever
    hits ({"text", "meta"}), the text starting with its [M<n>] reference."""
    keywords = patient_keywords(request, case)
    pregnant = bool(case.get("pregnancy"))
    records = []
    for s in entry["sections"]:
        num = s["num"]
        if num not in SECTION_RULES or (num == "4.6" and not pregnant):
            continue
        limit = SECTION_RULES[num]
        if num in ALWAYS_WHOLE:
            text = s["text"][:limit]
            note = " (tronqué)" if len(s["text"]) > limit else ""
        else:
            text, cut = _filter(s["text"], keywords, limit)
            note = " (extraits utiles pour ce patient)" if cut else ""
        header = (
            f"[{s['ref']}] RCP {entry.get('origin', 'ANSM')} — {entry['name']} "
            f"({' + '.join(entry['substances'])}) — {num} {s['title']}{note}"
        )
        records.append(
            {
                "text": f"{header}\n{text}",
                "meta": {
                    "category": "rcp",
                    "ref": s["ref"],
                    "title": f"{entry['name']} › {num} {s['title']}",
                    "url": entry["url"],
                    "updated": entry["updated"],
                    "cis": entry["cis"],
                    "origin": entry.get("origin", "ANSM"),
                },
            }
        )
    return records
