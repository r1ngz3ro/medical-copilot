"""BDPM product catalog: which medicine (CIS) to take the RCP from for a substance.

Sources (ANSM, Base de Données Publique des Médicaments, Licence Ouverte /
etalab-2.0), tab-separated, Windows-1252, CRLF:

    CIS_bdpm.txt        CIS, name, form, routes (;-separated), AMM status,
                        procedure, marketing status, AMM date, ..., holder, ...
    CIS_COMPO_bdpm.txt  CIS, element, substance code, substance name, dose,
                        dose reference, nature (SA = active substance,
                        FT = therapeutic fraction), SA/FT link number
    CIS_GENER_bdpm.txt  generic groups; type 0 marks the princeps

The RCP of every medicine with the same substances and route says much the same
thing, so one reference medicine per substance is enough: a marketed one with
the requested route, preferably the princeps, then the oldest authorisation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from core.text import fold

ENCODING = "cp1252"


@dataclass
class Product:
    cis: str
    name: str
    form: str
    routes: tuple[str, ...]
    procedure: str
    marketed: bool
    authorised: date | None
    holder: str
    substances: set[str] = field(default_factory=set)  # folded, FT preferred
    princeps: bool = False


def _rows(path: Path):
    with path.open(encoding=ENCODING, errors="replace", newline="") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line:
                yield [c.strip() for c in line.split("\t")]


def _date(s: str) -> date | None:
    m = re.fullmatch(r"(\d{2})/(\d{2})/(\d{4})", s)
    return date(int(m[3]), int(m[2]), int(m[1])) if m else None


def load_catalog(folder: Path) -> dict[str, Product]:
    """CIS -> Product, from the three BDPM files in `folder`."""
    products: dict[str, Product] = {}
    for r in _rows(folder / "CIS_bdpm.txt"):
        if len(r) < 11:
            continue
        products[r[0]] = Product(
            cis=r[0],
            name=r[1],
            form=r[2],
            routes=tuple(fold(x) for x in r[3].split(";") if x.strip()),
            procedure=r[5],
            marketed=r[6] == "Commercialisée",
            authorised=_date(r[7]),
            holder=r[10],
        )

    # Active substances: the therapeutic fraction (FT) names the active moiety
    # ("OMÉPRAZOLE" for "OMÉPRAZOLE MAGNÉSIQUE"); fall back to the SA name.
    by_link: dict[tuple[str, str, str], dict[str, str]] = {}
    for r in _rows(folder / "CIS_COMPO_bdpm.txt"):
        if len(r) < 8 or r[0] not in products:
            continue
        cis, element, name, nature, link = r[0], r[1], r[3], r[6], r[7]
        by_link.setdefault((cis, element, link), {})[nature] = name
    for (cis, _, _), names in by_link.items():
        name = names.get("FT") or names.get("SA")
        if name:
            products[cis].substances.add(fold(name))

    gener = folder / "CIS_GENER_bdpm.txt"
    if gener.exists():
        for r in _rows(gener):
            if len(r) >= 4 and r[3] == "0" and r[2] in products:
                products[r[2]].princeps = True
    return products


def _tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", fold(s))


def same_substance(wanted: str, actual: str) -> bool:
    """The wanted name appears as whole words in the BDPM name, so salts and
    their word order are tolerated: 'levothyroxine' matches 'levothyroxine
    sodique', 'metoclopramide' matches 'chlorhydrate de metoclopramide' and
    'nefopam (chlorhydrate de)'."""
    w, a = _tokens(wanted), _tokens(actual)
    return bool(w) and any(a[i : i + len(w)] == w for i in range(len(a) - len(w) + 1))


def matches(product: Product, substances: list[str]) -> bool:
    """Exactly these substances (salts allowed), no more."""
    if len(product.substances) != len(substances):
        return False
    return all(
        any(same_substance(w, a) for a in product.substances) for w in substances
    )


def rank_references(
    products: dict[str, Product], substances: list[str], route: str = "orale"
) -> list[Product]:
    """Marketed medicines with exactly these substances by this route, best
    reference first. Centrally authorised (EU) medicines come last: their RCP
    is on the EMA site, not on the BDPM page. Parallel imports and homeopathy
    are left out (no RCP of their own)."""
    wanted = [fold(s) for s in substances]
    route = fold(route)
    candidates = [
        p
        for p in products.values()
        if p.marketed
        and not any(x in fold(p.procedure) for x in ("homeo", "importation"))
        and any(route in r for r in p.routes)
        and matches(p, wanted)
    ]
    return sorted(
        candidates,
        key=lambda p: (
            is_centralised(p),
            _special_population(p),
            not p.princeps,
            route == "orale" and not any(f in fold(p.form) for f in SOLID_FORMS),
            p.authorised or date.max,
            p.cis,
        ),
    )


# An adult GP's reference: avoid paediatric and nebuliser presentations, and
# for oral use prefer tablets and capsules (adult strengths).
SPECIAL_POPULATION = ("enfant", "nourrisson", "pediatrique", "bebe", "nebulis")
SOLID_FORMS = ("comprime", "gelule", "capsule")


def is_centralised(p: Product) -> bool:
    """EU (centralised) authorisation: the RCP is on the EMA site. Careful:
    'Procédure décentralisée' is a national procedure with an RCP on the BDPM."""
    return fold(p.procedure) == "procedure centralisee"


def _special_population(p: Product) -> bool:
    text = fold(f"{p.name} {p.form}")
    return any(w in text for w in SPECIAL_POPULATION)


def all_substance_sets(products: dict[str, Product]) -> list[dict]:
    """Every (substances, route) pair of a marketed medicine with a French
    authorisation, i.e. whose BDPM page carries the RCP itself; one per pair,
    sorted for a stable build order. Same shape as a build list line."""
    seen: set[tuple[frozenset[str], str]] = set()
    for p in products.values():
        if (
            not p.marketed
            or not p.substances
            or not p.routes
            or is_centralised(p)
            or any(x in fold(p.procedure) for x in ("homeo", "importation"))
        ):
            continue
        seen.add((frozenset(p.substances), p.routes[0]))
    return [
        {"substances": sorted(subs), "route": route, "aliases": [], "cis": None}
        for subs, route in sorted(seen, key=lambda k: (sorted(k[0]), k[1]))
    ]
