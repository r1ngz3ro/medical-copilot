"""Add the RCPs of EU-authorised medicines (EMA) to a French RCP dataset.

Usage (after scripts/build_rcp.py --all):
    python -m scripts.build_rcp_ema --base data/processed/rcp_fr.json

Some medicines sold in France (Ozempic, Jardiance, Forxiga...) are authorised
by the European Commission: their BDPM page has no RCP, only a link to the
EMA. For every substance only sold that way, this script finds the EMA medicine
of one marketed product by brand name (EMA medicines data file), downloads its
French product information PDF and keeps RCP sections 4.1 to 4.7.

The extracted text is cached in data/raw/ema/<slug>.txt.gz; requests are
spaced (EMA answers 429 to fast clients). About 550 PDFs, ~40 minutes the
first time. The entries are appended to --base with references numbered after
its last one, and written to --out (default: --base).

--every also adds every other authorised human medicine of the EMA, read from
the texts scripts/fetch_sources.py ema downloaded (data/raw/ema/full/; no
download here): biosimilars, generics and medicines not sold in France. They
are marked fallback: a substance the dataset already covers keeps its RCP
(core/pharmacy/rcp_store.find_rcp). Substances are the BDPM ones when France sells the medicine, otherwise
the EMA's English INN put in French form ('metformin' -> 'metformine').

Source: European Medicines Agency, product information. Reproduction is
authorised provided the source is acknowledged.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import httpx

from core.bdpm.catalog import (
    Product,
    all_substance_sets,
    fold,
    is_centralised,
    load_catalog,
)
from core.bdpm.ema import EMA, ema_slug, parse_smpc, pdf_text, pdf_url
from scripts.build_rcp import BDPM_DIR, ROOT, USER_AGENT

EMA_DIR = ROOT / "data" / "raw" / "ema"
MEDICINES_JSON = (
    f"{EMA}/en/documents/report/medicines-output-medicines_json-report_en.json"
)
DELAY_S = 3.0
BACKOFF_S = 60.0
MAX_TRIES = 3


def get(client: httpx.Client, url: str) -> httpx.Response:
    """GET with a pause after 429 (rate limit) or a network error."""
    for attempt in range(MAX_TRIES):
        try:
            r = client.get(url)
        except httpx.HTTPError as e:
            print(f"  ! {url}: {e}")
            time.sleep(BACKOFF_S)
            continue
        if r.status_code == 429:
            wait = float(r.headers.get("Retry-After") or BACKOFF_S * (attempt + 1))
            print(f"  … rate limited, waiting {wait:.0f} s")
            time.sleep(wait)
            continue
        return r
    raise RuntimeError(f"gave up on {url}")


def ema_medicines(client: httpx.Client, refresh: bool) -> list[dict]:
    path = EMA_DIR / "medicines.json"
    if refresh or not path.exists():
        r = get(client, MEDICINES_JSON)
        r.raise_for_status()
        EMA_DIR.mkdir(parents=True, exist_ok=True)
        path.write_bytes(r.content)
        time.sleep(DELAY_S)
    data = json.loads(path.read_text(encoding="utf-8"))["data"]
    return [
        m
        for m in data
        if m.get("category") == "Human" and m.get("medicine_status") == "Authorised"
    ]


def brand_index(medicines: list[dict]) -> list[tuple[str, dict]]:
    """(folded EMA name, medicine), longest name first so 'Jardiance' does not
    take 'Synjardy'... and 'Twinrix Adult' wins over 'Twinrix'."""
    pairs = []
    for m in medicines:
        for name in brand_names(m["name_of_medicine"]):
            pairs.append((name, m))
    return sorted(pairs, key=lambda p: len(p[0]), reverse=True)


def brand_names(ema_name: str) -> list[str]:
    """'Ranexa (previously Latixa)' -> ['ranexa', 'latixa']; renamed medicines
    keep their former names in parentheses, and France may sell either."""
    name = fold(ema_name)
    current = re.sub(r"\s*\(.*?\)", "", name).strip()
    former = re.findall(r"\(previously ([^)]*)\)", name)
    names = [current]
    for f in former:
        names += [n.strip() for n in re.split(r"\s+and\s+|,", f) if n.strip()]
    return [n for n in dict.fromkeys(names) if n]


def find_medicine(products: list[Product], brands: list[tuple[str, dict]]):
    for p in products:
        name = fold(p.name)
        for brand, med in brands:
            if name == brand or re.match(rf"{re.escape(brand)}[ ,]", name):
                return p, med
    return None, None


def eu_only_sets(catalog: dict[str, Product]) -> dict[frozenset[str], list[Product]]:
    """Substance sets sold in France only as EU-authorised medicines."""
    national = {frozenset(w["substances"]) for w in all_substance_sets(catalog)}
    out: dict[frozenset[str], list[Product]] = {}
    for p in catalog.values():
        subs = frozenset(p.substances)
        if p.marketed and subs and is_centralised(p) and subs not in national:
            out.setdefault(subs, []).append(p)
    return dict(sorted(out.items(), key=lambda kv: sorted(kv[0])))


def fetch_text(client: httpx.Client, slug: str, refresh: bool) -> str | None:
    cache = EMA_DIR / f"{slug}.txt.gz"
    if cache.exists() and not refresh:
        return gzip.decompress(cache.read_bytes()).decode("utf-8")
    r = get(client, pdf_url(slug))
    time.sleep(DELAY_S)
    if r.status_code != 200 or not r.content.startswith(b"%PDF"):
        return None
    text = pdf_text(r.content)
    EMA_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(gzip.compress(text.encode("utf-8")))
    return text


FULL_DIR = EMA_DIR / "full"
_ROUTE = re.compile(
    r"voie (orale|sous-cutanee|intraveineuse|intramusculaire|cutanee|inhalee|"
    r"ophtalmique|nasale|rectale|vaginale|transdermique|intravitreenne|"
    r"intrathecale|sublinguale|buccale|intravesicale|intra-articulaire)"
)


def french_inn(inn: str) -> str:
    """English INN -> French form, enough for substance matching:
    'insulin glargine' -> 'insuline glargine', 'valproic acid' -> 'acide valproique'."""
    name = fold(inn).strip()
    m = re.fullmatch(r"(\w+)ic acid", name)
    if m:
        return f"acide {m.group(1)}ique"
    words = [w + "e" if re.fullmatch(r"\w+in", w) else w for w in name.split()]
    return " ".join(words)


def route_of(sections: list[dict]) -> str:
    """Route section 4.2 names most ('voie sous-cutanée'; an insulin also
    mentions 'antidiabétiques par voie orale'), else 'non précisée'."""
    text = fold(" ".join(s["text"] for s in sections if s["num"] == "4.2"))
    found = Counter(_ROUTE.findall(text))
    return found.most_common(1)[0][0] if found else "non precisee"


def full_text(slug: str) -> str | None:
    for path in (FULL_DIR / f"{slug}.txt.gz", EMA_DIR / f"{slug}.txt.gz"):
        if path.exists():
            return gzip.decompress(path.read_bytes()).decode("utf-8").replace("\f", "")
    return None


def french_products(
    catalog: dict[str, Product], brands: list[tuple[str, dict]]
) -> dict[str, Product]:
    """EMA slug -> a French product of that medicine (marketed one preferred)."""
    out: dict[str, Product] = {}
    for p in sorted(catalog.values(), key=lambda p: not p.marketed):
        if not is_centralised(p):
            continue
        _, med = find_medicine([p], brands)
        if med is not None:
            out.setdefault(ema_slug(med["medicine_url"]), p)
    return out


def every_entry(med: dict, product: Product | None, sections: list[dict]) -> dict:
    if product is not None:
        subs = sorted(product.substances)
        name, cis = product.name, product.cis
        route = product.routes[0] if product.routes else route_of(sections)
    else:
        inn = med.get("international_non_proprietary_name_common_name") or med.get(
            "active_substance", ""
        )
        subs = sorted(
            {french_inn(x) for x in re.split(r"\s*[;,]\s*", inn) if x.strip()}
        )
        name, cis = f"{med['name_of_medicine']} (UE, non commercialisé en France)", None
        route = route_of(sections)
    return {
        "substances": subs,
        "keys": subs,
        "route": route,
        "aliases": brand_names(med["name_of_medicine"]),
        "cis": cis,
        "name": name,
        "holder": med.get("marketing_authorisation_developer_applicant_holder", ""),
        "princeps": med.get("generic") != "Yes" and med.get("biosimilar") != "Yes",
        "origin": "EMA",
        "fallback": True,
        "url": pdf_url(ema_slug(med["medicine_url"])),
        "updated": (med.get("last_updated_date") or "")[:10] or None,
        "sections": sections,
    }


def last_ref(entries: list[dict]) -> int:
    nums = [int(s["ref"][1:]) for e in entries for s in e["sections"]]
    return max(nums, default=0)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", type=Path, default=ROOT / "data/processed/rcp_fr.json")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--refresh", action="store_true", help="download again")
    ap.add_argument(
        "--every", action="store_true", help="also add every other EMA medicine"
    )
    args = ap.parse_args(argv[1:])
    out_path = args.out or args.base

    base = (
        json.loads(args.base.read_text(encoding="utf-8"))
        if args.base.exists()
        else {"source": "", "entries": []}
    )
    # Re-running replaces the EMA entries instead of adding them twice.
    base["entries"] = [e for e in base["entries"] if e.get("origin") != "EMA"]
    n_ref = last_ref(base["entries"])

    catalog = load_catalog(BDPM_DIR)
    wanted = eu_only_sets(catalog)
    added, missing = [], []
    with httpx.Client(
        headers={"User-Agent": USER_AGENT}, timeout=60, follow_redirects=True
    ) as client:
        medicines = ema_medicines(client, args.refresh)
        brands = brand_index(medicines)
        for i, (subs, products) in enumerate(wanted.items(), 1):
            label = " + ".join(sorted(subs))
            product, med = find_medicine(products, brands)
            if med is None:
                missing.append(f"{label} (no EMA medicine for {products[0].name})")
                continue
            slug = ema_slug(med["medicine_url"])
            try:
                text = fetch_text(client, slug, args.refresh)
            except RuntimeError as e:
                missing.append(f"{label} ({e})")
                continue
            sections = parse_smpc(text) if text else {"sections": []}
            if not sections["sections"]:
                missing.append(f"{label} (no French RCP for {slug})")
                print(f"  ✗ {i:>3}/{len(wanted)} {label[:34]:34} {slug}")
                continue
            numbered = []
            for s in sections["sections"]:
                n_ref += 1
                numbered.append({"ref": f"M{n_ref}", **s})
            added.append(
                {
                    "substances": sorted(subs),
                    "keys": sorted(subs),
                    "route": product.routes[0] if product.routes else "orale",
                    "aliases": brand_names(med["name_of_medicine"]),
                    "cis": product.cis,
                    "name": product.name,
                    "holder": med.get(
                        "marketing_authorisation_developer_applicant_holder", ""
                    ),
                    "princeps": True,
                    "origin": "EMA",
                    "url": pdf_url(slug),
                    "updated": (med.get("last_updated_date") or "")[:10] or None,
                    "sections": numbered,
                }
            )
            chars = sum(len(s["text"]) for s in numbered)
            print(
                f"  ✓ {i:>3}/{len(wanted)} {label[:34]:34} {slug[:28]:28} "
                f"{len(numbered)} sections, {chars:,} chars"
            )

    if args.every:
        done = {e["url"] for e in added}
        in_france = french_products(catalog, brands)
        # References (not generics/biosimilars) first: ties keep dataset order.
        rest = sorted(
            (m for m in medicines if pdf_url(ema_slug(m["medicine_url"])) not in done),
            key=lambda m: (
                m.get("generic") == "Yes" or m.get("biosimilar") == "Yes",
                fold(m["name_of_medicine"]),
            ),
        )
        n_every = 0
        for med in rest:
            slug = ema_slug(med["medicine_url"])
            text = full_text(slug)
            parsed = parse_smpc(text)["sections"] if text else []
            if not parsed:
                missing.append(f"{med['name_of_medicine']} (no French RCP for {slug})")
                continue
            numbered = []
            for sec in parsed:
                n_ref += 1
                numbered.append({"ref": f"M{n_ref}", **sec})
            added.append(every_entry(med, in_france.get(slug), numbered))
            n_every += 1
        print(f"--every: {n_every} more EMA medicines")

    # A former name can be a description ('previously Alendronate sodium and
    # colecalciferol, MSD'): a substance or a company is not a brand alias.
    substances = {k for e in base["entries"] + added for k in e["keys"]}
    for e in added:
        e["aliases"] = [a for a in e["aliases"] if len(a) >= 4 and a not in substances]
    base["entries"] += added
    if "EMA" not in base.get("source", ""):
        base["source"] = (
            base.get("source", "")
            + " ; EMA — product information of EU-authorised medicines (source: "
            "European Medicines Agency)"
        ).strip(" ;")
    out_path.write_text(json.dumps(base, ensure_ascii=False, indent=1), "utf-8")
    print(f"\n{len(added)} EMA RCPs added -> {out_path}")
    if missing:
        print(f"Not found ({len(missing)}):\n  " + "\n  ".join(missing))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
