"""Build the French RCP dataset for the pharmacist step.

Usage:
    python -m scripts.build_rcp                       # demo/rcp_substances.txt -> demo/rcp_demo.json
    python -m scripts.build_rcp my_list.txt --out data/processed/rcp.json
    python -m scripts.build_rcp --all --out data/processed/rcp_fr.json   # whole catalog

For each substance in the list: picks one reference medicine in the BDPM
catalog (core/bdpm/catalog.py), fetches its RCP page from the BDPM site
(cached in data/raw/bdpm/rcp/<CIS>.html, at most one request per second),
and keeps sections 4.1 to 4.7. Each section gets a stable reference M<n>.

The three BDPM catalog files are downloaded to data/raw/bdpm/ if missing
(--refresh downloads them again). No embedding: the pharmacist looks RCPs up
by substance, so the build takes about a minute for 40 substances.

--all adds every substance and route of a marketed, nationally authorised
medicine (~2,100 RCPs, about 45 minutes the first time; pages are cached, so an
interrupted build resumes where it stopped). Lines of the list come first and
keep their aliases and forced CIS.

--cached-only builds from the pages already downloaded (scripts/fetch_sources.py
bdpm): no request, a product whose page is missing is skipped.

Source: ANSM, Base de Données Publique des Médicaments, Licence Ouverte /
etalab-2.0 (reuse allowed with attribution: source and date of update).
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from datetime import date
from pathlib import Path

import httpx

from core.bdpm.catalog import (
    all_substance_sets,
    fold,
    load_catalog,
    rank_references,
)
from core.bdpm.rcp import parse_rcp

ROOT = Path(__file__).resolve().parents[1]
BDPM_DIR = ROOT / "data" / "raw" / "bdpm"
SITE = "https://base-donnees-publique.medicaments.gouv.fr"
CATALOG_FILES = ("CIS_bdpm.txt", "CIS_COMPO_bdpm.txt", "CIS_GENER_bdpm.txt")
USER_AGENT = "guidelinecopilot-rcp/0.1 (research prototype)"
DELAY_S = 1.0
MAX_TRIES = 4
SOURCE = (
    "ANSM — Base de Données Publique des Médicaments (RCP), "
    "Licence Ouverte / etalab-2.0"
)


def read_list(path: Path) -> list[dict]:
    """substances | route | aliases | CIS  (see demo/rcp_substances.txt)."""
    out = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|")] + ["", "", ""]
        out.append(
            {
                "substances": [s.strip() for s in parts[0].split("+") if s.strip()],
                "route": parts[1] or "orale",
                "aliases": [a.strip() for a in parts[2].split(",") if a.strip()],
                "cis": parts[3] or None,
            }
        )
    return out


def download_catalog(client: httpx.Client, refresh: bool) -> None:
    BDPM_DIR.mkdir(parents=True, exist_ok=True)
    for name in CATALOG_FILES:
        path = BDPM_DIR / name
        if path.exists() and not refresh:
            continue
        print(f"Downloading {name}…")
        r = client.get(f"{SITE}/download/file/{name}")
        r.raise_for_status()
        path.write_bytes(r.content)
        time.sleep(DELAY_S)


def is_cached(cis: str) -> bool:
    folder = BDPM_DIR / "rcp"
    return (folder / f"{cis}.html.gz").exists() or (folder / f"{cis}.html").exists()


def fetch_rcp(client: httpx.Client, cis: str, refresh: bool) -> tuple[str, bool]:
    """(page html, fetched from the site?)"""
    folder = BDPM_DIR / "rcp"
    plain, packed = folder / f"{cis}.html", folder / f"{cis}.html.gz"
    if not refresh:
        if packed.exists():
            return gzip.decompress(packed.read_bytes()).decode("utf-8"), False
        if plain.exists():
            return plain.read_text(encoding="utf-8"), False
    r = client.get(f"{SITE}/medicament/{cis}/extrait")
    r.raise_for_status()
    folder.mkdir(parents=True, exist_ok=True)
    packed.write_bytes(gzip.compress(r.text.encode("utf-8")))
    plain.unlink(missing_ok=True)
    return r.text, True


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "list", nargs="?", type=Path, default=ROOT / "demo" / "rcp_substances.txt"
    )
    ap.add_argument("--out", type=Path, default=ROOT / "demo" / "rcp_demo.json")
    ap.add_argument(
        "--refresh", action="store_true", help="download catalog and pages again"
    )
    ap.add_argument(
        "--all",
        action="store_true",
        help="also every substance of the catalog with a French authorisation",
    )
    ap.add_argument(
        "--cached-only",
        action="store_true",
        help="use downloaded pages only, never ask the site",
    )
    args = ap.parse_args(argv[1:])

    wanted = read_list(args.list)
    entries, missing = [], []
    n_ref = 0
    with httpx.Client(
        headers={"User-Agent": USER_AGENT}, timeout=30, follow_redirects=True
    ) as client:
        if not args.cached_only:
            download_catalog(client, args.refresh)
        catalog = load_catalog(BDPM_DIR)
        if args.all:
            wanted += all_substance_sets(catalog)
        done: set[tuple[frozenset[str], str]] = set()
        for i, w in enumerate(wanted, 1):
            label = " + ".join(w["substances"])
            if w["cis"]:
                candidates = [catalog[w["cis"]]] if w["cis"] in catalog else []
            else:
                candidates = rank_references(catalog, w["substances"], w["route"])
            product, rcp, tried = None, None, []
            if (
                candidates
                and (
                    frozenset(candidates[0].substances),
                    fold(w["route"]),
                )
                in done
            ):
                continue  # already covered by a line of the list
            # The first candidates whose page carries the RCP itself (EU-authorised
            # medicines only link to the EMA document).
            if args.cached_only:
                candidates = [c for c in candidates if is_cached(c.cis)]
            for cand in candidates[:MAX_TRIES]:
                try:
                    page, fetched = fetch_rcp(client, cand.cis, args.refresh)
                except httpx.HTTPError as e:
                    print(f"  ! {cand.cis}: {e}")
                    time.sleep(DELAY_S * 5)
                    tried.append(cand.cis)
                    continue
                if fetched:
                    time.sleep(DELAY_S)
                parsed = parse_rcp(page)
                if parsed["sections"]:
                    product, rcp = cand, parsed
                    break
                tried.append(cand.cis)
            if product is None or rcp is None:
                why = (
                    f"no RCP on the BDPM pages of {', '.join(tried)} (EU-authorised?)"
                    if tried
                    else "no marketed medicine found"
                )
                print(f"  ✗ {label} ({w['route']}): {why}")
                missing.append(label)
                continue
            done.add((frozenset(product.substances), fold(w["route"])))
            sections = []
            for s in rcp["sections"]:
                n_ref += 1
                sections.append({"ref": f"M{n_ref}", **s})
            entries.append(
                {
                    "substances": w["substances"],
                    "keys": [fold(s) for s in w["substances"]],
                    "route": w["route"],
                    "aliases": [fold(a) for a in w["aliases"]],
                    "cis": product.cis,
                    "name": product.name,
                    "holder": product.holder,
                    "princeps": product.princeps,
                    "url": f"{SITE}/medicament/{product.cis}/extrait#tab-rcp",
                    "updated": rcp["updated"],
                    "sections": sections,
                }
            )
            chars = sum(len(s["text"]) for s in sections)
            print(
                f"  ✓ {i:>4}/{len(wanted)} {label[:34]:34} {product.cis} {product.name[:48]:48} "
                f"{len(sections)} sections, {chars:,} chars"
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "source": SOURCE,
                "built": date.today().isoformat(),
                "entries": entries,
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    print(
        f"\n{len(entries)} RCPs, {n_ref} sections -> {args.out}"
        + (f"\nNot found: {', '.join(missing)}" if missing else "")
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
