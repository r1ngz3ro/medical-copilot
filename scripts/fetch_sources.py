"""Download every medicine the public sources offer, for a later build.

Usage:
    python -m scripts.fetch_sources bdpm [--refresh]   # ANSM BDPM: bulk files + every product page
    python -m scripts.fetch_sources ema  [--refresh]   # EMA: French product information of every
                                                        # authorised human medicine

Download only, nothing is parsed or embedded. Resumable: what is already in the
cache is skipped (--refresh fetches it again).

BDPM: the bulk files (catalog, compositions, generic groups, prices, HAS
opinions...) to data/raw/bdpm/, then the page of every product in CIS_bdpm.txt
(RCP and patient leaflet, marketed or not) gzipped to data/raw/bdpm/rcp/<CIS>.html.gz,
the cache scripts/build_rcp.py reads. One request per second: ~5 h for ~16k pages.

EMA: the medicines data file, then the French product information PDF of every
authorised human medicine; its full text (RCP, annexes, labelling, leaflet) is
gzipped to data/raw/ema/full/<slug>.txt.gz (raw PDFs would take ~2.4 GB).
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import sys
import time

import httpx

from core.bdpm.catalog import ENCODING
from core.bdpm.ema import ema_slug, pdf_url
from scripts.build_rcp import BDPM_DIR, DELAY_S, SITE, USER_AGENT, fetch_rcp
from scripts.build_rcp_ema import EMA_DIR, ema_medicines, get

BULK_FILES = (
    "CIS_bdpm.txt",
    "CIS_CIP_bdpm.txt",
    "CIS_COMPO_bdpm.txt",
    "CIS_HAS_SMR_bdpm.txt",
    "CIS_HAS_ASMR_bdpm.txt",
    "HAS_LiensPageCT_bdpm.txt",
    "CIS_GENER_bdpm.txt",
    "CIS_CPD_bdpm.txt",
    "CIS_InfoImportantes.txt",
    "CIS_CIP_Dispo_Spec.txt",
    "CIS_MITM.txt",
)
PROGRESS_EVERY = 100


def fetch_bdpm(refresh: bool) -> int:
    BDPM_DIR.mkdir(parents=True, exist_ok=True)
    with httpx.Client(
        headers={"User-Agent": USER_AGENT}, timeout=60, follow_redirects=True
    ) as client:
        for name in BULK_FILES:
            for attempt in range(3):
                try:
                    r = client.get(f"{SITE}/download/file/{name}")
                    break
                except httpx.HTTPError as e:
                    print(f"  ! {name}: {e}, retrying")
                    time.sleep(DELAY_S * 10)
            else:
                print(f"  {name}: gave up")
                continue
            if r.status_code == 200 and r.content:
                (BDPM_DIR / name).write_bytes(r.content)
                print(f"  {name}: {len(r.content) / 1e6:.1f} MB")
            else:
                print(f"  {name}: HTTP {r.status_code}, skipped")
            time.sleep(DELAY_S)

        catalog = (BDPM_DIR / "CIS_bdpm.txt").read_text(
            encoding=ENCODING, errors="replace"
        )
        cis = sorted(
            {line.split("\t", 1)[0] for line in catalog.splitlines() if line.strip()}
        )
        fetched = cached = failed = 0
        start = time.time()
        for i, code in enumerate(cis, 1):
            try:
                _, was_fetched = fetch_rcp(client, code, refresh)
            except httpx.HTTPError as e:
                failed += 1
                print(f"  ! {code}: {e}")
                time.sleep(DELAY_S * 5)
                continue
            if was_fetched:
                fetched += 1
                time.sleep(DELAY_S)
            else:
                cached += 1
            if i % PROGRESS_EVERY == 0 or i == len(cis):
                print(
                    f"  {i}/{len(cis)} pages · {fetched} fetched, {cached} cached, "
                    f"{failed} failed · {(time.time() - start) / 60:.0f} min",
                    flush=True,
                )
    return 0


def pdf_full_text(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    return "\n\f".join(page.extract_text() or "" for page in reader.pages)


def fetch_ema(refresh: bool) -> int:
    folder = EMA_DIR / "full"
    folder.mkdir(parents=True, exist_ok=True)
    with httpx.Client(
        headers={"User-Agent": USER_AGENT}, timeout=120, follow_redirects=True
    ) as client:
        medicines = ema_medicines(client, refresh=True)
        slugs = sorted({ema_slug(m["medicine_url"]) for m in medicines})
        fetched = cached = missing = 0
        start = time.time()
        for i, slug in enumerate(slugs, 1):
            path = folder / f"{slug}.txt.gz"
            if path.exists() and not refresh:
                cached += 1
            else:
                try:
                    r = get(client, pdf_url(slug))
                except RuntimeError as e:
                    print(f"  ! {slug}: {e}")
                    missing += 1
                    continue
                time.sleep(3.0)
                if r.status_code != 200 or not r.content.startswith(b"%PDF"):
                    print(f"  ✗ {slug}: HTTP {r.status_code}")
                    missing += 1
                    continue
                try:
                    text = pdf_full_text(r.content)
                except Exception as e:  # noqa: BLE001 - a broken PDF is skipped
                    print(f"  ✗ {slug}: unreadable PDF ({e})")
                    missing += 1
                    continue
                path.write_bytes(gzip.compress(text.encode("utf-8")))
                fetched += 1
            if i % 50 == 0 or i == len(slugs):
                print(
                    f"  {i}/{len(slugs)} medicines · {fetched} fetched, {cached} cached, "
                    f"{missing} missing · {(time.time() - start) / 60:.0f} min",
                    flush=True,
                )
        (folder / "index.json").write_text(
            json.dumps(
                {ema_slug(m["medicine_url"]): m["name_of_medicine"] for m in medicines},
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
        )
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("source", choices=("bdpm", "ema"))
    ap.add_argument("--refresh", action="store_true", help="fetch cached items again")
    args = ap.parse_args(argv[1:])
    return (
        fetch_bdpm(args.refresh) if args.source == "bdpm" else fetch_ema(args.refresh)
    )


if __name__ == "__main__":
    sys.exit(main(sys.argv))
