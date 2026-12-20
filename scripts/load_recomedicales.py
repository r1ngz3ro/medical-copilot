"""Index the RecoMédicales encyclopedia (clinical guidelines) for the doctor step.

Usage:
    python -m scripts.load_recomedicales              # all Recommandations + Scores pages
    python -m scripts.load_recomedicales --demo       # only the pages the demo patients need
    python -m scripts.load_recomedicales --anchors reco-angine,reco-sinusite

Stored under --doc-id (default: DOCTOR_CORPUS, "recomedicales"). Re-running
replaces that corpus. The source file is CC BY-NC 4.0: local, non-commercial use.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from core.config import settings
from core.doctor.encyclopedia import load_chunks
from core.llm import get_vector_store

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "scrape" / "recomedicales-encyclopedie.md"
EXPECTED = ROOT / "demo" / "patients" / "expected.json"
BATCH = 64


def demo_anchors() -> set[str]:
    cases = json.loads(EXPECTED.read_text(encoding="utf-8"))
    anchors = {
        a
        for k, v in cases.items()
        if not k.startswith("_")
        for a in v["expected_anchors"]
    }
    # A few near-miss pages, so the demo index is not trivially easy.
    anchors |= {
        "reco-otite-moyenne-aigue",
        "reco-sinusite-chronique",
        "reco-hypothyroidie-fruste",
        "reco-dyspepsie",
        "reco-helicobacter-pylori",
        "reco-grippe",
        "reco-infection-urinaire-cystite-pyelonephrite",
        "reco-douleur-neuropathique",
        "reco-hypertension-arterielle",
        "score-mac-isaac",
    }
    return anchors


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("path", nargs="?", type=Path, default=SOURCE)
    ap.add_argument("--doc-id", default=settings.doctor_corpus)
    ap.add_argument(
        "--demo", action="store_true", help="index only the demo patients' pages"
    )
    ap.add_argument("--anchors", help="comma-separated page anchors to index")
    args = ap.parse_args(argv[1:])
    if not args.path.exists():
        print(f"File not found: {args.path}", file=sys.stderr)
        return 1

    anchors: set[str] | None = None
    if args.anchors:
        anchors = {a.strip() for a in args.anchors.split(",") if a.strip()}
    elif args.demo:
        anchors = demo_anchors()

    chunks = load_chunks(args.path, anchors=anchors)
    if anchors:
        missing = anchors - {c.anchor for c in chunks}
        if missing:
            print(f"Warning: anchors not found: {sorted(missing)}", file=sys.stderr)
    pages = len({c.anchor for c in chunks})
    print(f"Parsed {len(chunks)} chunks from {pages} pages of {args.path.name}")

    store = get_vector_store()
    store.col.delete(where={"doc_id": args.doc_id})
    start = time.perf_counter()
    for i in range(0, len(chunks), BATCH):
        batch = chunks[i : i + BATCH]
        texts = [c.text for c in batch]
        store.col.upsert(
            ids=[f"{args.doc_id}:{c.chunk_id}" for c in batch],
            documents=texts,
            embeddings=store.embedder.embed(texts),
            metadatas=[
                {
                    "doc_id": args.doc_id,
                    "chunk_id": c.chunk_id,
                    "page": c.seq,
                    "anchor": c.anchor,
                    "title": c.title,
                    "section": c.section,
                    "part": c.part,
                    "specialties": c.specialties,
                    "updated": c.updated,
                    "url": c.url,
                    "source": args.path.name,
                    "category": "guideline",
                }
                for c in batch
            ],
        )
        done = i + len(batch)
        elapsed = time.perf_counter() - start
        eta = elapsed / done * (len(chunks) - done)
        print(
            f"  {done}/{len(chunks)} chunks  {elapsed:.0f}s elapsed  ~{eta:.0f}s left",
            flush=True,
        )
    print(
        f"Indexed {len(chunks)} chunks as '{args.doc_id}' in "
        f"{time.perf_counter() - start:.1f}s ({settings.embed_provider}:{settings.embed_model})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
