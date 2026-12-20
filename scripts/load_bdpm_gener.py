"""Index the BDPM generic-groups file into the vector store.

Usage:
    python -m scripts.load_bdpm_gener                       # demo subset (78 groups, ~1 min)
    python -m scripts.load_bdpm_gener data/raw/bdpm/CIS_GENER_bdpm.txt --doc-id bdpm_gener
                                                            # full file (1700 groups, ~17 min on CPU)

One record per generic group, stored under the given doc_id (the corpus
name; the assistant searches the one named by ASSISTANT_CORPUS). Re-running
updates that corpus: only new or changed groups are embedded, groups gone from
the file are deleted. Restart the API afterwards: it caches the assistant's
retriever.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from core.config import settings
from core.bdpm.gener import TYPE_LABELS, parse_gener
from core.llm import get_vector_store

DEMO_FILE = Path(__file__).resolve().parents[1] / "demo" / "CIS_GENER_demo.txt"
BATCH = 64


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("path", nargs="?", type=Path, default=DEMO_FILE)
    ap.add_argument(
        "--doc-id", default="bdpm_demo", help="corpus name (default: bdpm_demo)"
    )
    args = ap.parse_args(argv[1:])
    path, doc_id = args.path, args.doc_id
    if not path.exists():
        print(f"File not found: {path}", file=sys.stderr)
        return 1

    groups = parse_gener(path)
    print(
        f"Parsed {len(groups)} groups ({sum(len(g.members) for g in groups)} rows) from {path}"
    )

    store = get_vector_store()
    have = store.col.get(where={"doc_id": doc_id}, include=["documents"])
    indexed = dict(zip(have["ids"], have["documents"], strict=True))
    wanted = {f"{doc_id}:{g.chunk_id}" for g in groups}
    gone = [i for i in indexed if i not in wanted]
    if gone:
        store.col.delete(ids=gone)
    groups = [g for g in groups if indexed.get(f"{doc_id}:{g.chunk_id}") != g.to_text()]
    print(f"{len(groups)} new or changed, {len(gone)} removed, rest unchanged")

    start = time.perf_counter()
    for i in range(0, len(groups), BATCH):
        batch = groups[i : i + BATCH]
        texts = [g.to_text() for g in batch]
        store.col.upsert(
            ids=[f"{doc_id}:{g.chunk_id}" for g in batch],
            documents=texts,
            embeddings=store.embedder.embed(texts),
            metadatas=[
                {
                    "doc_id": doc_id,
                    "chunk_id": g.chunk_id,
                    # "page" is what the shared citation code displays; the
                    # group number is this corpus's natural locator.
                    "page": g.group_id,
                    "group_id": g.group_id,
                    "title": g.label,
                    "source": "BDPM CIS_GENER",
                    "category": "generic_group",
                    "n_members": len(g.members),
                    **{
                        f"n_{TYPE_LABELS[t].replace(' ', '_')}": len(g.cis_by_type(t))
                        for t in TYPE_LABELS
                    },
                }
                for g in batch
            ],
        )
        done = min(i + BATCH, len(groups))
        print(f"\r  embedded {done}/{len(groups)}", end="", flush=True)

    print(
        f"\nIndexed {len(groups)} groups as '{doc_id}'"
        f" in {time.perf_counter() - start:.1f}s "
        f"({settings.embed_provider}:{settings.embed_model}) -> {settings.processed_dir / 'chroma'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
