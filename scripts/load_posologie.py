"""Index Markdown dosing sheets (see core/assistant/fiches.py) into the vector store.

Usage:
    python -m scripts.load_posologie                     # demo/posologie_demo.md
    python -m scripts.load_posologie path/to/sheets.md --doc-id my_sheets

Stored under the given doc_id (default "posologie_demo"); the assistant
searches every corpus listed in ASSISTANT_CORPUS. Re-running replaces that
corpus. Restart the API afterwards: it caches the assistant's retriever.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from core.config import settings
from core.assistant.fiches import parse_fiches
from core.llm import get_vector_store

DEMO_FILE = Path(__file__).resolve().parents[1] / "demo" / "posologie_demo.md"


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("path", nargs="?", type=Path, default=DEMO_FILE)
    ap.add_argument("--doc-id", default="posologie_demo")
    args = ap.parse_args(argv[1:])
    if not args.path.exists():
        print(f"File not found: {args.path}", file=sys.stderr)
        return 1

    fiches = parse_fiches(args.path)
    print(f"Parsed {len(fiches)} sheets from {args.path}")

    store = get_vector_store()
    store.col.delete(where={"doc_id": args.doc_id})
    start = time.perf_counter()
    texts = [f.to_text() for f in fiches]
    store.col.upsert(
        ids=[f"{args.doc_id}:{f.ref}" for f in fiches],
        documents=texts,
        embeddings=store.embedder.embed(texts),
        metadatas=[
            {
                "doc_id": args.doc_id,
                "chunk_id": f.ref,
                "page": f.number,
                "ref": f.ref,
                "title": f.title,
                "source": args.path.name,
                "category": "posologie",
            }
            for f in fiches
        ],
    )
    print(
        f"Indexed {len(fiches)} sheets as '{args.doc_id}' in "
        f"{time.perf_counter() - start:.1f}s ({settings.embed_provider}:{settings.embed_model})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
