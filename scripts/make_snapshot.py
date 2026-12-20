"""Pack the local index and RCP dataset into snapshot/ (see core/snapshot.py).

Usage:
    python -m scripts.make_snapshot [--rcp data/processed/rcp_fr.json]
    python -m scripts.make_snapshot --rcp-only    # drug data changed, index did not

Run after rebuilding the data (loaders, build_rcp, build_rcp_ema), then commit
snapshot/. --rcp-only keeps the index archive as it is: rewriting it adds
~45 MB to the git history even when nothing in it changed. Only the corpora the app uses are kept: anything else in the index
(e.g. an old upload) is left out. Needs EMBED_PROVIDER=ollama with bge-m3, the
model a clone will query the index with.
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import sys
import tarfile
import tempfile
from collections import Counter
from datetime import date
from pathlib import Path

from core.config import settings
from core.llm import get_vector_store
from core.retrieval.vectorstore import ChromaVectorStore
from core.snapshot import (
    CHROMA_ARCHIVE,
    MANIFEST,
    RCP_ARCHIVE,
    SNAPSHOT_DIR,
    SNAPSHOT_EMBED,
    _embed_model,
)

ROOT = Path(__file__).resolve().parents[1]
KEEP = (settings.doctor_corpus, "bdpm_gener", "bdpm_demo", "posologie_demo")


def pack_index(tmp: Path) -> Counter:
    """Copy the local index, drop other corpora, archive it."""
    src = settings.processed_dir / "chroma"
    work = tmp / "chroma"
    shutil.copytree(src, work)
    store = ChromaVectorStore(persist_dir=str(work), embedder=None)
    ids = store.col.get(include=["metadatas"])
    drop = [
        i for i, m in zip(ids["ids"], ids["metadatas"]) if m.get("doc_id") not in KEEP
    ]
    if drop:
        store.col.delete(ids=drop)
    counts = Counter(
        m.get("doc_id") for m in store.col.get(include=["metadatas"])["metadatas"]
    )
    del store  # close before archiving
    with tarfile.open(CHROMA_ARCHIVE, "w:gz", compresslevel=9) as tar:
        tar.add(work, arcname="chroma")
    return counts


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rcp", type=Path, default=ROOT / "data/processed/rcp_fr.json")
    ap.add_argument(
        "--rcp-only", action="store_true", help="repack the RCP dataset only"
    )
    args = ap.parse_args(argv[1:])
    if args.rcp_only:
        if not (CHROMA_ARCHIVE.exists() and MANIFEST.exists()):
            print("No snapshot to update: run without --rcp-only first")
            return 1
        counts = Counter(
            json.loads(MANIFEST.read_text(encoding="utf-8"))["index"][
                "chunks_per_corpus"
            ]
        )
    elif _embed_model(settings) != SNAPSHOT_EMBED:
        print(
            f"Needs embeddings {':'.join(SNAPSHOT_EMBED)}, not {':'.join(_embed_model(settings))}"
        )
        return 1
    else:
        get_vector_store()  # fails early without a configured model
        SNAPSHOT_DIR.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            counts = pack_index(Path(tmp))
    rcp = json.loads(args.rcp.read_text(encoding="utf-8"))
    RCP_ARCHIVE.write_bytes(
        gzip.compress(args.rcp.read_bytes(), compresslevel=9, mtime=0)
    )

    origins = Counter(e.get("origin", "ANSM") for e in rcp["entries"])
    manifest = {
        "built": date.today().isoformat(),
        "embeddings": ":".join(SNAPSHOT_EMBED),
        "index": {
            "file": CHROMA_ARCHIVE.name,
            "chunks_per_corpus": dict(sorted(counts.items())),
        },
        "rcp": {
            "file": RCP_ARCHIVE.name,
            "built": rcp.get("built"),
            "entries": len(rcp["entries"]),
            "by_origin": dict(origins),
            "sections": sum(len(e["sections"]) for e in rcp["entries"]),
        },
        "sources": [
            "RecoMédicales encyclopedia, CC BY-NC 4.0 (non-commercial use only)",
            "ANSM — Base de Données Publique des Médicaments, Licence Ouverte / etalab-2.0",
            "European Medicines Agency — product information (source acknowledged)",
        ],
    }
    MANIFEST.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", "utf-8"
    )
    for f in (CHROMA_ARCHIVE, RCP_ARCHIVE):
        print(f"{f.relative_to(ROOT)}  {f.stat().st_size / 1e6:.1f} MB")
    print(json.dumps(manifest["index"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
