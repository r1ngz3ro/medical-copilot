"""Prebuilt data shipped in snapshot/, so a fresh clone works without ingestion.

    snapshot/chroma_bge-m3.tgz   the Chroma index (guidelines, generic groups,
                                 dosing sheets), embedded with Ollama bge-m3
    snapshot/rcp_fr.json.gz      the full French RCP dataset (ANSM + EMA)
    snapshot/manifest.json       what is inside, when it was built, sources

restore_index() unpacks the index into the data directory the first time a
vector store is opened, when that directory holds no index yet and the
configured embedding model is the snapshot's (vectors of another model could
not be queried). The RCP dataset is read compressed, as is.

scripts/make_snapshot.py builds these files from the local data.
"""

from __future__ import annotations

import tarfile
import threading
from pathlib import Path

from core.config import Settings
from core.logging_config import get_logger

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_DIR = ROOT / "snapshot"
SNAPSHOT_EMBED = ("ollama", "bge-m3")
CHROMA_ARCHIVE = SNAPSHOT_DIR / "chroma_bge-m3.tgz"
RCP_ARCHIVE = SNAPSHOT_DIR / "rcp_fr.json.gz"
MANIFEST = SNAPSHOT_DIR / "manifest.json"

logger = get_logger("snapshot")
_lock = threading.Lock()


def _embed_model(s: Settings) -> tuple[str, str]:
    return s.embed_provider, s.embed_model.split(":")[0]


def has_index(s: Settings) -> bool:
    return (s.processed_dir / "chroma" / "chroma.sqlite3").exists()


def restore_index(s: Settings) -> bool:
    """Unpack the shipped index if there is none yet. True if it did."""
    with _lock:
        if has_index(s) or not CHROMA_ARCHIVE.exists():
            return False
        if _embed_model(s) != SNAPSHOT_EMBED:
            logger.warning(
                "No index and the snapshot's was built with %s, not %s: "
                "run the loaders (see README) to build one.",
                ":".join(SNAPSHOT_EMBED),
                ":".join(_embed_model(s)),
            )
            return False
        s.processed_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(CHROMA_ARCHIVE) as tar:
            tar.extractall(s.processed_dir, filter="data")
        logger.info("Restored the prebuilt index into %s", s.processed_dir)
        return True
