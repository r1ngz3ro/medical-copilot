from __future__ import annotations

from typing import Any, Dict, List, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from core.retrieval.embedder import OpenAIEmbedder


def doc_id_filter(doc_id: Optional[str | List[str]]) -> Optional[Dict[str, Any]]:
    """Chroma `where` clause for one doc_id, any of several, or none."""
    if not doc_id:
        return None
    if isinstance(doc_id, str):
        return {"doc_id": doc_id}
    if len(doc_id) == 1:
        return {"doc_id": doc_id[0]}
    return {"doc_id": {"$in": list(doc_id)}}


class ChromaVectorStore:
    def __init__(
        self,
        persist_dir: str,
        embedder: OpenAIEmbedder,
        collection_name: str = "guidelines",
    ):
        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.col = self.client.get_or_create_collection(name=collection_name)
        self.embedder = embedder

    def query(
        self,
        question: str,
        top_k: int = 5,
        doc_id: Optional[str | List[str]] = None,
    ) -> List[Dict[str, Any]]:
        q_emb = self.embedder.embed([question])[0]
        where = doc_id_filter(doc_id)

        res = self.col.query(
            query_embeddings=[q_emb],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        out: List[Dict[str, Any]] = []
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]

        for doc, meta, dist in zip(docs, metas, dists):
            out.append(
                {
                    "text": doc,
                    "meta": meta,
                    "distance": float(dist),
                }
            )
        return out

    def get_all_chunks(
        self,
        doc_id: Optional[str | List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Return all chunks from the collection (optionally filtered by doc_id).

        Used by BM25Store to build its in-memory keyword index.
        """
        where = doc_id_filter(doc_id)
        res = self.col.get(
            where=where,
            include=["documents", "metadatas"],
        )
        out: List[Dict[str, Any]] = []
        docs = res.get("documents") or []
        metas = res.get("metadatas") or []
        ids = res.get("ids") or []
        for chunk_id, doc, meta in zip(ids, docs, metas):
            out.append({"id": chunk_id, "text": doc, "meta": meta})
        return out
