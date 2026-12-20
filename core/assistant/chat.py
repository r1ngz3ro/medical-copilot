"""Conversational assistant over preloaded reference corpora.

Searches the corpora (doc_ids) listed in ASSISTANT_CORPUS, by default:
  - "bdpm_demo": BDPM generic groups (scripts/load_bdpm_gener.py), cited [G<n>]
  - "posologie_demo": adult dosing sheets (scripts/load_posologie.py), cited [P<n>]

Multi-turn; the retriever is built once and cached: re-run a loader, then
restart the API.

stream_chat() yields event dicts the router serialises as NDJSON:
    {"type": "sources", "sources": [...]}   once, before the answer
    {"type": "delta", "text": "..."}         answer tokens
    {"type": "done", "latency_ms": n, "model": "..."}
    {"type": "error", "message": "..."}      instead of done, on failure
"""

from __future__ import annotations

import threading
import time
from typing import Any, Iterator

from core.config import settings
from core.llm import chat_extra_kwargs, get_chat_client, get_vector_store
from core.retrieval.bm25_store import BM25Store
from core.retrieval.hybrid import HybridRetriever

TOP_K = 6
MAX_HISTORY_MESSAGES = 8
MAX_HISTORY_CHARS = 2000

SYSTEM_PROMPT = """You are GenericAssist, an assistant for questions about common \
medicines in France. You answer from two kinds of reference records:

A. Generic groups — ANSM public medicines database (BDPM, file CIS_GENER), cited [G<n>].
   Each record: group number; label (active substance(s) and strength, reference \
(princeps) brand name(s), pharmaceutical form); CIS codes (French medicine identifiers) \
of the princeps and of each generic, by type. No brand names of individual generics.
B. Dosing sheets ("Fiche posologie"), cited [P<n>]: usual adult dosing of a medicine \
(dose per intake, interval, maximum daily dose, adjustments, contraindications, cautions).

Neither contains prices, reimbursement or availability.

Rules:
1. Answer only from the records given with the question. If they do not answer it, \
say so plainly and suggest what to ask instead. Never fill gaps from general knowledge, \
including for dosing.
2. Cite the record after each fact: [G914] for a generic group, [P3] for a dosing sheet.
3. Generic groups: when listing CIS codes, give them all if there are 10 or fewer; \
otherwise give the count and the first five. Several groups can match (different \
strengths or forms): summarise each briefly, or ask which one the user means.
4. Dosing questions: give the usual adult dose per intake, the minimum interval, and \
the maximum per day, as written in the sheet. An adult of any age (e.g. 20 years) \
gets the adult dosing. If the dose depends on the indication (e.g. antibiotics), list \
the indications with their doses and durations rather than picking one, and say the \
prescriber sets the dose. Mention briefly the cautions from the sheet that change the \
dose (weight, kidney or liver function, prescription-only status, key contraindications). \
End every dosing answer with one short sentence: these are usual doses for information; \
follow the prescription or ask a pharmacist or doctor.
5. Reply in the language of the user's latest message (an English question gets an \
English answer even though the records are in French; keep names and CIS codes as \
written). Be concise and use short lists where helpful.
6. Outside dosing answers, do not add advice or referrals unprompted; only if the user \
asks what they should take or substitute, add one short sentence pointing them to a \
pharmacist or prescriber."""

_retriever: HybridRetriever | None = None
_retriever_lock = threading.Lock()


def get_retriever() -> HybridRetriever:
    """Build the hybrid retriever over the assistant's corpora once, then reuse it."""
    global _retriever
    if _retriever is None:
        with _retriever_lock:
            if _retriever is None:
                store = get_vector_store()
                corpora = list(settings.assistant_corpora)
                chunks = store.get_all_chunks(doc_id=corpora)
                if not chunks:
                    raise RuntimeError(
                        f"Aucun des corpus {corpora} n'est indexé. Lancer : "
                        "python -m scripts.load_bdpm_gener && python -m scripts.load_posologie"
                    )
                _retriever = HybridRetriever(
                    vector_store=store, bm25_store=BM25Store(chunks)
                )
    return _retriever


def corpus_stats() -> dict[str, Any]:
    chunks = get_retriever()._bm25._chunks  # noqa: SLF001 - same package, read-only
    groups = [c for c in chunks if c["meta"].get("category") == "generic_group"]
    return {
        "corpora": sorted({c["meta"].get("doc_id") for c in chunks}),
        "groups": len(groups),
        "medicines": sum(int(c["meta"].get("n_members", 0)) for c in groups),
        "sheets": sum(c["meta"].get("category") == "posologie" for c in chunks),
    }


def retrieval_query(messages: list[dict[str, str]]) -> str:
    """Search with the latest user turn, plus the previous one for context.

    Follow-ups like "and the 40 mg?" carry no drug name on their own; the
    previous user turn supplies it. Assistant turns are left out: they
    would pull retrieval toward whatever was already answered.
    """
    user_turns = [m["content"] for m in messages if m["role"] == "user"]
    return "\n".join(user_turns[-2:])


def format_records(chunks: list[dict[str, Any]]) -> str:
    return "\n\n".join(c["text"] for c in chunks) or "(no matching records)"


def build_llm_messages(
    messages: list[dict[str, str]], chunks: list[dict[str, Any]]
) -> list[dict[str, str]]:
    """System prompt + trimmed history + latest question with its records.

    Records are attached only to the latest turn; earlier turns keep just
    their text, which bounds prompt size over a long conversation.
    """
    history = [
        {"role": m["role"], "content": m["content"][:MAX_HISTORY_CHARS]}
        for m in messages[:-1][-MAX_HISTORY_MESSAGES:]
    ]
    question = messages[-1]["content"]
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        *history,
        {
            "role": "user",
            "content": f"{question}\n\n---\nReference records retrieved for this "
            f"question:\n\n{format_records(chunks)}",
        },
    ]


def source_summary(chunk: dict[str, Any]) -> dict[str, Any]:
    """What the UI shows for one retrieved record (a generic group or a sheet)."""
    meta = chunk["meta"]
    if meta.get("category") == "posologie":
        return {
            "kind": "sheet",
            "ref": meta.get("ref"),
            "label": meta.get("title"),
            "text": chunk["text"],
        }
    return {
        "kind": "group",
        "ref": f"G{meta.get('group_id')}",
        "group_id": meta.get("group_id"),
        "label": meta.get("title"),
        "princeps": meta.get("n_princeps", 0),
        "generics": sum(
            int(meta.get(k, 0))
            for k in (
                "n_générique",
                "n_générique_par_complémentarité_posologique",
                "n_générique_substituable",
            )
        ),
        "text": chunk["text"],
    }


def stream_chat(messages: list[dict[str, str]]) -> Iterator[dict[str, Any]]:
    start = time.perf_counter()
    try:
        chunks = get_retriever().search(
            query=retrieval_query(messages),
            top_k=TOP_K,
            doc_id=list(settings.assistant_corpora),
        )
        yield {"type": "sources", "sources": [source_summary(c) for c in chunks]}

        resp = get_chat_client().chat.completions.create(
            model=settings.chat_model,
            messages=build_llm_messages(messages, chunks),
            temperature=0.1,
            stream=True,
            **chat_extra_kwargs(settings),
        )
        for part in resp:
            if not part.choices:
                continue
            delta = part.choices[0].delta.content
            if delta:
                yield {"type": "delta", "text": delta}

        yield {
            "type": "done",
            "latency_ms": int((time.perf_counter() - start) * 1000),
            "model": f"{settings.model_provider}:{settings.chat_model}",
        }
    except Exception as e:  # surfaced to the UI as a message, not a dropped stream
        yield {"type": "error", "message": f"Erreur : {e}"}
