"""Doctor step: patient folder (free text) -> guideline-grounded consult.

Three stages, each a plain function so it can be tested and timed alone:

    extract_case(folder_text)        LLM -> structured case + search queries
    retrieve_guidelines(case)        hybrid search over the guideline corpus
    consult(case, chunks)            LLM -> assessment, management and
                                     medication_requests (the future handoff
                                     to the pharmacy RAG), cited [R<n>]

run_doctor() chains them and records the timing of each stage.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Iterator
from typing import Any

from core.config import settings
from core.errors import PipelineError
from core.llm import get_vector_store, new_llm_session
from core.llm_json import as_list, llm_json
from core.retrieval.bm25_store import BM25Store
from core.retrieval.hybrid import HybridRetriever

MAX_QUERIES = 4
PER_QUERY_K = 5
TOP_K = 8
MAX_PER_PAGE = 5

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

EXTRACT_PROMPT = """You read a French patient folder (free text) for a general \
practitioner and extract the facts that drive guideline-based treatment choices.

Return ONLY a JSON object, no prose, with exactly these keys:
{
  "age": integer or null,
  "sex": "F" | "M" | null,
  "weight_kg": number or null,
  "pregnancy": string or null,          // e.g. "28 SA", null if not pregnant
  "renal": string or null,              // eGFR / creatinine as written, null if not given
  "hepatic": string or null,
  "allergies": [string],                // with the reaction if given
  "current_meds": [string],             // with dose if given
  "comorbidities": [string],
  "chief_complaint": string,            // one short French phrase
  "key_findings": [string],             // exam, scores, test results that matter
  "doctor_questions": [string],         // what the doctor asks, in French
  "search_queries": [string]            // 2 to 4 queries, see below
}

search_queries: short French keyword queries to find the relevant sections of a \
French clinical guideline encyclopedia (RecoMédicales). One query for the main \
diagnosis and its treatment, plus one per patient factor that changes the treatment \
(allergy, pregnancy, renal failure, interacting drug, comorbidity). Use guideline \
vocabulary, e.g. "angine streptococcique TDR positif antibiothérapie adulte", \
"allergie pénicilline alternative antibiotique sinusite", "migraine grossesse \
traitement de crise". A second problem that has its own guideline (dyslipidémie, \
HTA, tabagisme, insuffisance rénale chronique...) gets its own query WITHOUT the \
main diagnosis words, otherwise the main diagnosis page hides it: write \
"dyslipidémie statine LDL cible prévention cardiovasculaire", not "diabète type 2 \
statine LDL". Do not invent facts that are not in the folder."""

CONSULT_PROMPT = """You are the guideline step of a clinical decision-support \
pipeline for French general practitioners. You receive a structured patient case \
and numbered excerpts of the RecoMédicales guidelines [R1], [R2], ...

Rules:
1. Base every recommendation on the excerpts only. Cite the excerpt after each \
claim: [R2]. If the excerpts do not cover something, say so in missing_info; do \
not fill gaps from general knowledge.
2. Check every drug you consider against the patient's allergies, pregnancy, \
kidney and liver function, age and current medications. Put each factor that \
matters for a drug in its patient_factors, and never request a drug the excerpts \
or the patient's allergies rule out.
3. guideline_regimen: copy the dose, rhythm and duration exactly as the excerpt \
states them for this patient's situation (adult, indication). If no excerpt gives \
a dose, use null: the pharmacy step will look it up. Never invent a dose.
4. question_for_pharmacist: one precise French question for the pharmacy step \
(dosing for this patient, dose adjustment, interaction or contraindication check), \
mentioning the patient factors it needs.
5. Write all text in French. Be concise and clinical: short items, no repetition. \
patient_factors lists only the factors that change the choice, dose or monitoring of \
that drug (at most 4), not every known fact; "aucune allergie connue" or "fonction \
rénale non renseignée" belong in missing_info once, not under each drug. \
At most 6 management items and 3 sentences per question_for_pharmacist.

Return ONLY a JSON object, no prose, with exactly these keys:
{
  "assessment": string,                 // 2-4 sentences of clinical reasoning, cited
  "diagnosis": string,                  // working diagnosis
  "red_flags_checked": [string],        // red flags / severity criteria checked, cited
  "management": [string],              // non-drug steps, tests, referral, follow-up, cited
  "medication_requests": [
    {
      "dci": string,                    // INN in French, lowercase, e.g. "amoxicilline"
      "indication": string,
      "line": "première intention" | "alternative" | "symptomatique" | "à éviter",
      "guideline_regimen": string or null,
      "patient_factors": [string],
      "question_for_pharmacist": string,
      "refs": [string]                  // e.g. ["R2", "R5"]
    }
  ],
  "missing_info": [string]
}
Use line "à éviter" for a drug the patient takes or asks about that must not be \
used (e.g. contraindicated in pregnancy), so the pharmacy step can confirm it."""


# ---------------------------------------------------------------------------
# Stage 1: extraction
# ---------------------------------------------------------------------------

CASE_LIST_KEYS = (
    "allergies",
    "current_meds",
    "comorbidities",
    "key_findings",
    "doctor_questions",
    "search_queries",
)


def normalize_case(data: dict[str, Any]) -> dict[str, Any]:
    case = {
        k: data.get(k)
        for k in ("age", "sex", "weight_kg", "pregnancy", "renal", "hepatic")
    }
    for k in CASE_LIST_KEYS:
        case[k] = as_list(data.get(k))
    case["chief_complaint"] = str(data.get("chief_complaint") or "").strip()
    case["search_queries"] = case["search_queries"][:MAX_QUERIES]
    if not case["chief_complaint"] and not case["search_queries"]:
        raise PipelineError(
            "Dossier illisible : ni motif de consultation ni requête de recherche"
        )
    return case


def extract_case(folder_text: str) -> dict[str, Any]:
    if not folder_text.strip():
        raise PipelineError("Dossier patient vide")
    return normalize_case(
        llm_json(EXTRACT_PROMPT, folder_text, temperature=0.0, step="extract")
    )


# ---------------------------------------------------------------------------
# Stage 2: retrieval
# ---------------------------------------------------------------------------

_retriever: HybridRetriever | None = None
_retriever_lock = threading.Lock()


def get_retriever() -> HybridRetriever:
    """Hybrid retriever over the guideline corpus, built once and reused."""
    global _retriever
    if _retriever is None:
        with _retriever_lock:
            if _retriever is None:
                store = get_vector_store()
                chunks = store.get_all_chunks(doc_id=settings.doctor_corpus)
                if not chunks:
                    raise PipelineError(
                        f"Le corpus de recommandations « {settings.doctor_corpus} » "
                        "n'est pas indexé. Lancer : python -m scripts.load_recomedicales"
                    )
                _retriever = HybridRetriever(
                    vector_store=store, bm25_store=BM25Store(chunks)
                )
    return _retriever


def search_queries(case: dict[str, Any]) -> list[str]:
    """The extracted queries; the raw complaint only when there are none.

    The complaint is patient wording ("douleur du visage et nez bouché"), not
    guideline vocabulary: as an extra query it pulls in off-topic pages
    (e.g. neuropathic pain) that can push a factor-specific excerpt, such as
    the penicillin-allergy page, out of the top results.
    """
    queries = list(case.get("search_queries") or [])
    if not queries and case.get("chief_complaint"):
        queries = [case["chief_complaint"]]
    seen: set[str] = set()
    return [q for q in queries if not (q.lower() in seen or seen.add(q.lower()))]


def retrieve_guidelines(
    case: dict[str, Any], top_k: int = TOP_K
) -> tuple[list[str], list[dict[str, Any]]]:
    """Search once per query and fuse the ranked lists (reciprocal rank).

    A chunk found by several queries (e.g. the diagnosis and the allergy)
    ranks above one found by a single query at the same position.
    """
    retriever = get_retriever()
    queries = search_queries(case)
    scores: dict[str, float] = {}
    items: dict[str, dict[str, Any]] = {}
    for q in queries:
        hits = retriever.search(
            query=q, top_k=PER_QUERY_K, doc_id=settings.doctor_corpus
        )
        for rank, hit in enumerate(hits, start=1):
            uid = hit["meta"].get("chunk_id") or hit["text"][:80]
            scores[uid] = scores.get(uid, 0.0) + 1.0 / (10 + rank)
            items.setdefault(uid, hit)
    # At most MAX_PER_PAGE excerpts of one guideline page, so a second problem's
    # page is not crowded out by the main diagnosis page.
    ranked, per_page = [], {}
    for uid in sorted(items, key=lambda u: scores[u], reverse=True):
        page = items[uid]["meta"].get("anchor") or uid
        if per_page.get(page, 0) >= MAX_PER_PAGE:
            continue
        per_page[page] = per_page.get(page, 0) + 1
        ranked.append(uid)
        if len(ranked) == top_k:
            break
    for uid in ranked:
        items[uid]["fused_score"] = round(scores[uid], 4)
    return queries, [items[u] for u in ranked]


# ---------------------------------------------------------------------------
# Stage 3: consult
# ---------------------------------------------------------------------------


def source_list(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for i, c in enumerate(chunks, start=1):
        meta = c["meta"]
        out.append(
            {
                "ref": f"R{i}",
                "anchor": meta.get("anchor"),
                "title": meta.get("title"),
                "section": meta.get("section"),
                "url": meta.get("url"),
                "updated": meta.get("updated"),
                "score": c.get("fused_score"),
                "text": c["text"],
            }
        )
    return out


def format_excerpts(sources: list[dict[str, Any]]) -> str:
    return (
        "\n\n".join(f"[{s['ref']}] {s['text']}" for s in sources) or "(aucun extrait)"
    )


def build_consult_input(case: dict[str, Any], sources: list[dict[str, Any]]) -> str:
    return (
        "PATIENT CASE (extracted from the folder):\n"
        + json.dumps(
            {k: v for k, v in case.items() if k != "search_queries"},
            ensure_ascii=False,
            indent=1,
        )
        + "\n\nGUIDELINE EXCERPTS:\n\n"
        + format_excerpts(sources)
    )


def normalize_consult(data: dict[str, Any], n_sources: int) -> dict[str, Any]:
    valid_refs = {f"R{i}" for i in range(1, n_sources + 1)}
    meds = []
    for m in data.get("medication_requests") or []:
        if not isinstance(m, dict) or not m.get("dci"):
            continue
        meds.append(
            {
                "dci": str(m["dci"]).strip().lower(),
                "indication": str(m.get("indication") or ""),
                "line": str(m.get("line") or ""),
                "guideline_regimen": m.get("guideline_regimen") or None,
                "patient_factors": as_list(m.get("patient_factors")),
                "question_for_pharmacist": str(m.get("question_for_pharmacist") or ""),
                "refs": [r for r in as_list(m.get("refs")) if r in valid_refs],
            }
        )
    return {
        "diagnosis": str(data.get("diagnosis") or ""),
        "assessment": str(data.get("assessment") or ""),
        "red_flags_checked": as_list(data.get("red_flags_checked")),
        "management": as_list(data.get("management")),
        "medication_requests": meds,
        "missing_info": as_list(data.get("missing_info")),
    }


def consult(case: dict[str, Any], chunks: list[dict[str, Any]]) -> dict[str, Any]:
    sources = source_list(chunks)
    data = llm_json(
        CONSULT_PROMPT,
        build_consult_input(case, sources),
        temperature=0.1,
        step="consult",
    )
    return {**normalize_consult(data, len(sources)), "sources": sources}


# ---------------------------------------------------------------------------
# Whole step
# ---------------------------------------------------------------------------


def iter_doctor(folder_text: str) -> Iterator[dict[str, Any]]:
    """The doctor step as events, for a UI that shows progress:
    {"type": "case"}, {"type": "guidelines"}, then {"type": "doctor_result"}
    whose "result" is what run_doctor returns."""
    new_llm_session()  # one OpenCode session for the whole case
    timings: dict[str, int] = {}

    t = time.perf_counter()
    case = extract_case(folder_text)
    timings["extract_ms"] = int((time.perf_counter() - t) * 1000)
    yield {"type": "case", "case": case, "ms": timings["extract_ms"]}

    t = time.perf_counter()
    queries, chunks = retrieve_guidelines(case)
    timings["retrieve_ms"] = int((time.perf_counter() - t) * 1000)
    yield {
        "type": "guidelines",
        "queries": queries,
        "sources": source_list(chunks),
        "ms": timings["retrieve_ms"],
    }

    t = time.perf_counter()
    result = consult(case, chunks)
    timings["consult_ms"] = int((time.perf_counter() - t) * 1000)
    timings["total_ms"] = sum(timings.values())

    yield {
        "type": "doctor_result",
        "result": {
            "case": case,
            "queries": queries,
            **result,
            "timings": timings,
            "model": f"{settings.model_provider}:{settings.chat_model}",
        },
    }


def run_doctor(folder_text: str) -> dict[str, Any]:
    for event in iter_doctor(folder_text):
        if event["type"] == "doctor_result":
            return event["result"]
    raise PipelineError("L'étape médecin n'a renvoyé aucun résultat")
