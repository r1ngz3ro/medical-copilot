"""Pharmacy step: answer the doctor's medication requests from the pharmacy corpora.

Each medication request from the doctor step (core/doctor/consult.py) becomes
one question here. The pharmacist searches the same corpora as the
GenericAssist chat (ASSISTANT_CORPUS: dosing sheets [P<n>] and BDPM generic
groups [G<n>]), checks the patient's factors against the records, and returns
a structured answer. Requests are answered in parallel.

ask_pharmacist(request, case)      one drug -> structured answer
ask_pharmacist_all(requests, case) all drugs, in parallel, in request order
"""

from __future__ import annotations

import contextvars
import json
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from core.config import settings
from core.assistant.chat import get_retriever, source_summary
from core.llm_json import as_list, llm_json
from core.pharmacy.rcp_store import find_rcp, rcp_records

TOP_K = 6
MAX_WORKERS = 4

COVERAGE = ("rcp", "fiche", "groupe_generique_seul", "aucune")
DOSING_COVERAGE = ("rcp", "fiche")  # a dose may be given only from these
VERDICTS = ("compatible", "adapter", "contre-indiqué", "données insuffisantes")

PATIENT_KEYS = (
    "age",
    "sex",
    "weight_kg",
    "pregnancy",
    "renal",
    "hepatic",
    "allergies",
    "current_meds",
    "comorbidities",
)

PHARMACIST_PROMPT = """You are the pharmacy step of a clinical decision-support \
pipeline for French general practitioners. The doctor step sends you one \
medication request (drug, indication, regimen proposed by the guideline, patient \
factors, question) and the patient profile. You answer from the pharmacy records \
retrieved for it:
- RCP sections, cited [M<n>]: the official French product information (résumé des \
caractéristiques du produit, from the ANSM, or the EMA for EU-authorised drugs) \
of one reference medicine of the \
substance: 4.1 indications, 4.2 posology (including kidney, liver, elderly), \
4.3 contraindications, 4.4 warnings, 4.5 interactions, 4.6 pregnancy and \
breastfeeding, 4.7 driving. Long sections are cut down to the passages that \
concern this patient;
- dosing sheets "Fiche posologie", cited [P<n>] (demo data, only when no RCP \
was found): usual adult dose, adjustments, contraindications;
- BDPM generic groups, cited [G<n>]: princeps (reference brand) and generics of a \
substance and strength.

Rules:
1. Use only the records. Cite them [M12], [P3], [G914]. Never fill gaps from \
general knowledge, even for well-known drugs.
2. coverage: "rcp" if RCP sections of this exact substance are in the records; \
else "fiche" if a dosing sheet covers this exact substance; \
"groupe_generique_seul" if only generic groups mention it; "aucune" otherwise. \
A record for another substance or combination (e.g. amoxicilline-acide \
clavulanique vs amoxicilline) counts only if it is the requested drug.
3. If coverage is neither "rcp" nor "fiche": dosing is null and verdict is \
"données insuffisantes" unless a record clearly contraindicates the drug. Say \
plainly that the pharmacy data has no dosing for this drug.
4. Otherwise give the dose for THIS patient and THIS indication: dose in mg (or \
the unit of the RCP), interval, daily maximum, duration when stated. The RCP is \
that of one brand and strength: express doses in substance amounts, not in \
tablets of that brand. Check each patient factor against the records: kidney \
function, liver, age, weight, pregnancy, allergies, and EVERY current medicine \
against the interactions section 4.5 (and the contraindications 4.3). Apply the \
adjustment the records give, or say the records do not address that factor. \
Compare with the guideline regimen sent by the doctor and report any difference \
in regimen_check.
5. verdict: "compatible" (usual dose fits), "adapter" (dose, timing or \
monitoring must change for this patient), "contre-indiqué" (a record rules it \
out for this patient, including a "contre-indiqué" or "déconseillé" association \
with a current medicine — say which), "données insuffisantes".
6. generics: from the [G] records only, one short line (princeps brand, number of \
generics, strength); null if none matches the drug.
7. Write in French, concise.

Return ONLY a JSON object, no prose, with exactly these keys:
{
  "coverage": "rcp" | "fiche" | "groupe_generique_seul" | "aucune",
  "verdict": "compatible" | "adapter" | "contre-indiqué" | "données insuffisantes",
  "dosing": string or null,            // dose for this patient, cited
  "regimen_check": string or null,     // agreement/difference with the guideline regimen
  "adjustments": [string],             // patient-specific adjustments, cited
  "cautions": [string],                // contraindications, interactions, monitoring, cited
  "unaddressed_factors": [string],     // patient factors the records do not cover
  "generics": string or null,
  "answer": string                     // 2-4 sentences answering the doctor's question, cited
}"""


def patient_profile(case: dict[str, Any]) -> dict[str, Any]:
    return {k: case.get(k) for k in PATIENT_KEYS if case.get(k) not in (None, [], "")}


def pharmacy_query(request: dict[str, Any]) -> str:
    """Search text: the drug name dominates so its sheet and groups come first."""
    return (
        f"{request['dci']} posologie adulte {request.get('indication') or ''}".strip()
    )


def build_pharmacist_input(
    request: dict[str, Any], case: dict[str, Any], records: list[dict[str, Any]]
) -> str:
    req = {
        k: request.get(k)
        for k in (
            "dci",
            "indication",
            "line",
            "guideline_regimen",
            "patient_factors",
            "question_for_pharmacist",
        )
    }
    text = "\n\n".join(r["text"] for r in records) or "(aucun enregistrement)"
    return (
        "MEDICATION REQUEST FROM THE DOCTOR STEP:\n"
        + json.dumps(req, ensure_ascii=False, indent=1)
        + "\n\nPATIENT PROFILE:\n"
        + json.dumps(patient_profile(case), ensure_ascii=False, indent=1)
        + "\n\nPHARMACY RECORDS:\n\n"
        + text
    )


def _choice(value: Any, allowed: tuple[str, ...], default: str) -> str:
    value = str(value or "").strip()
    return value if value in allowed else default


def normalize_answer(data: dict[str, Any]) -> dict[str, Any]:
    coverage = _choice(data.get("coverage"), COVERAGE, "aucune")
    verdict = _choice(data.get("verdict"), VERDICTS, "données insuffisantes")
    dosing = data.get("dosing") or None
    if coverage not in DOSING_COVERAGE:
        # Rule 3, enforced: no dose without an RCP or a dosing sheet behind it.
        dosing = None
        if verdict in ("compatible", "adapter"):
            verdict = "données insuffisantes"
    return {
        "coverage": coverage,
        "verdict": verdict,
        "dosing": dosing,
        "regimen_check": data.get("regimen_check") or None,
        "adjustments": as_list(data.get("adjustments")),
        "cautions": as_list(data.get("cautions")),
        "unaddressed_factors": as_list(data.get("unaddressed_factors")),
        "generics": data.get("generics") or None,
        "answer": str(data.get("answer") or ""),
    }


def pharmacy_records(
    request: dict[str, Any], case: dict[str, Any]
) -> list[dict[str, Any]]:
    """The RCP of the drug when the dataset has it, plus the searched records:
    generic groups, and the demo dosing sheets only when there is no RCP."""
    hits = get_retriever().search(
        query=pharmacy_query(request),
        top_k=TOP_K,
        doc_id=list(settings.assistant_corpora),
    )
    entry = find_rcp(request["dci"])
    if entry is None:
        return hits
    sheets_dropped = [h for h in hits if h["meta"].get("category") != "posologie"]
    return rcp_records(entry, request, case) + sheets_dropped


def source_record(record: dict[str, Any]) -> dict[str, Any]:
    """What the UI shows for one record (RCP section, sheet or generic group)."""
    meta = record["meta"]
    if meta.get("category") == "rcp":
        return {
            "kind": "rcp",
            "ref": meta["ref"],
            "label": meta["title"],
            "url": meta.get("url"),
            "updated": meta.get("updated"),
            "origin": meta.get("origin", "ANSM"),
            "text": record["text"],
        }
    return source_summary(record)


def ask_pharmacist(request: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    """Answer one medication request. Errors become an answer, not an exception,
    so one failing drug does not lose the others."""
    base = {"dci": request["dci"], "question": request.get("question_for_pharmacist")}
    try:
        records = pharmacy_records(request, case)
        data = llm_json(
            PHARMACIST_PROMPT,
            build_pharmacist_input(request, case, records),
            temperature=0.1,
            step="pharmacy",
        )
        return {
            **base,
            **normalize_answer(data),
            "sources": [source_record(r) for r in records],
        }
    except Exception as e:  # noqa: BLE001 - reported per drug
        return {
            **base,
            **normalize_answer({}),
            "answer": f"Étape pharmacie indisponible : {e}",
            "error": str(e),
            "sources": [],
        }


def iter_pharmacist(
    requests: list[dict[str, Any]], case: dict[str, Any]
) -> Iterator[tuple[int, dict[str, Any]]]:
    """Answer every request in parallel; yield (request index, answer) as each
    one finishes.

    Each worker runs in a copy of the caller's context so all calls share the
    caller's LLM session (OpenCode x-opencode-session).
    """
    if not requests:
        return
    ctx = contextvars.copy_context()
    with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(requests))) as pool:
        futures = {
            pool.submit(ctx.copy().run, ask_pharmacist, r, case): i
            for i, r in enumerate(requests)
        }
        for f in as_completed(futures):
            yield futures[f], f.result()


def ask_pharmacist_all(
    requests: list[dict[str, Any]], case: dict[str, Any]
) -> list[dict[str, Any]]:
    """Every answer, in request order."""
    out: list[dict[str, Any] | None] = [None] * len(requests)
    for i, answer in iter_pharmacist(requests, case):
        out[i] = answer
    return [a for a in out if a is not None]
