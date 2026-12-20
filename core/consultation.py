"""Full workflow: patient folder -> doctor step -> pharmacy step -> final answer.

    run_consultation(folder_text)
      1. doctor     core.doctor.consult.run_doctor: case, guideline excerpts [R<n>],
                    diagnosis, management, medication_requests
      2. pharmacy   core.pharmacy.pharmacist.ask_pharmacist_all: one answer per
                    medication request, from dosing sheets [P<n>] / generic groups [G<n>]
      3. final      one LLM call that merges both into the answer for the doctor
                    (Markdown, French), citing [R], [P] and [G]

The final step only reconciles what the two steps found: it may not add a drug,
a dose or a fact that neither step produced.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from typing import Any

from core.config import settings
from core.doctor.consult import iter_doctor
from core.errors import PipelineError
from core.llm import (
    chat_extra_kwargs,
    get_chat_client,
    record_usage,
    start_usage,
    usage_summary,
)
from core.pharmacy.pharmacist import iter_pharmacist, patient_profile

FINAL_PROMPT = """You write the final answer of a clinical decision-support \
pipeline for a French general practitioner. Two steps ran before you:
- the DOCTOR step read the patient folder and the RecoMédicales guidelines \
(excerpts [R<n>]) and proposed a diagnosis, management and medications;
- the PHARMACY step checked each medication against the official French product \
information (RCP sections [M<n>]), demo dosing sheets [P<n>] when no RCP exists, \
and BDPM generic groups [G<n>].

Merge them into one answer for the doctor. Rules:
1. Use only what the two steps report. Do not add a drug, dose, test or fact that \
neither step produced. Keep their citations ([R2], [M12], [P3], [G914]) next to \
each fact.
2. "Traitement proposé" lists ONLY drugs from the doctor's medication_requests. A \
drug the pharmacy step merely mentions (an alternative, a gastroprotection, a \
replacement for a contraindicated drug) is never prescribed: write it under "Points \
de vigilance" as "suggestion de la pharmacie, à décider par le médecin", with its \
citation and without a dose.
3. Doses: use the pharmacy dosing when its coverage is "rcp" or "fiche"; otherwise the \
guideline regimen [R] if the doctor step has one, and say the pharmacy data has no \
dosing for it; if neither has a dose, write "posologie non disponible dans les \
données — vérifier le RCP". Never invent a dose.
4. If the pharmacy verdict is "contre-indiqué", or the doctor marked the drug \
"à éviter", put it under "À éviter" with the reason, never in the prescription.
5. When the guideline regimen and the pharmacy dosing disagree, say so explicitly \
in the prescription line and in the vigilance points; do not silently pick one.
6. Write in French, Markdown, concise, with exactly these sections:
## Synthèse
(2-3 sentences: patient, working diagnosis, key decision)
## Prise en charge
(bullets: non-drug management, tests, follow-up)
## Traitement proposé
(one bullet per drug: **DCI** — dose, rhythm, duration — indication — citations; \
then the princeps/generics line if the pharmacy found one)
## À éviter
(only if any; drug — reason — citation)
## Points de vigilance
(patient-specific adjustments, interactions, monitoring, disagreements between steps)
## Données manquantes
(missing patient information and drugs without pharmacy data)
End with one line: "Aide à la décision — à valider par le médecin prescripteur."
"""


def build_final_input(
    case: dict[str, Any], doctor: dict[str, Any], pharmacy: list[dict[str, Any]]
) -> str:
    doctor_part = {
        "diagnosis": doctor["diagnosis"],
        "assessment": doctor["assessment"],
        "red_flags_checked": doctor["red_flags_checked"],
        "management": doctor["management"],
        "medication_requests": [
            {
                k: m[k]
                for k in (
                    "dci",
                    "indication",
                    "line",
                    "guideline_regimen",
                    "patient_factors",
                    "refs",
                )
            }
            for m in doctor["medication_requests"]
        ],
        "missing_info": doctor["missing_info"],
    }
    pharmacy_part = [
        {k: v for k, v in p.items() if k not in ("sources", "error")} for p in pharmacy
    ]
    return (
        "PATIENT PROFILE:\n"
        + json.dumps(
            {**patient_profile(case), "chief_complaint": case.get("chief_complaint")},
            ensure_ascii=False,
            indent=1,
        )
        + "\n\nDOCTOR STEP:\n"
        + json.dumps(doctor_part, ensure_ascii=False, indent=1)
        + "\n\nPHARMACY STEP (one answer per medication):\n"
        + json.dumps(pharmacy_part, ensure_ascii=False, indent=1)
    )


def write_final(
    case: dict[str, Any], doctor: dict[str, Any], pharmacy: list[dict[str, Any]]
) -> str:
    resp = get_chat_client().chat.completions.create(
        model=settings.chat_model,
        messages=[
            {"role": "system", "content": FINAL_PROMPT},
            {"role": "user", "content": build_final_input(case, doctor, pharmacy)},
        ],
        temperature=0.1,
        **chat_extra_kwargs(settings),
    )
    record_usage("final", resp)
    text = (resp.choices[0].message.content or "").strip()
    if not text:
        raise PipelineError("La synthèse finale est vide")
    return text


def all_sources(
    doctor: dict[str, Any], pharmacy: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Every cited record once: guideline excerpts [R], then pharmacy records [P]/[G]."""
    out = [{"kind": "guideline", **s} for s in doctor["sources"]]
    seen = {s["ref"] for s in out}
    for p in pharmacy:
        for s in p.get("sources", []):
            if s.get("ref") and s["ref"] not in seen:
                seen.add(s["ref"])
                out.append(s)
    return out


class Cancelled(Exception):
    """The client went away; stop before the next LLM call."""


def iter_consultation(
    folder_text: str, cancel: threading.Event | None = None
) -> Iterator[dict[str, Any]]:
    """The whole workflow as events, in this order:

    {"type": "stage", "stage": ...}   a step starts (extract, retrieve, consult,
                                      pharmacy, final)
    {"type": "case"}                  the structured patient case
    {"type": "guidelines"}            search queries and excerpts [R<n>]
    {"type": "doctor"}                diagnosis, management, medication requests
    {"type": "pharmacy"}              one answer, with its request "index"
                                      (in completion order)
    {"type": "final"}                 the Markdown answer
    {"type": "done"}                  everything run_consultation returns

    If `cancel` is set, stops with Cancelled before the next step.
    """

    def check() -> None:
        if cancel is not None and cancel.is_set():
            raise Cancelled()

    start = time.perf_counter()
    usage = start_usage()

    yield {"type": "stage", "stage": "extract"}
    doctor: dict[str, Any] = {}
    for event in iter_doctor(folder_text):  # opens the LLM session for the case
        if event["type"] == "doctor_result":
            doctor = event["result"]
            break
        yield event
        check()
        yield {
            "type": "stage",
            "stage": "retrieve" if event["type"] == "case" else "consult",
        }
    case = doctor["case"]
    requests = doctor["medication_requests"]
    yield {
        "type": "doctor",
        "doctor": {
            k: v
            for k, v in doctor.items()
            if k not in ("case", "timings", "sources", "queries")
        },
        "ms": doctor["timings"]["consult_ms"],
    }
    check()

    yield {"type": "stage", "stage": "pharmacy", "count": len(requests)}
    t = time.perf_counter()
    pharmacy: list[dict[str, Any] | None] = [None] * len(requests)
    for i, answer in iter_pharmacist(requests, case):
        pharmacy[i] = answer
        yield {"type": "pharmacy", "index": i, "answer": answer}
    answers = [a for a in pharmacy if a is not None]
    pharmacy_ms = int((time.perf_counter() - t) * 1000)
    check()

    yield {"type": "stage", "stage": "final"}
    t = time.perf_counter()
    final = write_final(case, doctor, answers)
    final_ms = int((time.perf_counter() - t) * 1000)
    yield {"type": "final", "text": final, "ms": final_ms}

    timings = {
        **{k: v for k, v in doctor["timings"].items() if k != "total_ms"},
        "pharmacy_ms": pharmacy_ms,
        "final_ms": final_ms,
        "total_ms": int((time.perf_counter() - start) * 1000),
    }
    yield {
        "type": "done",
        "result": {
            "case": case,
            "doctor": {k: v for k, v in doctor.items() if k not in ("case", "timings")},
            "pharmacy": answers,
            "final": final,
            "sources": all_sources(doctor, answers),
            "timings": timings,
            "usage": {**usage_summary(usage), "per_call": usage},
            "model": doctor["model"],
            "reasoning_effort": settings.chat_reasoning_effort,
        },
    }


def run_consultation(folder_text: str) -> dict[str, Any]:
    for event in iter_consultation(folder_text):
        if event["type"] == "done":
            return event["result"]
    raise PipelineError("La consultation n'a renvoyé aucun résultat")
