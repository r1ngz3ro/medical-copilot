"""Tests for the pharmacy step, the final step and the /consultation route.
No LLM, embedding or Chroma calls."""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

import core.consultation as consultation
import core.pharmacy.pharmacist as pharmacist
from core.errors import PipelineError
from core.llm import _session_id, new_llm_session

CASE = {
    "age": 72,
    "sex": "M",
    "weight_kg": 78,
    "pregnancy": None,
    "renal": "DFG 38",
    "hepatic": None,
    "allergies": [],
    "current_meds": ["ramipril 5 mg"],
    "comorbidities": ["HTA"],
    "chief_complaint": "pneumonie",
    "search_queries": ["pac"],
}
REQUEST = {
    "dci": "amoxicilline",
    "indication": "PAC",
    "line": "première intention",
    "guideline_regimen": "1 g x 3/j 7 jours",
    "patient_factors": ["DFG 38"],
    "question_for_pharmacist": "Adaptation rénale ?",
    "refs": ["R1"],
}
SHEET = {
    "text": "Fiche posologie P3 — Amoxicilline\nDFG 10-30 : ...",
    "meta": {"category": "posologie", "ref": "P3", "title": "Amoxicilline"},
}
GROUP = {
    "text": "Groupe générique n°159\nLibellé : AMOXICILLINE 1 g - CLAMOXYL",
    "meta": {"group_id": 159, "title": "AMOXICILLINE 1 g - CLAMOXYL", "n_princeps": 1},
}


def _reply(content: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


class TestNormalize:
    def test_no_dose_without_sheet(self):
        a = pharmacist.normalize_answer(
            {"coverage": "aucune", "verdict": "compatible", "dosing": "1 g x 2"}
        )
        assert a["dosing"] is None and a["verdict"] == "données insuffisantes"

    def test_contraindication_survives_missing_sheet(self):
        a = pharmacist.normalize_answer(
            {"coverage": "groupe_generique_seul", "verdict": "contre-indiqué"}
        )
        assert a["verdict"] == "contre-indiqué"

    def test_unknown_values_fall_back(self):
        a = pharmacist.normalize_answer({"coverage": "yes", "verdict": "ok"})
        assert (a["coverage"], a["verdict"]) == ("aucune", "données insuffisantes")
        assert a["cautions"] == [] and a["answer"] == ""

    def test_sheet_dose_kept(self):
        a = pharmacist.normalize_answer(
            {"coverage": "fiche", "verdict": "adapter", "dosing": "1 g x 2 [P3]"}
        )
        assert a["dosing"] == "1 g x 2 [P3]" and a["verdict"] == "adapter"


class TestPharmacist:
    @pytest.fixture
    def wired(self, monkeypatch):
        retriever = MagicMock()
        retriever.search.return_value = [SHEET, GROUP]
        monkeypatch.setattr(pharmacist, "get_retriever", lambda: retriever)
        monkeypatch.setattr(pharmacist, "find_rcp", lambda dci: None)  # sheet path
        client = MagicMock()
        client.chat.completions.create.return_value = _reply(
            json.dumps(
                {
                    "coverage": "fiche",
                    "verdict": "adapter",
                    "dosing": "1 g x 2/j [P3]",
                    "generics": "CLAMOXYL [G159]",
                    "answer": "Réduire la dose [P3].",
                }
            )
        )
        monkeypatch.setattr("core.llm_json.get_chat_client", lambda: client)
        return retriever, client

    def test_query_and_prompt(self, wired):
        retriever, client = wired
        a = pharmacist.ask_pharmacist(REQUEST, CASE)
        assert retriever.search.call_args.kwargs["query"].startswith("amoxicilline")
        user = client.chat.completions.create.call_args.kwargs["messages"][1]["content"]
        assert "Fiche posologie P3" in user and "DFG 38" in user and "ramipril" in user
        assert "search_queries" not in user  # profile only, no pipeline internals
        assert a["dci"] == "amoxicilline" and a["question"] == "Adaptation rénale ?"
        assert a["verdict"] == "adapter"
        assert [s["ref"] for s in a["sources"]] == ["P3", "G159"]

    def test_error_becomes_an_answer(self, monkeypatch):
        def boom():
            raise RuntimeError("corpus not indexed")

        monkeypatch.setattr(pharmacist, "get_retriever", boom)
        a = pharmacist.ask_pharmacist(REQUEST, CASE)
        assert a["error"] == "corpus not indexed"
        assert a["verdict"] == "données insuffisantes" and a["dosing"] is None

    def test_parallel_keeps_order_and_session(self, monkeypatch):
        seen = []
        lock = threading.Lock()

        def fake(request, case):
            with lock:
                seen.append(_session_id.get())
            return {"dci": request["dci"]}

        monkeypatch.setattr(pharmacist, "ask_pharmacist", fake)
        sid = new_llm_session()
        reqs = [{**REQUEST, "dci": d} for d in ("a", "b", "c", "d", "e")]
        out = pharmacist.ask_pharmacist_all(reqs, CASE)
        assert [x["dci"] for x in out] == ["a", "b", "c", "d", "e"]
        assert seen == [sid] * 5
        assert pharmacist.ask_pharmacist_all([], CASE) == []


DOCTOR = {
    "case": CASE,
    "queries": ["pac"],
    "diagnosis": "PAC",
    "assessment": "… [R1]",
    "red_flags_checked": [],
    "management": ["Réévaluation à 72 h [R1]"],
    "medication_requests": [REQUEST],
    "missing_info": [],
    "sources": [{"ref": "R1", "anchor": "reco-pac", "text": "…"}],
    "timings": {"extract_ms": 1, "retrieve_ms": 2, "consult_ms": 3, "total_ms": 6},
    "model": "test:model",
}
PHARMACY = [
    {
        "dci": "amoxicilline",
        "question": "Adaptation rénale ?",
        "coverage": "fiche",
        "verdict": "adapter",
        "dosing": "1 g x 2/j [P3]",
        "answer": "…",
        "sources": [
            {"kind": "sheet", "ref": "P3"},
            {"kind": "group", "ref": "G159"},
            {"kind": "sheet", "ref": "P3"},
        ],
    }
]


class TestConsultation:
    def test_final_input_has_both_steps_without_internals(self):
        text = consultation.build_final_input(CASE, DOCTOR, PHARMACY)
        assert "1 g x 3/j 7 jours" in text  # guideline regimen
        assert "1 g x 2/j [P3]" in text  # pharmacy dose
        assert "DFG 38" in text
        assert '"sources"' not in text and "question_for_pharmacist" not in text

    def test_sources_merged_once(self):
        refs = [s["ref"] for s in consultation.all_sources(DOCTOR, PHARMACY)]
        assert refs == ["R1", "P3", "G159"]

    def _fake_pipeline(self, monkeypatch, calls):
        def fake_doctor(text):
            yield {"type": "case", "case": CASE, "ms": 1}
            yield {"type": "guidelines", "queries": ["pac"], "sources": [], "ms": 1}
            yield {"type": "doctor_result", "result": DOCTOR}

        def fake_pharmacy(requests, case):
            calls["requests"] = requests
            yield from enumerate(PHARMACY)

        monkeypatch.setattr(consultation, "iter_doctor", fake_doctor)
        monkeypatch.setattr(consultation, "iter_pharmacist", fake_pharmacy)
        client = MagicMock()
        client.chat.completions.create.return_value = _reply("## Synthèse\n…")
        monkeypatch.setattr(consultation, "get_chat_client", lambda: client)

    def test_run_consultation_chains(self, monkeypatch):
        calls = {}
        self._fake_pipeline(monkeypatch, calls)
        r = consultation.run_consultation("dossier")
        assert calls["requests"] == [REQUEST]
        assert r["final"].startswith("## Synthèse")
        assert r["doctor"]["diagnosis"] == "PAC" and "case" not in r["doctor"]
        assert {"pharmacy_ms", "final_ms", "total_ms", "consult_ms"} <= set(
            r["timings"]
        )

    def test_events_in_order(self, monkeypatch):
        self._fake_pipeline(monkeypatch, {})
        events = list(consultation.iter_consultation("dossier"))
        kinds = [
            e["type"] + (f":{e['stage']}" if e["type"] == "stage" else "")
            for e in events
        ]
        assert kinds == [
            "stage:extract",
            "case",
            "stage:retrieve",
            "guidelines",
            "stage:consult",
            "doctor",
            "stage:pharmacy",
            "pharmacy",
            "stage:final",
            "final",
            "done",
        ]
        assert "sources" not in events[5]["doctor"]
        assert events[6]["count"] == 1 and events[7]["index"] == 0

    def test_cancel_stops_before_next_step(self, monkeypatch):
        self._fake_pipeline(monkeypatch, {})
        cancel = threading.Event()
        cancel.set()
        gen = consultation.iter_consultation("dossier", cancel)
        assert next(gen)["stage"] == "extract" and next(gen)["type"] == "case"
        with pytest.raises(consultation.Cancelled):
            next(gen)

    def test_empty_final_is_an_error(self, monkeypatch):
        client = MagicMock()
        client.chat.completions.create.return_value = _reply("  ")
        monkeypatch.setattr(consultation, "get_chat_client", lambda: client)
        with pytest.raises(PipelineError):
            consultation.write_final(CASE, DOCTOR, PHARMACY)


class TestRoute:
    @pytest.fixture
    def client(self):
        from apps.api.main import app

        return TestClient(app)

    def test_ok(self, client, monkeypatch):
        import apps.api.routers.consultation as route

        monkeypatch.setattr(route, "run_consultation", lambda f: {"final": f[:5]})
        r = client.post(
            "/consultation", json={"folder": "Patient fictif de 20 ans ..."}
        )
        assert r.status_code == 200 and r.json() == {"final": "Patie"}

    def test_too_short(self, client):
        assert client.post("/consultation", json={"folder": "x"}).status_code == 422

    def test_corpus_missing_is_503(self, client, monkeypatch):
        import apps.api.routers.consultation as route

        def boom(f):
            raise PipelineError("not indexed")

        monkeypatch.setattr(route, "run_consultation", boom)
        r = client.post(
            "/consultation", json={"folder": "Patient fictif de 20 ans ..."}
        )
        assert r.status_code == 503 and r.json()["detail"] == "not indexed"

    def test_stream_ndjson(self, client, monkeypatch):
        import apps.api.routers.consultation as route

        def fake(folder, cancel):
            yield {"type": "stage", "stage": "extract"}
            yield {"type": "done", "result": {"final": "ok"}}

        monkeypatch.setattr(route, "iter_consultation", fake)
        r = client.post(
            "/consultation/stream", json={"folder": "Patient fictif de 20 ans ..."}
        )
        lines = [json.loads(x) for x in r.text.splitlines() if x]
        assert r.status_code == 200
        assert [e["type"] for e in lines] == ["stage", "done"]

    def test_stream_error_event(self, client, monkeypatch):
        import apps.api.routers.consultation as route

        def fake(folder, cancel):
            yield {"type": "stage", "stage": "extract"}
            raise PipelineError("not indexed")

        monkeypatch.setattr(route, "iter_consultation", fake)
        r = client.post(
            "/consultation/stream", json={"folder": "Patient fictif de 20 ans ..."}
        )
        lines = [json.loads(x) for x in r.text.splitlines() if x]
        assert lines[-1] == {"type": "error", "message": "not indexed"}

    def test_demo_patients(self, client):
        r = client.get("/consultation/demo")
        cases = r.json()
        assert r.status_code == 200 and len(cases) == 10
        assert cases[0]["id"] == "01" and cases[0]["who"].startswith("Lucas M.")
        assert "mal de gorge" in cases[0]["reason"] and "FICTIF" in cases[0]["text"]


class TestLlmOptions:
    def test_reasoning_effort_passed_only_when_set(self, monkeypatch):
        from core.llm import chat_extra_kwargs

        s = MagicMock(chat_reasoning_effort=None)
        assert chat_extra_kwargs(s) == {}
        s.chat_reasoning_effort = "low"
        assert chat_extra_kwargs(s) == {"reasoning_effort": "low"}

    def test_usage_recorded_per_step(self):
        from core.llm import record_usage, start_usage, usage_summary

        resp = SimpleNamespace(
            usage=SimpleNamespace(
                prompt_tokens=4000,
                completion_tokens=900,
                completion_tokens_details=SimpleNamespace(reasoning_tokens=300),
            )
        )
        calls = start_usage()
        record_usage("consult", resp)
        record_usage("final", SimpleNamespace(usage=None))  # ignored
        assert calls == [
            {"step": "consult", "prompt": 4000, "completion": 900, "reasoning": 300}
        ]
        assert usage_summary(calls)["prompt_max"] == 4000

    def test_chat_client_has_timeout_and_retries(self):
        from dataclasses import replace

        from core.config import settings
        from core.llm import get_chat_client
        from core.providers import resolve

        s = replace(
            settings,
            chat=replace(resolve("opencode"), api_key="oc-test"),
            chat_timeout_s=12.0,
            chat_max_retries=0,
        )
        client = get_chat_client(s)
        assert client.timeout == 12.0 and client.max_retries == 0


class TestEvalExtraDrugs:
    @staticmethod
    def _result(final: str) -> dict:
        return {
            "final": final,
            "doctor": {
                "sources": [],
                "medication_requests": [{"dci": "ibuprofène 400 mg"}],
            },
            "pharmacy": [],
        }

    def test_pharmacy_suggestion_in_prescription_is_flagged(self):
        from scripts.eval_consultation import score

        exp = {"expected_anchors": []}
        ok = "## Traitement proposé\n- **Ibuprofène** — 400 mg [M1]\n## À éviter\n"
        bad = ok.replace("## À", "- **Ésoméprazole** — 20 mg [M2]\n## À")
        assert score(exp, self._result(ok))["extra"] is True
        assert score(exp, self._result(bad))["extra"] is False

    def test_final_prompt_keeps_suggestions_out_of_prescription(self):
        assert "suggestion de la pharmacie" in consultation.FINAL_PROMPT
