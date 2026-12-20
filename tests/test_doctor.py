"""Tests for the doctor step: encyclopedia parsing, JSON handling, retrieval
fusion and consult assembly. No LLM, embedding or Chroma calls."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import core.doctor.consult as doctor
import core.llm_json as llm_json
from core.errors import PipelineError
from core.doctor.encyclopedia import chunk_page, load_chunks, parse_pages

LONG_PARA = "Ligne de recommandation détaillée sur la posologie. " * 10  # ~520 chars

ENCYCLO = f"""# RecoMédicales — Encyclopédie

## À propos de ce fichier

Texte d'introduction.

# Recommandations

<!-- topic: recommandations | specialite: ORL, Pédiatrie | updated: 2026-02-16 | url: https://recomedicales.fr/recommandations/angine/ -->
<a id="reco-angine"></a>

## Angine

*Recommandation 2025 · ORL · [Page originale](https://recomedicales.fr/recommandations/angine/)*

> **En bref.** Score de Mac Isaac, TDR.

### Traitement de l’angine

#### Antibiothérapie de l’angine chez l’adulte

Amoxicilline 1 g matin et soir pendant 6 jours, voir [CMIT](https://example.org/cmit).

### Posologies longues

{LONG_PARA}

{LONG_PARA}

{LONG_PARA}

{LONG_PARA}

### Sources

- HAS 2025

---

# Articles

<!-- topic: articles | specialite: | updated: 2025-01-01 | url: https://recomedicales.fr/articles/x/ -->
<a id="article-x"></a>

## Un article

### Partie

Texte.
"""


@pytest.fixture
def encyclo(tmp_path):
    p = tmp_path / "enc.md"
    p.write_text(ENCYCLO, encoding="utf-8")
    return p


class TestEncyclopedia:
    def test_keeps_only_requested_parts(self, encyclo):
        pages = parse_pages(encyclo)
        assert [p.anchor for p in pages] == ["reco-angine"]
        assert [p.anchor for p in parse_pages(encyclo, parts=None)][-1] == "article-x"

    def test_page_metadata(self, encyclo):
        page = parse_pages(encyclo)[0]
        assert (page.title, page.part, page.specialties, page.updated) == (
            "Angine",
            "Recommandations",
            "ORL, Pédiatrie",
            "2026-02-16",
        )
        assert page.url.endswith("/angine/")
        assert "En bref" in page.header
        assert [h for h, _ in page.sections] == [
            "Traitement de l’angine",
            "Posologies longues",
            "Sources",
        ]

    def test_chunks(self, encyclo):
        chunks = chunk_page(parse_pages(encyclo)[0], max_chars=1200, overlap=200)
        ids = [c.chunk_id for c in chunks]
        assert ids[0] == "reco-angine#0" and len(set(ids)) == len(ids)
        # header chunk, then the section with its subsection in the breadcrumb
        assert chunks[0].text.startswith("Angine\n")
        treat = chunks[1]
        assert treat.text.startswith(
            "Angine › Traitement de l’angine › Antibiothérapie de l’angine chez l’adulte\n"
        )
        # link targets stripped, link text kept
        assert "CMIT" in treat.text and "https://" not in treat.text
        # the long section is split, every piece is bounded and prefixed
        long = [c for c in chunks if c.section == "Posologies longues"]
        assert len(long) >= 2
        assert all(c.text.startswith("Angine › Posologies longues") for c in long)
        assert all(len(c.text) <= 1200 + 250 for c in long)
        # bibliography dropped
        assert not any(c.section == "Sources" for c in chunks)

    def test_load_chunks_anchor_filter(self, encyclo):
        assert load_chunks(encyclo, anchors={"nope"}) == []
        assert {c.anchor for c in load_chunks(encyclo, anchors={"reco-angine"})} == {
            "reco-angine"
        }

    def test_huge_line_is_hard_split(self, tmp_path):
        p = tmp_path / "e.md"
        p.write_text(
            "# Recommandations\n\n## T\n\n### S\n\n" + "x" * 5000 + "\n",
            encoding="utf-8",
        )
        chunks = load_chunks(p, max_chars=1000)
        assert len(chunks) >= 5 and all(len(c.text) <= 1000 + 250 for c in chunks)


class TestJson:
    def test_plain_and_fenced(self):
        assert llm_json.parse_json_object('{"a": 1}') == {"a": 1}
        assert llm_json.parse_json_object('```json\n{"a": [1]}\n```') == {"a": [1]}
        assert llm_json.parse_json_object('Voici :\n{"a": 2}\nFin.') == {"a": 2}

    @pytest.mark.parametrize("bad", ["", "pas de json", '{"a": }', "[1, 2]"])
    def test_invalid(self, bad):
        with pytest.raises(PipelineError):
            llm_json.parse_json_object(bad)

    def test_escaped_apostrophe_repaired(self):
        reply = """{"dosing": "10 mg chez l\\'adulte [M1]"}"""
        assert llm_json.parse_json_object(reply) == {
            "dosing": "10 mg chez l'adulte [M1]"
        }

    def test_cut_reply_asked_again(self, monkeypatch):
        replies = iter(['{"coverage": "rcp", "dosing": "10 mg', '{"coverage": "rcp"}'])
        client = MagicMock()
        client.chat.completions.create.side_effect = lambda **kw: SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=next(replies)))]
        )
        monkeypatch.setattr(llm_json, "get_chat_client", lambda: client)
        assert llm_json.llm_json("s", "u", 0) == {"coverage": "rcp"}
        assert client.chat.completions.create.call_count == 2

    def test_normalize_case(self):
        case = doctor.normalize_case(
            {
                "age": 20,
                "allergies": None,
                "current_meds": "paracétamol",
                "chief_complaint": " angine ",
                "search_queries": ["a", "b", "c", "d", "e"],
            }
        )
        assert case["allergies"] == [] and case["current_meds"] == ["paracétamol"]
        assert case["chief_complaint"] == "angine" and len(case["search_queries"]) == 4

    def test_normalize_case_needs_something_to_search(self):
        with pytest.raises(PipelineError):
            doctor.normalize_case({"age": 3})


def _hit(chunk_id, anchor="reco-angine"):
    return {
        "text": f"texte {chunk_id}",
        "meta": {
            "chunk_id": chunk_id,
            "anchor": anchor,
            "title": "Angine",
            "section": "S",
            "url": "u",
        },
    }


class TestRetrieval:
    def test_queries_deduplicated_without_complaint(self):
        case = {
            "search_queries": ["angine adulte", "Angine Adulte", "allergie"],
            "chief_complaint": "mal de gorge",
        }
        assert doctor.search_queries(case) == ["angine adulte", "allergie"]

    def test_complaint_is_the_fallback_query(self):
        case = {"search_queries": [], "chief_complaint": "mal de gorge"}
        assert doctor.search_queries(case) == ["mal de gorge"]

    def test_multi_query_fusion(self, monkeypatch):
        results = {
            "q1": [_hit("a#1"), _hit("a#2"), _hit("a#3")],
            "q2": [_hit("b#1", "reco-b"), _hit("a#2")],
        }
        retriever = MagicMock()
        retriever.search.side_effect = lambda query, top_k, doc_id: [
            dict(h) for h in results[query]
        ]
        monkeypatch.setattr(doctor, "get_retriever", lambda: retriever)
        queries, chunks = doctor.retrieve_guidelines(
            {"search_queries": ["q1", "q2"], "chief_complaint": ""}, top_k=3
        )
        assert queries == ["q1", "q2"]
        ids = [c["meta"]["chunk_id"] for c in chunks]
        assert ids[0] == "a#2"  # found by both queries
        assert len(ids) == 3 and len(set(ids)) == 3
        assert chunks[0]["fused_score"] > chunks[1]["fused_score"]

    def test_one_page_cannot_fill_every_slot(self, monkeypatch):
        main = [_hit(f"d#{i}", "reco-diabete") for i in range(5)]
        results = {"q1": main, "q2": main[::-1], "q3": [_hit("l#1", "reco-lipides")]}
        retriever = MagicMock()
        retriever.search.side_effect = lambda query, top_k, doc_id: [
            dict(h) for h in results[query]
        ]
        monkeypatch.setattr(doctor, "get_retriever", lambda: retriever)
        monkeypatch.setattr(doctor, "MAX_PER_PAGE", 3)
        _, chunks = doctor.retrieve_guidelines(
            {"search_queries": ["q1", "q2", "q3"], "chief_complaint": ""}, top_k=4
        )
        pages = [c["meta"]["anchor"] for c in chunks]
        assert pages.count("reco-diabete") == 3 and "reco-lipides" in pages


class TestConsult:
    CASE = {
        "age": 38,
        "allergies": ["pénicilline (urticaire)"],
        "chief_complaint": "sinusite",
        "search_queries": ["x"],
    }

    def _fake_llm(self, monkeypatch, reply: dict):
        client = MagicMock()
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(content=json.dumps(reply)))
            ]
        )
        monkeypatch.setattr(llm_json, "get_chat_client", lambda: client)
        return client

    def test_sources_and_prompt(self, monkeypatch):
        client = self._fake_llm(
            monkeypatch,
            {
                "diagnosis": "Sinusite maxillaire aiguë",
                "assessment": "… [R1]",
                "medication_requests": [
                    {
                        "dci": "Pristinamycine",
                        "line": "alternative",
                        "guideline_regimen": None,
                        "patient_factors": "allergie pénicilline",
                        "refs": ["R1", "R9"],
                        "question_for_pharmacist": "Posologie adulte ?",
                    },
                    {"indication": "sans dci"},
                ],
            },
        )
        r = doctor.consult(self.CASE, [_hit("reco-sinusite#4", "reco-sinusite")])
        assert (
            r["sources"][0]["ref"] == "R1"
            and r["sources"][0]["anchor"] == "reco-sinusite"
        )
        [med] = r["medication_requests"]
        assert med["dci"] == "pristinamycine"
        assert med["patient_factors"] == ["allergie pénicilline"]
        assert med["refs"] == ["R1"]  # unknown refs dropped
        assert r["management"] == [] and r["missing_info"] == []

        user_msg = client.chat.completions.create.call_args.kwargs["messages"][1][
            "content"
        ]
        assert "[R1] texte reco-sinusite#4" in user_msg
        assert "pénicilline (urticaire)" in user_msg
        assert "search_queries" not in user_msg

    def test_run_doctor_chains_and_times(self, monkeypatch):
        monkeypatch.setattr(doctor, "extract_case", lambda text: self.CASE)
        monkeypatch.setattr(
            doctor, "retrieve_guidelines", lambda case: (["x"], [_hit("a#1")])
        )
        self._fake_llm(monkeypatch, {"diagnosis": "d", "assessment": "a"})
        r = doctor.run_doctor("dossier")
        assert r["queries"] == ["x"] and r["sources"][0]["ref"] == "R1"
        assert set(r["timings"]) == {
            "extract_ms",
            "retrieve_ms",
            "consult_ms",
            "total_ms",
        }

    def test_empty_folder(self):
        with pytest.raises(PipelineError):
            doctor.extract_case("   ")
