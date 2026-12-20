"""Tests for the dosing-sheet parser and multi-corpus retrieval filters."""

from __future__ import annotations

from pathlib import Path

import pytest

from core.assistant.chat import source_summary
from core.assistant.fiches import parse_fiches
from core.retrieval.bm25_store import BM25Store
from core.retrieval.vectorstore import doc_id_filter

DOC = """# Title

Intro text that is not indexed.

## P1 · Paracétamol — Doliprane
- Adulte : 500 mg à 1 g par prise.

## P2 · Ibuprofène — Advil
- Adulte : 200 à 400 mg par prise.
"""


def _write(tmp_path, text):
    p = tmp_path / "sheets.md"
    p.write_text(text, encoding="utf-8")
    return p


class TestParseFiches:
    def test_sections_become_sheets(self, tmp_path):
        f = parse_fiches(_write(tmp_path, DOC))
        assert [(x.ref, x.title, x.number) for x in f] == [
            ("P1", "Paracétamol — Doliprane", 1),
            ("P2", "Ibuprofène — Advil", 2),
        ]
        assert "Intro" not in f[0].body

    def test_to_text_carries_ref_for_citation(self, tmp_path):
        text = parse_fiches(_write(tmp_path, DOC))[0].to_text()
        assert text.startswith("Fiche posologie P1 — Paracétamol — Doliprane\n- Adulte")

    @pytest.mark.parametrize(
        "doc, msg",
        [
            ("## Paracétamol\n- x\n", "must read"),
            ("## P1 · A\n- x\n## P1 · B\n- y\n", "duplicate"),
            ("## P1 · A\n\n## P2 · B\n- y\n", "empty"),
        ],
    )
    def test_malformed_documents_raise(self, tmp_path, doc, msg):
        with pytest.raises(ValueError, match=msg):
            parse_fiches(_write(tmp_path, doc))

    def test_demo_document_parses(self):
        demo = Path(__file__).resolve().parents[1] / "demo" / "posologie_demo.md"
        refs = [f.ref for f in parse_fiches(demo)]
        assert refs == [f"P{i}" for i in range(1, len(refs) + 1)]
        assert len(refs) >= 10


def test_sheet_source_summary():
    s = source_summary(
        {
            "text": "Fiche posologie P3 — Amoxicilline",
            "meta": {
                "category": "posologie",
                "ref": "P3",
                "title": "Amoxicilline — Clamoxyl",
            },
        }
    )
    assert s == {
        "kind": "sheet",
        "ref": "P3",
        "label": "Amoxicilline — Clamoxyl",
        "text": "Fiche posologie P3 — Amoxicilline",
    }


class TestMultiCorpusFilters:
    def test_doc_id_filter(self):
        assert doc_id_filter(None) is None
        assert doc_id_filter([]) is None
        assert doc_id_filter("a") == {"doc_id": "a"}
        assert doc_id_filter(["a"]) == {"doc_id": "a"}
        assert doc_id_filter(["a", "b"]) == {"doc_id": {"$in": ["a", "b"]}}

    def test_bm25_filters_by_list(self):
        chunks = [
            {"id": str(i), "text": "amoxicilline 1 g", "meta": {"doc_id": d}}
            for i, d in enumerate(["a", "b", "c"])
        ]
        got = BM25Store(chunks).search("amoxicilline", top_k=10, doc_id=["a", "c"])
        assert sorted(r["meta"]["doc_id"] for r in got) == ["a", "c"]
