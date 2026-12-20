"""Tests for the BDPM assistant: prompt assembly and the /assistant/chat route.

No LLM, embedding or Chroma calls: retrieval and the chat client are mocked.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

import core.assistant.chat as chat
from core.retrieval.bm25_store import _tokenize

CHUNK = {
    "text": "Groupe générique n°914\nLibellé : ... TAHOR 20 mg\nGénériques (18) : CIS 1, 2",
    "meta": {
        "group_id": 914,
        "title": "ATORVASTATINE ... - TAHOR 20 mg",
        "n_princeps": 2,
        "n_générique": 17,
        "n_générique_substituable": 1,
        "n_members": 20,
    },
}


def _msgs(*pairs):
    return [{"role": r, "content": c} for r, c in pairs]


class TestPromptAssembly:
    def test_retrieval_query_uses_last_two_user_turns(self):
        m = _msgs(
            ("user", "generics of tahor 20"),
            ("assistant", "There are 18 [G914]."),
            ("user", "and the 40 mg?"),
        )
        assert chat.retrieval_query(m) == "generics of tahor 20\nand the 40 mg?"

    def test_records_attached_only_to_latest_turn(self):
        m = _msgs(("user", "first"), ("assistant", "answer"), ("user", "second"))
        out = chat.build_llm_messages(m, [CHUNK])
        assert out[0]["role"] == "system"
        assert [x["content"] for x in out[1:3]] == ["first", "answer"]
        assert out[-1]["content"].startswith("second\n\n---\nReference records")
        assert "TAHOR 20 mg" in out[-1]["content"]

    def test_history_is_trimmed(self):
        m = _msgs(*[("user", "x" * 5000), ("assistant", "y")] * 10, ("user", "q"))
        out = chat.build_llm_messages(m, [])
        assert len(out) == 1 + chat.MAX_HISTORY_MESSAGES + 1
        assert all(len(x["content"]) <= chat.MAX_HISTORY_CHARS for x in out[1:-1])
        assert "(no matching records)" in out[-1]["content"]

    def test_source_summary_sums_generic_types(self):
        s = chat.source_summary(CHUNK)
        assert (s["group_id"], s["princeps"], s["generics"]) == (914, 2, 18)


class TestStreamChat:
    def _fake_stream(self, monkeypatch, deltas):
        retriever = MagicMock()
        retriever.search.return_value = [CHUNK]
        monkeypatch.setattr(chat, "get_retriever", lambda: retriever)
        parts = [
            SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=d))])
            for d in deltas
        ] + [SimpleNamespace(choices=[])]  # usage-only chunk at the end
        client = MagicMock()
        client.chat.completions.create.return_value = iter(parts)
        monkeypatch.setattr(chat, "get_chat_client", lambda: client)
        return client

    def test_event_sequence(self, monkeypatch):
        self._fake_stream(monkeypatch, ["18 generics ", None, "[G914]"])
        events = list(chat.stream_chat(_msgs(("user", "tahor 20"))))
        assert [e["type"] for e in events] == ["sources", "delta", "delta", "done"]
        assert events[0]["sources"][0]["group_id"] == 914
        assert (
            "".join(e["text"] for e in events if e["type"] == "delta")
            == "18 generics [G914]"
        )

    def test_errors_become_an_error_event(self, monkeypatch):
        def boom():
            raise RuntimeError("corpus not indexed")

        monkeypatch.setattr(chat, "get_retriever", boom)
        events = list(chat.stream_chat(_msgs(("user", "q"))))
        assert events == [{"type": "error", "message": "Erreur : corpus not indexed"}]


class TestChatRoute:
    @pytest.fixture
    def client(self, monkeypatch):
        import apps.api.routers.assistant as route
        from apps.api.main import app

        monkeypatch.setattr(
            route,
            "stream_chat",
            lambda msgs: iter(
                [
                    {"type": "delta", "text": f"echo:{msgs[-1]['content']}"},
                    {"type": "done"},
                ]
            ),
        )
        return TestClient(app)

    def test_streams_ndjson(self, client):
        r = client.post(
            "/assistant/chat", json={"messages": [{"role": "user", "content": "hé"}]}
        )
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("application/x-ndjson")
        lines = [json.loads(x) for x in r.text.strip().split("\n")]
        assert lines[0] == {"type": "delta", "text": "echo:hé"}

    @pytest.mark.parametrize(
        "body",
        [
            {"messages": []},
            {"messages": [{"role": "assistant", "content": "hi"}]},
            {"messages": [{"role": "system", "content": "hi"}]},
            {"messages": [{"role": "user", "content": ""}]},
        ],
    )
    def test_rejects_invalid_conversations(self, client, body):
        assert client.post("/assistant/chat", json=body).status_code == 422

    def test_web_ui_served_at_root(self, client):
        r = client.get("/")
        assert r.status_code == 200 and "GenericAssist" in r.text


def test_tokenizer_folds_accents():
    assert _tokenize("Ésoméprazole 40 mg") == ["esomeprazole", "40", "mg"]
