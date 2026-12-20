"""Provider-agnostic factories for the chat client, embedder and vector store.

All supported providers (see core/providers.py) speak the OpenAI API, so
the only differences are base_url, api_key, model names and extra headers,
all resolved by Settings.
"""

from __future__ import annotations

import uuid
from contextvars import ContextVar

from openai import OpenAI

from core.config import Settings, settings
from core.retrieval.embedder import OpenAIEmbedder
from core.retrieval.vectorstore import ChromaVectorStore
from core.snapshot import restore_index

# One ID per API request ("conversation"), so every LLM call a request makes
# (e.g. the doctor, pharmacist and synthesis calls of one consultation) shares it.
# OpenCode Go asks for this in x-opencode-session for routing + prompt caching.
_session_id: ContextVar[str | None] = ContextVar("llm_session_id", default=None)
# Token usage of the chat calls of one run (see start_usage / record_usage).
_usage: ContextVar[list[dict] | None] = ContextVar("llm_usage", default=None)


def new_llm_session() -> str:
    sid = f"gc-{uuid.uuid4().hex}"
    _session_id.set(sid)
    return sid


def _chat_headers(s: Settings) -> dict[str, str] | None:
    if not s.chat.identify_client:
        return None
    # OpenCode asks third-party clients to identify themselves with their own
    # user agent and a stable per-conversation session ID.
    return {
        "User-Agent": f"guidelinecopilot/{s.app_version}",
        "x-opencode-session": _session_id.get() or new_llm_session(),
    }


def get_chat_client(s: Settings = settings) -> OpenAI:
    s.require_llm()
    return OpenAI(
        api_key=s.chat_api_key,
        base_url=s.chat_base_url,
        default_headers=_chat_headers(s),
        timeout=s.chat_timeout_s,
        max_retries=s.chat_max_retries,
    )


def get_vector_store(s: Settings = settings) -> ChromaVectorStore:
    s.require_llm()
    restore_index(s)  # first run of a fresh clone: unpack the shipped index
    embedder = OpenAIEmbedder(
        api_key=s.embed_api_key,
        model=s.embed_model,
        base_url=s.embed_base_url,
    )
    return ChromaVectorStore(
        persist_dir=str(s.processed_dir / "chroma"), embedder=embedder
    )


def chat_extra_kwargs(s: Settings = settings) -> dict:
    """Extra arguments for chat.completions.create (e.g. reasoning_effort)."""
    return (
        {"reasoning_effort": s.chat_reasoning_effort} if s.chat_reasoning_effort else {}
    )


def start_usage() -> list[dict]:
    """Start collecting the token usage of the chat calls made in this context
    (and in worker threads that run in a copy of it)."""
    calls: list[dict] = []
    _usage.set(calls)
    return calls


def record_usage(step: str, resp) -> None:
    calls, usage = _usage.get(), getattr(resp, "usage", None)
    if calls is None or usage is None:
        return
    details = getattr(usage, "completion_tokens_details", None)
    calls.append(
        {
            "step": step,
            "prompt": usage.prompt_tokens,
            "completion": usage.completion_tokens,
            "reasoning": getattr(details, "reasoning_tokens", None) or 0,
        }
    )


def usage_summary(calls: list[dict]) -> dict:
    return {
        "calls": len(calls),
        "prompt_max": max((c["prompt"] for c in calls), default=0),
        "prompt_total": sum(c["prompt"] for c in calls),
        "completion_total": sum(c["completion"] for c in calls),
        "reasoning_total": sum(c["reasoning"] for c in calls),
    }
