"""Model providers: one registry entry per OpenAI-compatible service.

Every provider is reached through the same OpenAI client with a different
base URL, key and model names. To add one, append a `Provider` to PROVIDERS;
nothing else changes. Its settings are read from environment variables named
after it (here for a provider called `openrouter`):

    OPENROUTER_API_KEY      the key
    OPENROUTER_BASE_URL     overrides the default endpoint
    OPENROUTER_CHAT_MODEL   overrides the default chat model
    OPENROUTER_EMBED_MODEL  overrides the default embedding model

`local` is a self-hosted model behind any OpenAI-compatible server (vLLM,
llama.cpp, SGLang, LM Studio, Ollama...): set LOCAL_BASE_URL and, if the
server names the model differently, LOCAL_CHAT_MODEL.

`ollama` is kept for embeddings: the shipped search index was built with its
`bge-m3` (see EMBED_PROVIDER), and none of the chat providers has an
embedding model we use.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str | None  # None: the OpenAI client's default (api.openai.com)
    chat_model: str
    embed_model: str | None = None  # None: the provider has no embeddings we use
    needs_key: bool = True  # False for local servers that ignore the key
    identify_client: bool = False  # send a User-Agent and session header (OpenCode)


PROVIDERS: dict[str, Provider] = {
    p.name: p
    for p in (
        Provider(
            "opencode",
            "https://opencode.ai/inference/go/v1",
            "deepseek-v4.1-flash",
            identify_client=True,
        ),
        Provider("openrouter", "https://openrouter.ai/api/v1", "openai/gpt-4o-mini"),
        Provider(
            "gemini",
            "https://generativelanguage.googleapis.com/v1beta/openai/",
            "gemini-2.0-flash",
        ),
        # Self-hosted Qwen 3.8 27B. The URL defaults to vLLM's port; the model
        # name must match what the server reports (vLLM: the --served-model-name,
        # Ollama: the tag), so override LOCAL_CHAT_MODEL if it differs.
        Provider("local", "http://localhost:8000/v1", "qwen3.8-27b", needs_key=False),
        # Embeddings for the shipped index; also usable as a local chat provider.
        Provider(
            "ollama",
            "http://localhost:11434/v1",
            "qwen3:4b-instruct",
            "bge-m3",
            needs_key=False,
        ),
    )
}


@dataclass(frozen=True)
class Endpoint:
    """A provider with its settings resolved from the environment."""

    provider: str
    api_key: str | None
    base_url: str | None
    chat_model: str
    embed_model: str | None
    identify_client: bool = False

    @property
    def key_env(self) -> str:
        return f"{self.provider.upper()}_API_KEY"


def _env(name: str, key: str, default: str | None) -> str | None:
    return (os.getenv(f"{name.upper()}_{key}") or "").strip() or default


def resolve(name: str) -> Endpoint:
    """Read the environment for provider `name` (validates the name)."""
    try:
        p = PROVIDERS[name]
    except KeyError:
        raise ValueError(
            f"Unsupported provider {name!r} (use one of: {', '.join(PROVIDERS)})"
        ) from None
    key = _env(name, "API_KEY", None)
    if key is None and not p.needs_key:
        key = name  # the OpenAI client requires a non-empty key
    return Endpoint(
        provider=name,
        api_key=key,
        base_url=_env(name, "BASE_URL", p.base_url),
        chat_model=_env(name, "CHAT_MODEL", p.chat_model) or "",
        embed_model=_env(name, "EMBED_MODEL", p.embed_model),
        identify_client=p.identify_client,
    )


def default_embed_provider(chat_provider: str) -> str:
    """Embeddings come from the chat provider when it has an embedding model,
    otherwise from local Ollama (which the shipped index was built with)."""
    return chat_provider if PROVIDERS[chat_provider].embed_model else "ollama"
