from __future__ import annotations

from typing import List, Optional

from openai import OpenAI


class OpenAIEmbedder:
    """Embedder for any OpenAI-compatible endpoint (Ollama /v1, ...)."""

    def __init__(
        self, api_key: Optional[str], model: str, base_url: Optional[str] = None
    ):
        if not api_key:
            raise ValueError("An API key is required for embeddings (see EMBED_PROVIDER).")
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model

    def embed(self, texts: List[str]) -> List[List[float]]:
        # OpenAI embeddings endpoint
        resp = self.client.embeddings.create(model=self.model, input=texts)
        return [d.embedding for d in resp.data]
