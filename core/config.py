from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv
from core.logging_config import get_logger
from core.providers import Endpoint, default_embed_provider, resolve

_logger = get_logger("config")
ENV_PATH = Path(__file__).resolve().parents[1] / ".env"  # project root/.env
load_dotenv(dotenv_path=ENV_PATH)


@dataclass(frozen=True)
class Settings:
    app_name: str
    app_version: str

    # Chat and embeddings each come from a provider (core/providers.py); they
    # can differ: OpenCode has no embeddings, so it pairs with local Ollama.
    chat: Endpoint
    embed: Endpoint

    data_dir: Path
    processed_dir: Path

    reranker_enabled: bool
    reranker_model: str
    reranker_top_k: int

    # Which loaded corpora (doc_ids) the assistant searches
    assistant_corpora: tuple[str, ...]

    # Corpus (doc_id) of clinical guidelines the doctor step searches
    doctor_corpus: str

    # French RCP dataset the pharmacist step looks drugs up in
    # (scripts/build_rcp.py); empty disables it
    rcp_dataset: str

    # Optional reasoning effort for chat calls ("low", "medium", "high");
    # None sends nothing and keeps the model's default
    chat_reasoning_effort: str | None

    # Per-request timeout (seconds) and retries for chat calls, so a stalled
    # request fails instead of hanging for the client's 600 s default
    chat_timeout_s: float = 240.0
    chat_max_retries: int = 1

    # --- provider-resolved accessors -------------------------------------

    @property
    def model_provider(self) -> str:
        return self.chat.provider

    @property
    def embed_provider(self) -> str:
        return self.embed.provider

    @property
    def chat_model(self) -> str:
        return self.chat.chat_model

    @property
    def chat_base_url(self) -> str | None:
        return self.chat.base_url

    @property
    def chat_api_key(self) -> str | None:
        return self.chat.api_key

    @property
    def embed_model(self) -> str:
        return self.embed.embed_model or ""

    @property
    def embed_base_url(self) -> str | None:
        return self.embed.base_url

    @property
    def embed_api_key(self) -> str | None:
        return self.embed.api_key

    def require_llm(self) -> None:
        """Fail with an actionable message when a key or model is missing."""
        for role, ep in (("chat", self.chat), ("embeddings", self.embed)):
            if not ep.api_key:
                raise ValueError(
                    f"{ep.key_env} missing (needed for {role}). Set it in .env."
                )
        if not self.chat.chat_model:
            raise ValueError(
                f"{self.chat.provider.upper()}_CHAT_MODEL missing. Set it in .env."
            )

    @staticmethod
    def load() -> "Settings":
        app_name = os.getenv("APP_NAME", "guidelinecopilot-api")
        app_version = os.getenv("APP_VERSION", "0.2.0")

        model_provider = os.getenv("MODEL_PROVIDER", "opencode").lower()
        chat = resolve(model_provider)
        embed_provider = os.getenv(
            "EMBED_PROVIDER", default_embed_provider(model_provider)
        ).lower()
        embed = resolve(embed_provider)
        if not embed.embed_model:
            raise ValueError(
                f"Provider {embed_provider!r} has no embedding model: set "
                f"{embed_provider.upper()}_EMBED_MODEL or choose another EMBED_PROVIDER"
            )

        data_dir = Path(os.getenv("DATA_DIR", "data")).resolve()
        # Each embedding provider gets its own index + registry: embedding models
        # differ in dimension, so vectors from one can't be queried with another.
        processed_dir = data_dir / (f"processed_{embed_provider}")

        reranker_enabled = os.getenv("RERANKER_ENABLED", "true").lower() == "true"
        reranker_model = os.getenv(
            "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )
        reranker_top_k = int(os.getenv("RERANKER_TOP_K", "5"))
        assistant_corpora = tuple(
            c.strip()
            for c in os.getenv("ASSISTANT_CORPUS", "bdpm_gener,posologie_demo").split(
                ","
            )
            if c.strip()
        )
        doctor_corpus = os.getenv("DOCTOR_CORPUS", "recomedicales").strip()
        rcp_dataset = os.getenv("RCP_DATASET", "snapshot/rcp_fr.json.gz").strip()
        chat_reasoning_effort = (
            os.getenv("CHAT_REASONING_EFFORT", "").strip().lower() or None
        )

        chat_timeout_s = float(os.getenv("CHAT_TIMEOUT_S", "240"))
        chat_max_retries = int(os.getenv("CHAT_MAX_RETRIES", "1"))

        # Make dirs
        processed_dir.mkdir(parents=True, exist_ok=True)
        chroma_dir = processed_dir / "chroma"
        chroma_dir.mkdir(parents=True, exist_ok=True)

        _logger.info(
            "Settings loaded",
            extra={"chat_provider": model_provider, "key_present": bool(chat.api_key)},
        )
        return Settings(
            app_name=app_name,
            app_version=app_version,
            chat=chat,
            embed=embed,
            data_dir=data_dir,
            processed_dir=processed_dir,
            reranker_enabled=reranker_enabled,
            reranker_model=reranker_model,
            reranker_top_k=reranker_top_k,
            assistant_corpora=assistant_corpora,
            doctor_corpus=doctor_corpus,
            rcp_dataset=rcp_dataset,
            chat_reasoning_effort=chat_reasoning_effort,
            chat_timeout_s=chat_timeout_s,
            chat_max_retries=chat_max_retries,
        )


settings = Settings.load()
