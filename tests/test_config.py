"""
Unit tests for core/config.py

Settings.load() reads from environment variables.
We use monkeypatch to control the env — no .env file, no real API key needed.
Each test is hermetic: env vars are restored automatically after each test.
"""

from __future__ import annotations

import sys

import pytest


def _reload_settings(monkeypatch, env: dict[str, str]):
    """
    Set env vars via monkeypatch, then reload the config module so that
    Settings.load() sees the fresh values.
    Returns the reloaded `settings` singleton.
    """
    for k, v in env.items():
        monkeypatch.setenv(k, v)

    # Force reload so module-level `settings = Settings.load()` re-runs
    if "core.config" in sys.modules:
        del sys.modules["core.config"]

    import core.config as cfg

    return cfg.settings


class TestSettingsLoad:
    def test_defaults_are_applied(self, monkeypatch, tmp_path):
        monkeypatch.setenv("MODEL_PROVIDER", "opencode")
        monkeypatch.setenv("OPENCODE_API_KEY", "oc-test-key")
        monkeypatch.setenv("DATA_DIR", str(tmp_path))
        s = _reload_settings(monkeypatch, {})
        assert s.app_name == "guidelinecopilot-api"
        assert s.chat_model == "deepseek-v4.1-flash"
        assert s.embed_model == "bge-m3"

    def test_custom_app_name_respected(self, monkeypatch, tmp_path):
        s = _reload_settings(
            monkeypatch,
            {
                "OPENCODE_API_KEY": "oc-test",
                "DATA_DIR": str(tmp_path),
                "APP_NAME": "my-custom-app",
            },
        )
        assert s.app_name == "my-custom-app"

    def test_key_present(self, monkeypatch, tmp_path):
        s = _reload_settings(
            monkeypatch,
            {
                "MODEL_PROVIDER": "opencode",
                "OPENCODE_API_KEY": "oc-real-key",
                "DATA_DIR": str(tmp_path),
            },
        )
        assert s.chat_api_key == "oc-real-key"

    def test_missing_key_sets_none(self, monkeypatch, tmp_path):
        monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
        # Prevent load_dotenv from re-loading the key from .env
        monkeypatch.setattr("dotenv.load_dotenv", lambda **kwargs: None)
        s = _reload_settings(
            monkeypatch,
            {
                "MODEL_PROVIDER": "opencode",
                "DATA_DIR": str(tmp_path),
            },
        )
        assert s.chat_api_key is None

    def test_data_dirs_are_created(self, monkeypatch, tmp_path):
        s = _reload_settings(
            monkeypatch,
            {
                "OPENCODE_API_KEY": "oc-test",
                "DATA_DIR": str(tmp_path / "data"),
            },
        )
        assert s.processed_dir.exists()

    def test_settings_is_frozen(self, monkeypatch, tmp_path):
        """Settings is a frozen dataclass — mutation must raise."""
        s = _reload_settings(
            monkeypatch,
            {
                "OPENCODE_API_KEY": "oc-test",
                "DATA_DIR": str(tmp_path),
            },
        )
        with pytest.raises((AttributeError, TypeError)):
            s.app_name = "changed"  # type: ignore[misc]


class TestOllamaProvider:
    def test_ollama_resolves_models_url_and_dirs(self, monkeypatch, tmp_path):
        monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
        monkeypatch.setattr("dotenv.load_dotenv", lambda **kwargs: None)
        s = _reload_settings(
            monkeypatch,
            {"MODEL_PROVIDER": "ollama", "DATA_DIR": str(tmp_path)},
        )
        assert s.chat_model == "qwen3:4b-instruct"
        assert s.embed_model == "bge-m3"
        assert s.chat_base_url == "http://localhost:11434/v1"
        assert s.chat_api_key == "ollama"
        # separate index so bge-m3 vectors never mix with OpenAI ones
        assert s.processed_dir == tmp_path / "processed_ollama"
        s.require_llm()  # no OpenAI key needed

    def test_opencode_chat_pairs_with_ollama_embeddings(self, monkeypatch, tmp_path):
        monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
        monkeypatch.delenv("EMBED_PROVIDER", raising=False)
        monkeypatch.setattr("dotenv.load_dotenv", lambda **kwargs: None)
        s = _reload_settings(
            monkeypatch,
            {
                "MODEL_PROVIDER": "opencode",
                "OPENCODE_API_KEY": "oc-test",
                "DATA_DIR": str(tmp_path),
            },
        )
        assert s.chat_model == "deepseek-v4.1-flash"
        assert s.chat_base_url == "https://opencode.ai/inference/go/v1"
        assert s.chat_api_key == "oc-test"
        assert s.embed_provider == "ollama"
        assert s.embed_model == "bge-m3"
        assert s.processed_dir == tmp_path / "processed_ollama"
        s.require_llm()

    def test_opencode_without_key_fails_require_llm(self, monkeypatch, tmp_path):
        monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
        monkeypatch.setattr("dotenv.load_dotenv", lambda **kwargs: None)
        s = _reload_settings(
            monkeypatch, {"MODEL_PROVIDER": "opencode", "DATA_DIR": str(tmp_path)}
        )
        with pytest.raises(ValueError, match="OPENCODE_API_KEY"):
            s.require_llm()


class TestProviderRegistry:
    def _load(self, monkeypatch, tmp_path, env):
        monkeypatch.setattr("dotenv.load_dotenv", lambda **kwargs: None)
        for k in (
            "OPENCODE_API_KEY",
            "OPENROUTER_API_KEY",
            "GEMINI_API_KEY",
            "LOCAL_BASE_URL",
            "LOCAL_CHAT_MODEL",
            "EMBED_PROVIDER",
        ):
            monkeypatch.delenv(k, raising=False)
        return _reload_settings(monkeypatch, {"DATA_DIR": str(tmp_path), **env})

    @pytest.mark.parametrize(
        "provider, url",
        [
            ("openrouter", "https://openrouter.ai/api/v1"),
            (
                "gemini",
                "https://generativelanguage.googleapis.com/v1beta/openai/",
            ),
        ],
    )
    def test_keyed_provider_needs_only_its_key(
        self, monkeypatch, tmp_path, provider, url
    ):
        s = self._load(
            monkeypatch,
            tmp_path,
            {"MODEL_PROVIDER": provider, f"{provider.upper()}_API_KEY": "k"},
        )
        assert (s.chat_api_key, s.chat_base_url) == ("k", url)
        assert s.embed_provider == "ollama"  # no embedding model of its own
        s.require_llm()

    def test_keyed_provider_without_key_names_the_variable(self, monkeypatch, tmp_path):
        s = self._load(monkeypatch, tmp_path, {"MODEL_PROVIDER": "gemini"})
        with pytest.raises(ValueError, match="GEMINI_API_KEY"):
            s.require_llm()

    def test_env_overrides_default_model_and_url(self, monkeypatch, tmp_path):
        s = self._load(
            monkeypatch,
            tmp_path,
            {
                "MODEL_PROVIDER": "openrouter",
                "OPENROUTER_API_KEY": "k",
                "OPENROUTER_CHAT_MODEL": "anthropic/claude-sonnet-4",
                "OPENROUTER_BASE_URL": "http://proxy/v1",
            },
        )
        assert s.chat_model == "anthropic/claude-sonnet-4"
        assert s.chat_base_url == "http://proxy/v1"

    def test_local_qwen_defaults_and_needs_no_key(self, monkeypatch, tmp_path):
        s = self._load(monkeypatch, tmp_path, {"MODEL_PROVIDER": "local"})
        assert s.chat_model == "qwen3.8-27b"
        assert s.chat_base_url == "http://localhost:8000/v1"
        assert s.chat_api_key  # placeholder: the OpenAI client needs one
        s.require_llm()

    def test_local_points_at_any_server(self, monkeypatch, tmp_path):
        s = self._load(
            monkeypatch,
            tmp_path,
            {
                "MODEL_PROVIDER": "local",
                "LOCAL_BASE_URL": "http://gpu-box:8080/v1",
                "LOCAL_CHAT_MODEL": "Qwen/Qwen3.8-27B",
            },
        )
        assert (s.chat_base_url, s.chat_model) == (
            "http://gpu-box:8080/v1",
            "Qwen/Qwen3.8-27B",
        )

    def test_unknown_provider_lists_the_choices(self, monkeypatch, tmp_path):
        with pytest.raises(ValueError, match="openrouter"):
            self._load(monkeypatch, tmp_path, {"MODEL_PROVIDER": "nope"})

    def test_embed_provider_without_embedding_model_is_rejected(
        self, monkeypatch, tmp_path
    ):
        with pytest.raises(ValueError, match="embedding"):
            self._load(
                monkeypatch,
                tmp_path,
                {"MODEL_PROVIDER": "local", "EMBED_PROVIDER": "gemini"},
            )
