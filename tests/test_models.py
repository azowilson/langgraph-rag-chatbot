import pytest

from chatbot.config import Settings
from chatbot.models import get_chat_model, get_embeddings

pytest.importorskip("langchain_openai")


def _settings(**kw) -> Settings:
    base = {
        "llm_provider": "openai",
        "llm_model": "gpt-4.1-mini",
        "embedding_provider": "openai",
        "embedding_model": "text-embedding-3-small",
    }
    return Settings(_env_file=None, **{**base, **kw})


def test_openai_key_from_settings_is_passed_to_clients(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    s = _settings(openai_api_key="sk-test-123")
    assert get_chat_model(s).openai_api_key.get_secret_value() == "sk-test-123"
    assert get_embeddings(s).openai_api_key.get_secret_value() == "sk-test-123"


def test_empty_openai_key_gives_clear_error(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY is empty"):
        get_chat_model(_settings(openai_api_key=""))


def test_score_threshold_defaults_per_embedding_provider():
    assert Settings(_env_file=None, embedding_provider="ollama").min_score == 0.5
    assert Settings(_env_file=None, embedding_provider="openai").min_score == 0.25
    assert (
        Settings(_env_file=None, embedding_provider="openai", score_threshold=0.4).min_score == 0.4
    )
