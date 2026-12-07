"""Factories for chat and embedding models. Swap providers via settings only."""

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from chatbot.config import Settings


def _openai_kwargs(s: Settings) -> dict:
    key = s.openai_api_key.get_secret_value().strip() if s.openai_api_key else ""
    if not key:
        raise RuntimeError(
            "OPENAI_API_KEY is empty. Set it in .env (OPENAI_API_KEY=sk-...) "
            "or as an environment variable, or switch LLM_PROVIDER/EMBEDDING_PROVIDER to ollama."
        )
    kwargs: dict = {"api_key": key}
    if s.openai_base_url:
        kwargs["base_url"] = s.openai_base_url
    return kwargs


def get_chat_model(s: Settings) -> BaseChatModel:
    if s.llm_provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=s.llm_model, base_url=s.ollama_base_url, temperature=s.llm_temperature
        )
    if s.llm_provider == "openai":
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("Install the OpenAI extra: uv sync --extra openai") from e
        return ChatOpenAI(model=s.llm_model, temperature=s.llm_temperature, **_openai_kwargs(s))
    raise ValueError(f"Unknown llm_provider: {s.llm_provider}")


class PrefixedEmbeddings(Embeddings):
    """Adds the task prefixes some embedding models are trained with (e.g. nomic-embed-text)."""

    def __init__(self, inner: Embeddings, query_prefix: str, document_prefix: str) -> None:
        self.inner = inner
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.inner.embed_documents([self.document_prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self.inner.embed_query(self.query_prefix + text)


def get_embeddings(s: Settings) -> Embeddings:
    if s.embedding_provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        emb = OllamaEmbeddings(model=s.embedding_model, base_url=s.ollama_base_url)
        if "nomic-embed" in s.embedding_model:
            return PrefixedEmbeddings(emb, "search_query: ", "search_document: ")
        return emb
    if s.embedding_provider == "openai":
        try:
            from langchain_openai import OpenAIEmbeddings
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("Install the OpenAI extra: uv sync --extra openai") from e
        return OpenAIEmbeddings(model=s.embedding_model, **_openai_kwargs(s))
    raise ValueError(f"Unknown embedding_provider: {s.embedding_provider}")
