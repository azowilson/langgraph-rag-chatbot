"""Application settings, loaded from environment variables / `.env`."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Bump when chunking/embedding logic changes, so `ingest` builds a fresh collection.
INDEX_VERSION = 2

# Measured on the knowledge base: relevant questions score >= ~0.55 with nomic-embed-text
# but only ~0.3-0.45 with text-embedding-3-small; off-topic questions ~0.45 / ~0.2.
DEFAULT_SCORE_THRESHOLDS = {"ollama": 0.5, "openai": 0.25}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- LLM ---------------------------------------------------------------
    llm_provider: Literal["ollama", "openai"] = "ollama"
    llm_model: str = "llama3.1:8b"
    llm_temperature: float = 0.0

    # --- Embeddings ----------------------------------------------------------
    # Changing provider/model creates a new Qdrant collection; re-run `uv run ingest`.
    embedding_provider: Literal["ollama", "openai"] = "ollama"
    embedding_model: str = "nomic-embed-text"

    ollama_base_url: str = "http://localhost:11434"
    # Read from `.env` or the OS environment and passed explicitly to the OpenAI clients
    # (pydantic-settings does not export `.env` values into os.environ).
    openai_api_key: SecretStr | None = None
    openai_base_url: str | None = None  # optional: Azure/OpenAI-compatible proxy

    # --- Knowledge base / vector store --------------------------------------
    knowledge_dir: Path = Path("knowledge")
    data_dir: Path = Path("data")
    qdrant_url: str | None = None  # e.g. http://localhost:6333; unset = embedded local mode
    qdrant_api_key: str | None = None
    collection_prefix: str = "knowledge"
    chunk_size: int = 1000
    chunk_overlap: int = 150

    # --- Retrieval -----------------------------------------------------------
    top_k: int = 6
    # Cap chunks from the same page/section so one long article can't fill every slot.
    max_chunks_per_section: int = 2
    # Minimum cosine similarity for a chunk to count as relevant. Chunks below this
    # are discarded; if none remain the bot treats the question as unanswerable.
    # Unset = a default tuned for the embedding provider (scores aren't comparable across
    # models). The LLM's citation check is the main grounding gate; this only drops noise.
    score_threshold: float | None = None

    @property
    def min_score(self) -> float:
        if self.score_threshold is not None:
            return self.score_threshold
        return DEFAULT_SCORE_THRESHOLDS.get(self.embedding_provider, 0.3)

    # --- Company (used by the topic check and canned replies) -----------------
    company_name: str = "our company"
    company_description: str = ""  # one or two sentences on what the company sells/does

    # --- Contact capture -----------------------------------------------------
    support_email: str = "support@example.com"
    # Region used to parse phone numbers written without a +country code.
    default_phone_region: str = "US"

    # --- API / storage ---------------------------------------------------------
    database_url: str = "sqlite:///data/app.db"  # prod: postgresql+psycopg://...
    checkpoint_db: Path = Path("data/checkpoints.sqlite")  # conversation memory (LangGraph)
    allowed_origins: str = "*"  # comma-separated origins allowed to embed the widget
    # How to find the visitor IP: none = socket peer; gcp = X-Forwarded-For counted from the
    # right (load balancer = 2, plain Cloud Run = 1); cloudflare = CF-Connecting-IP.
    trusted_proxy: Literal["none", "gcp", "cloudflare"] = "none"
    trusted_proxy_hops: int = 1
    debug_whoami: bool = False  # expose /internal/whoami to inspect proxy headers
    demo_page: bool = False  # serve /demo, a sample host page with the widget
    internal_token: SecretStr | None = None  # bearer token for /internal/* endpoints

    # --- Screening ---------------------------------------------------------------
    max_message_chars: int = 1000
    rate_limit_session_per_minute: int = 10
    rate_limit_ip_per_minute: int = 30
    # auto = openai when OPENAI_API_KEY is set, otherwise none (logged as skipped)
    moderation_provider: Literal["auto", "openai", "llama_guard", "none"] = "auto"
    openai_moderation_model: str = "omni-moderation-latest"
    # Also flag when any category score reaches this (stricter than OpenAI's own flag).
    # Ordinary messages score < 0.01; set empty to rely on OpenAI's flag alone.
    moderation_score_threshold: float | None = 0.5
    llama_guard_model: str = "llama-guard3:1b"
    max_flags_per_session: int = 3

    # --- Visitor lookup ----------------------------------------------------------
    geoip_dir: Path = Path("data/geoip")  # DB-IP Lite databases (ISP/ASN + city)
    geoip_auto_download: bool = True
    ipinfo_token: SecretStr | None = None  # set to enable company-name lookup via ipinfo.io
    ip_lookup_timeout: float = 2.0
    session_idle_minutes: int = 30

    # --- Daily summary of unanswered questions without full contact details ------
    scheduler: Literal["internal", "external", "off"] = "internal"  # GCP: external
    daily_summary_enabled: bool = True
    daily_summary_time: str = "09:00"
    daily_summary_timezone: str = "America/Vancouver"

    @property
    def origins(self) -> list[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()] or ["*"]

    @property
    def qdrant_path(self) -> Path:
        return self.data_dir / "qdrant"

    @property
    def collection_name(self) -> str:
        """One collection per embedding model, so switching models never mixes vectors."""
        slug = "".join(c if c.isalnum() else "_" for c in self.embedding_model.lower())
        return f"{self.collection_prefix}_v{INDEX_VERSION}__{self.embedding_provider}__{slug}"


@lru_cache
def get_settings() -> Settings:
    return Settings()
