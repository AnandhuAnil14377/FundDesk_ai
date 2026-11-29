"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    """Runtime settings for FundDesk AI backend."""

    model_config = SettingsConfigDict(
        env_file=(str(BACKEND_DIR / ".env"), str(PROJECT_ROOT / ".env")),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = Field(default="", alias="DATABASE_URL")
    llm_provider: Literal["gemini", "openai", "anthropic"] = Field(
        default="gemini",
        alias="LLM_PROVIDER",
    )
    llm_model: str = Field(
        default="gemini-3.5-flash-lite",
        alias="LLM_MODEL",
    )
    llm_temperature: float = Field(default=0.1, ge=0.0, le=1.0, alias="LLM_TEMPERATURE")
    embedding_provider: Literal["gemini", "openai"] = Field(
        default="gemini",
        alias="EMBEDDING_PROVIDER",
    )
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")

    embedding_model: str = Field(
        default="models/gemini-embedding-001",
        alias="EMBEDDING_MODEL",
    )
    embedding_dim: int = Field(default=768, gt=0, alias="EMBEDDING_DIM")

    chunk_size: int = Field(default=500, gt=50, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=80, ge=0, alias="CHUNK_OVERLAP")

    top_k: int = Field(default=4, gt=0, alias="TOP_K")
    min_score: float = Field(default=0.805, ge=0.0, le=1.0, alias="MIN_SCORE")
    hybrid_search_enabled: bool = Field(default=True, alias="HYBRID_SEARCH_ENABLED")
    hybrid_rrf_k: int = Field(default=60, gt=0, alias="HYBRID_RRF_K")
    unanswered_cluster_threshold: float = Field(
        default=0.86,
        ge=0.0,
        le=1.0,
        alias="UNANSWERED_CLUSTER_THRESHOLD",
    )

    n8n_webhook_url: str = Field(default="", alias="N8N_WEBHOOK_URL")
    n8n_timeout_seconds: float = Field(default=5.0, gt=0.0, alias="N8N_TIMEOUT_SECONDS")
    admin_api_key: str = Field(default="", alias="ADMIN_API_KEY")
    rate_limit_per_minute: int = Field(default=30, ge=0, alias="RATE_LIMIT_PER_MINUTE")
    cors_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173",
        alias="CORS_ORIGINS",
    )

    docs_dir: Path = Field(default=BACKEND_DIR / "data" / "docs", alias="DOCS_DIR")

    def cors_origins_list(self) -> list[str]:
        """Return parsed CORS allowed origins list."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    def validate_database_url(self) -> str:
        """Ensure DATABASE_URL is configured and return it."""
        if not self.database_url.strip():
            raise ValueError(
                "DATABASE_URL is not set. Add your Supabase PostgreSQL URI to .env."
            )
        return self.database_url.strip()

    def validate_llm_credentials(self) -> None:
        """Ensure API key for the active LLM provider is configured."""
        if self.llm_provider == "gemini" and not self.gemini_api_key.strip():
            raise ValueError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini.")
        if self.llm_provider == "openai" and not self.openai_api_key.strip():
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai.")
        if self.llm_provider == "anthropic" and not self.anthropic_api_key.strip():
            raise ValueError(
                "ANTHROPIC_API_KEY is required when LLM_PROVIDER=anthropic."
            )

    def validate_embedding_credentials(self) -> None:
        """Ensure API key for the active embedding provider is configured."""
        if self.embedding_provider == "gemini" and not self.gemini_api_key.strip():
            raise ValueError(
                "GEMINI_API_KEY is required when EMBEDDING_PROVIDER=gemini."
            )
        if self.embedding_provider == "openai" and not self.openai_api_key.strip():
            raise ValueError(
                "OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai."
            )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
