"""Tests for configuration and database URL normalization."""

import pytest

from app.config import Settings
from app.db import normalize_database_url


def test_normalize_database_url_escapes_at_in_password() -> None:
    raw = "postgresql://postgres.ref:my@pass!@aws-0-ap-south-1.pooler.supabase.com:5432/postgres"
    normalized = normalize_database_url(raw)
    assert normalized == (
        "postgresql+psycopg://postgres.ref:my%40pass%21@aws-0-ap-south-1.pooler.supabase.com:5432/postgres"
    )


def test_normalize_database_url_converts_postgres_scheme() -> None:
    raw = "postgres://user:secret@localhost:5432/funddesk"
    assert (
        normalize_database_url(raw)
        == "postgresql+psycopg://user:secret@localhost:5432/funddesk"
    )


def test_settings_validation_raises_when_missing_credentials() -> None:
    settings = Settings(
        _env_file=None,
        DATABASE_URL="",
        EMBEDDING_PROVIDER="gemini",
        GEMINI_API_KEY="",
    )
    with pytest.raises(ValueError, match="DATABASE_URL"):
        settings.validate_database_url()
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        settings.validate_embedding_credentials()
