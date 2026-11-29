"""Shared embedding client factory for ingestion and retrieval."""

from typing import Protocol

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_openai import OpenAIEmbeddings

from app.config import Settings, get_settings


class EmbeddingClient(Protocol):
    """Minimal protocol implemented by embedding clients."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document texts."""

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query text."""


class ConfiguredEmbeddings:
    """Adapter that keeps ingest and query embedding parameters consistent."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.settings.validate_embedding_credentials()
        self._provider = self.settings.embedding_provider
        self._dim = self.settings.embedding_dim
        self._query_cache: dict[str, list[float]] = {}

        if self._provider == "gemini":
            self._client = GoogleGenerativeAIEmbeddings(
                model=self.settings.embedding_model,
                google_api_key=self.settings.gemini_api_key,
            )
        elif self._provider == "openai":
            self._client = OpenAIEmbeddings(
                model=self.settings.embedding_model,
                api_key=self.settings.openai_api_key,
                dimensions=self._dim,
            )
        else:
            raise ValueError(
                f"Unsupported EMBEDDING_PROVIDER: {self._provider}"
            )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple document chunks using the configured model and dimension."""
        if not texts:
            return []
        if self._provider == "gemini":
            return self._client.embed_documents(
                texts,
                output_dimensionality=self._dim,
            )
        return self._client.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        """Embed a single user question using the configured model and dimension."""
        cached = self._query_cache.get(text)
        if cached is not None:
            return cached
        if self._provider == "gemini":
            vector = self._client.embed_query(
                text,
                output_dimensionality=self._dim,
            )
        else:
            vector = self._client.embed_query(text)
        self._query_cache[text] = vector
        return vector


def get_embedding_client(settings: Settings | None = None) -> ConfiguredEmbeddings:
    """Build an embedding client configured from application settings."""
    return ConfiguredEmbeddings(settings=settings)
