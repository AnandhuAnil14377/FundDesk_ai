"""Semantic retriever over Supabase pgvector document chunks."""

from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db import create_db_engine, create_session_factory, search_similar_chunks
from app.embeddings import EmbeddingClient, get_embedding_client


@dataclass(frozen=True)
class RetrievedChunk:
    """Single retrieved chunk paired with its cosine similarity score."""

    chunk_id: int
    doc_id: str
    doc_title: str
    section_heading: str
    source_path: str
    chunk_index: int
    content: str
    score: float


def retrieve_from_session(
    session: Session,
    embedding_client: EmbeddingClient,
    question: str,
    top_k: int = 4,
) -> list[RetrievedChunk]:
    """Embed question and return top-k chunks with cosine similarity scores."""
    cleaned = question.strip()
    if not cleaned:
        raise ValueError("Question must not be empty.")
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    query_embedding = embedding_client.embed_query(cleaned)
    rows = search_similar_chunks(
        session=session,
        query_embedding=query_embedding,
        top_k=top_k,
    )
    return [
        RetrievedChunk(
            chunk_id=chunk.id,
            doc_id=chunk.doc_id,
            doc_title=chunk.doc_title,
            section_heading=chunk.section_heading,
            source_path=chunk.source_path,
            chunk_index=chunk.chunk_index,
            content=chunk.content,
            score=round(score, 4),
        )
        for chunk, score in rows
    ]


def retrieve_top_chunks(
    question: str,
    top_k: int | None = None,
    settings: Settings | None = None,
) -> list[RetrievedChunk]:
    """Retrieve the top-k most similar chunks for a user question."""
    cfg = settings or get_settings()
    k = top_k if top_k is not None else cfg.top_k
    engine = create_db_engine(cfg)
    session_factory = create_session_factory(engine)
    embedding_client = get_embedding_client(cfg)

    with session_factory() as session:
        return retrieve_from_session(
            session=session,
            embedding_client=embedding_client,
            question=question,
            top_k=k,
        )
