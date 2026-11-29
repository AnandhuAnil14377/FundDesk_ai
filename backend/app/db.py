"""Database models, Supabase pgvector connection, and vector search helpers."""

from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any
from urllib.parse import quote, unquote

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    DateTime,
    Engine,
    Float,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    delete,
    select,
    text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from app.config import Settings, get_settings


class Base(DeclarativeBase):
    """SQLAlchemy declarative base."""


class DocumentChunk(Base):
    """Embedded document chunk stored in PostgreSQL with pgvector."""

    __tablename__ = "document_chunks"
    __table_args__ = (
        UniqueConstraint("source_path", "chunk_index", name="uq_source_chunk_index"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    doc_id: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    doc_title: Mapped[str] = mapped_column(String(512), nullable=False)
    section_heading: Mapped[str] = mapped_column(String(512), nullable=False, default="")
    source_path: Mapped[str] = mapped_column(String(1024), nullable=False, index=True)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    embedding: Mapped[list[float]] = mapped_column(
        Vector(get_settings().embedding_dim),
        nullable=False,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )


class ConversationLog(Base):
    """Per-turn conversation audit log with sensitive data masked."""

    __tablename__ = "conversation_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    category: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    scores_json: Mapped[list[float]] = mapped_column(JSON, nullable=False, default=list)
    best_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    answer: Mapped[str] = mapped_column(Text, nullable=False)
    sources_json: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON, nullable=False, default=list
    )
    latency_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    tokens_used: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    handed_off: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    handoff_reason: Mapped[str | None] = mapped_column(String(255), nullable=True)
    output_guard_passed: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    feedback: Mapped[int | None] = mapped_column(Integer, nullable=True)
    question_embedding: Mapped[list[float] | None] = mapped_column(
        Vector(get_settings().embedding_dim),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )


class HandoffTicket(Base):
    """Human advisor escalation ticket created on handoff."""

    __tablename__ = "handoff_tickets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticket_ref: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    session_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    category: Mapped[str] = mapped_column(String(64), nullable=False)
    reason: Mapped[str] = mapped_column(String(255), nullable=False)
    best_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    webhook_status: Mapped[str] = mapped_column(String(32), nullable=False)
    webhook_response_code: Mapped[int | None] = mapped_column(Integer, nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="open")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )


class EvalRun(Base):
    """Persisted evaluation suite run metrics and tuning metadata."""

    __tablename__ = "eval_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    embedding_model: Mapped[str] = mapped_column(String(128), nullable=False)
    chunk_size: Mapped[int] = mapped_column(Integer, nullable=False)
    top_k: Mapped[int] = mapped_column(Integer, nullable=False)
    min_score: Mapped[float] = mapped_column(Float, nullable=False)
    total_cases: Mapped[int] = mapped_column(Integer, nullable=False)
    retrieval_hit_rate: Mapped[float] = mapped_column(Float, nullable=False)
    answer_correctness: Mapped[float] = mapped_column(Float, nullable=False)
    faithfulness: Mapped[float] = mapped_column(Float, nullable=False)
    guardrail_accuracy: Mapped[float] = mapped_column(Float, nullable=False)
    hallucination_rate: Mapped[float] = mapped_column(Float, nullable=False)
    avg_latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    cost_per_100_usd: Mapped[float] = mapped_column(Float, nullable=False)
    passed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    details_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )


@dataclass(frozen=True)
class ChunkUpsertRecord:
    """Payload representing a single chunk ready for database persistence."""

    doc_id: str
    doc_title: str
    section_heading: str
    source_path: str
    chunk_index: int
    content: str
    content_hash: str
    metadata_json: dict[str, Any]
    embedding: list[float]


def normalize_database_url(database_url: str) -> str:
    """Normalize PostgreSQL URL to psycopg v3 driver and escape password characters."""
    url = database_url.strip()
    if url.startswith("postgres://"):
        url = "postgresql+psycopg://" + url[len("postgres://") :]
    elif url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url[len("postgresql://") :]

    if "://" not in url or "@" not in url:
        return url

    scheme, rest = url.split("://", 1)
    userinfo, hostpart = rest.rsplit("@", 1)
    if ":" not in userinfo:
        return f"{scheme}://{userinfo}@{hostpart}"

    user, password = userinfo.split(":", 1)
    encoded_user = quote(unquote(user), safe="")
    encoded_password = quote(unquote(password), safe="")
    return f"{scheme}://{encoded_user}:{encoded_password}@{hostpart}"


@lru_cache(maxsize=4)
def _cached_engine(normalized_url: str) -> Engine:
    return create_engine(
        normalized_url,
        pool_pre_ping=True,
        pool_size=3,
        max_overflow=2,
    )


def create_db_engine(settings: Settings | None = None) -> Engine:
    """Return a pooled SQLAlchemy engine configured for Supabase PostgreSQL."""
    cfg = settings or get_settings()
    raw_url = cfg.validate_database_url()
    normalized_url = normalize_database_url(raw_url)
    return _cached_engine(normalized_url)


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Create a session factory bound to the given engine."""
    return sessionmaker(bind=engine, autoflush=False, autocommit=False)


def init_db(engine: Engine) -> None:
    """Enable pgvector extension, create tables, and ensure cosine HNSW index exists."""
    dim = get_settings().embedding_dim
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(bind=engine)
    with engine.begin() as conn:
        conn.execute(
            text(
                "ALTER TABLE conversation_logs "
                "ADD COLUMN IF NOT EXISTS feedback INTEGER"
            )
        )
        conn.execute(
            text(
                "ALTER TABLE conversation_logs "
                f"ADD COLUMN IF NOT EXISTS question_embedding vector({dim})"
            )
        )
        conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_document_chunks_embedding_cosine "
                "ON document_chunks USING hnsw (embedding vector_cosine_ops)"
            )
        )
        for table_name in (
            "document_chunks",
            "conversation_logs",
            "handoff_tickets",
            "eval_runs",
        ):
            conn.execute(
                text(f"ALTER TABLE {table_name} ENABLE ROW LEVEL SECURITY")
            )


def check_db_connection(engine: Engine) -> bool:
    """Verify database connectivity and pgvector availability."""
    with engine.connect() as conn:
        result = conn.execute(text("SELECT 1")).scalar()
    return result == 1


def is_document_unchanged(
    session: Session,
    source_path: str,
    content_hashes: list[str],
) -> bool:
    """Return True if stored chunk hashes for source_path match content_hashes."""
    existing_hashes = list(
        session.execute(
            select(DocumentChunk.content_hash)
            .where(DocumentChunk.source_path == source_path)
            .order_by(DocumentChunk.chunk_index)
        ).scalars()
    )
    return bool(existing_hashes) and existing_hashes == content_hashes


def upsert_document_chunks(
    session: Session,
    source_path: str,
    records: list[ChunkUpsertRecord],
) -> tuple[int, bool]:
    """Replace chunks for a document source only if its content changed.

    Returns a tuple of (chunks_written, skipped_unchanged).
    """
    new_hashes = [record.content_hash for record in records]
    if is_document_unchanged(session, source_path, new_hashes):
        return 0, True

    session.execute(delete(DocumentChunk).where(DocumentChunk.source_path == source_path))
    for record in records:
        session.add(
            DocumentChunk(
                doc_id=record.doc_id,
                doc_title=record.doc_title,
                section_heading=record.section_heading,
                source_path=record.source_path,
                chunk_index=record.chunk_index,
                content=record.content,
                content_hash=record.content_hash,
                metadata_json=record.metadata_json,
                embedding=record.embedding,
            )
        )
    return len(records), False


def fetch_all_chunks(session: Session) -> list[DocumentChunk]:
    """Return all stored document chunks for lexical BM25 scoring."""
    rows = session.execute(select(DocumentChunk)).scalars()
    if rows is None:
        return []
    return list(rows)


def search_similar_chunks(
    session: Session,
    query_embedding: list[float],
    top_k: int = 4,
) -> list[tuple[DocumentChunk, float]]:
    """Return top-k document chunks ordered by cosine similarity score."""
    distance_expr = DocumentChunk.embedding.cosine_distance(query_embedding).label("distance")
    stmt = (
        select(DocumentChunk, distance_expr)
        .order_by(distance_expr.asc())
        .limit(top_k)
    )
    rows = session.execute(stmt).all()
    results: list[tuple[DocumentChunk, float]] = []
    for chunk, distance in rows:
        similarity = max(0.0, min(1.0, 1.0 - float(distance)))
        results.append((chunk, similarity))
    return results


def create_conversation_log(
    session: Session,
    *,
    session_id: str,
    question: str,
    category: str,
    scores: list[float],
    best_score: float | None,
    answer: str,
    sources: list[dict[str, Any]],
    latency_ms: int,
    tokens_used: int,
    handed_off: bool,
    handoff_reason: str | None = None,
    output_guard_passed: bool | None = None,
    question_embedding: list[float] | None = None,
) -> ConversationLog:
    """Persist a masked conversation turn in PostgreSQL."""
    entry = ConversationLog(
        session_id=session_id,
        question=question,
        category=category,
        scores_json=scores,
        best_score=best_score,
        answer=answer,
        sources_json=sources,
        latency_ms=latency_ms,
        tokens_used=tokens_used,
        handed_off=handed_off,
        handoff_reason=handoff_reason,
        output_guard_passed=output_guard_passed,
        question_embedding=question_embedding,
    )
    session.add(entry)
    return entry


def create_handoff_ticket(
    session: Session,
    *,
    ticket_ref: str,
    session_id: str,
    question: str,
    category: str,
    reason: str,
    best_score: float | None,
    webhook_status: str,
    webhook_response_code: int | None = None,
) -> HandoffTicket:
    """Persist an advisor escalation ticket in PostgreSQL."""
    ticket = HandoffTicket(
        ticket_ref=ticket_ref,
        session_id=session_id,
        question=question,
        category=category,
        reason=reason,
        best_score=best_score,
        webhook_status=webhook_status,
        webhook_response_code=webhook_response_code,
    )
    session.add(ticket)
    return ticket


def create_eval_run(
    session: Session,
    *,
    run_id: str,
    model_name: str,
    embedding_model: str,
    chunk_size: int,
    top_k: int,
    min_score: float,
    total_cases: int,
    retrieval_hit_rate: float,
    answer_correctness: float,
    faithfulness: float,
    guardrail_accuracy: float,
    hallucination_rate: float,
    avg_latency_ms: float,
    cost_per_100_usd: float,
    passed: bool,
    details_json: dict[str, Any],
) -> EvalRun:
    """Persist an evaluation run summary in PostgreSQL."""
    eval_run = EvalRun(
        run_id=run_id,
        model_name=model_name,
        embedding_model=embedding_model,
        chunk_size=chunk_size,
        top_k=top_k,
        min_score=min_score,
        total_cases=total_cases,
        retrieval_hit_rate=retrieval_hit_rate,
        answer_correctness=answer_correctness,
        faithfulness=faithfulness,
        guardrail_accuracy=guardrail_accuracy,
        hallucination_rate=hallucination_rate,
        avg_latency_ms=avg_latency_ms,
        cost_per_100_usd=cost_per_100_usd,
        passed=passed,
        details_json=details_json,
    )
    session.add(eval_run)
    return eval_run


def update_conversation_feedback(
    session: Session,
    *,
    conversation_id: int,
    rating: int,
) -> ConversationLog | None:
    """Record thumbs-up (1) or thumbs-down (-1) feedback on a conversation turn."""
    entry = session.get(ConversationLog, conversation_id)
    if entry is None:
        return None
    entry.feedback = rating
    return entry


def update_handoff_ticket_status(
    session: Session,
    *,
    ticket_ref: str,
    status: str,
) -> HandoffTicket | None:
    """Update the workflow status of an advisor handoff ticket."""
    ticket = session.execute(
        select(HandoffTicket).where(HandoffTicket.ticket_ref == ticket_ref)
    ).scalar_one_or_none()
    if ticket is None:
        return None
    ticket.status = status
    return ticket
