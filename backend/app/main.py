"""FastAPI application exposing FundDesk AI support and admin endpoints."""

from collections import defaultdict
from collections.abc import AsyncGenerator, Generator
from contextlib import asynccontextmanager
import hmac
import re
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.agent import handle_chat_message
from app.config import Settings, get_settings
from app.db import (
    ConversationLog,
    EvalRun,
    create_db_engine,
    create_session_factory,
    init_db,
    update_conversation_feedback,
)
from app.embeddings import get_embedding_client
from app.ingest import ingest_directory


class ChatRequest(BaseModel):
    """Incoming chat message payload."""

    session_id: str = Field(..., min_length=1, max_length=128)
    message: str = Field(..., min_length=1, max_length=4000)


class SourceOut(BaseModel):
    """Source document citation included in a chat response."""

    doc_title: str
    source_path: str
    section_heading: str
    score: float


class ChatResponse(BaseModel):
    """Chat API response payload."""

    conversation_id: int | None = None
    session_id: str
    answer: str
    sources: list[SourceOut]
    category: str
    handed_off: bool
    ticket_ref: str | None = None
    best_score: float | None = None


class IngestResponse(BaseModel):
    """Document re-indexing summary payload."""

    files_discovered: int
    files_updated: int
    files_skipped: int
    chunks_written: int


class FeedbackRequest(BaseModel):
    """Thumbs-up (1) or thumbs-down (-1) feedback payload."""

    conversation_id: int = Field(..., gt=0)
    rating: Literal[1, -1]


class FeedbackResponse(BaseModel):
    """Feedback acknowledgement payload."""

    conversation_id: int
    rating: int


class UnansweredGroup(BaseModel):
    """Grouped unanswered/handed-off investor question summary."""

    question: str
    count: int
    latest_reason: str | None = None
    last_asked_at: str


class EvalRunOut(BaseModel):
    """Latest evaluation run summary for the admin dashboard."""

    run_id: str
    model_name: str
    embedding_model: str
    chunk_size: int
    top_k: int
    min_score: float
    total_cases: int
    retrieval_hit_rate: float
    answer_correctness: float
    faithfulness: float
    guardrail_accuracy: float
    hallucination_rate: float
    avg_latency_ms: float
    cost_per_100_usd: float
    passed: bool
    created_at: str


class AdminStatsResponse(BaseModel):
    """KPI summary, unanswered question groups, and latest eval run."""

    total_questions: int
    answered_pct: float
    handoff_pct: float
    avg_latency_ms: float
    thumbs_up_pct: float | None = None
    feedback_count: int
    top_unanswered: list[UnansweredGroup]
    latest_eval_run: EvalRunOut | None = None


class ConversationLogOut(BaseModel):
    """Single paginated conversation log record."""

    id: int
    session_id: str
    question: str
    category: str
    best_score: float | None = None
    answer: str
    sources: list[dict[str, Any]]
    latency_ms: int
    tokens_used: int
    handed_off: bool
    handoff_reason: str | None = None
    output_guard_passed: bool | None = None
    feedback: int | None = None
    created_at: str


class ConversationsResponse(BaseModel):
    """Paginated conversation log response."""

    total: int
    limit: int
    offset: int
    items: list[ConversationLogOut]


def get_db_session(
    settings: Settings = Depends(get_settings),
) -> Generator[Session, None, None]:
    """Yield a SQLAlchemy session bound to the configured Supabase database."""
    engine = create_db_engine(settings)
    session_factory = create_session_factory(engine)
    with session_factory() as session:
        yield session


def _normalize_question_key(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9\s]", "", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def _require_admin_key(
    x_admin_key: str | None,
    settings: Settings,
    *,
    required_even_if_unset: bool = False,
) -> None:
    """Validate X-Admin-Key header against configured ADMIN_API_KEY."""
    expected_key = settings.admin_api_key.strip()
    if not expected_key:
        if required_even_if_unset:
            raise HTTPException(
                status_code=503,
                detail="ADMIN_API_KEY is not configured on the server.",
            )
        return
    if not x_admin_key or not hmac.compare_digest(x_admin_key.strip(), expected_key):
        raise HTTPException(status_code=401, detail="Invalid or missing admin key.")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def app_lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
        if cfg.database_url.strip():
            engine = create_db_engine(cfg)
            init_db(engine)
        yield

    application = FastAPI(
        title="FundDesk AI Support API",
        version="0.3.0",
        lifespan=app_lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins_list(),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/health")
    def health() -> dict[str, str]:
        """Lightweight readiness check."""
        return {"status": "ok"}

    @application.post("/chat", response_model=ChatResponse)
    def chat(
        payload: ChatRequest,
        session: Session = Depends(get_db_session),
        app_settings: Settings = Depends(get_settings),
    ) -> ChatResponse:
        """Process an investor question through guardrails, RAG, and handoff."""
        if not payload.message.strip():
            raise HTTPException(status_code=422, detail="Message must not be empty.")

        result = handle_chat_message(
            session=session,
            session_id=payload.session_id.strip(),
            message=payload.message,
            settings=app_settings,
        )
        return ChatResponse(
            conversation_id=result.conversation_id,
            session_id=result.session_id,
            answer=result.answer,
            sources=[
                SourceOut(
                    doc_title=src.doc_title,
                    source_path=src.source_path,
                    section_heading=src.section_heading,
                    score=src.score,
                )
                for src in result.sources
            ],
            category=result.category,
            handed_off=result.handed_off,
            ticket_ref=result.ticket_ref,
            best_score=result.best_score,
        )

    @application.post("/ingest", response_model=IngestResponse)
    def trigger_ingest(
        x_admin_key: str | None = Header(default=None, alias="X-Admin-Key"),
        session: Session = Depends(get_db_session),
        app_settings: Settings = Depends(get_settings),
    ) -> IngestResponse:
        """Re-index backend/data/docs into pgvector (admin key required)."""
        _require_admin_key(x_admin_key, app_settings, required_even_if_unset=True)

        embedding_client = get_embedding_client(app_settings)
        summary = ingest_directory(
            session=session,
            embedding_client=embedding_client,
            docs_dir=app_settings.docs_dir,
            chunk_size=app_settings.chunk_size,
            chunk_overlap=app_settings.chunk_overlap,
        )
        return IngestResponse(
            files_discovered=summary.files_discovered,
            files_updated=summary.files_updated,
            files_skipped=summary.files_skipped,
            chunks_written=summary.chunks_written,
        )

    @application.post("/feedback", response_model=FeedbackResponse)
    def submit_feedback(
        payload: FeedbackRequest,
        session: Session = Depends(get_db_session),
    ) -> FeedbackResponse:
        """Record thumbs-up (1) or thumbs-down (-1) on a logged answer."""
        updated = update_conversation_feedback(
            session=session,
            conversation_id=payload.conversation_id,
            rating=payload.rating,
        )
        if updated is None:
            raise HTTPException(status_code=404, detail="Conversation log not found.")
        session.commit()
        return FeedbackResponse(
            conversation_id=payload.conversation_id,
            rating=payload.rating,
        )

    @application.get("/admin/stats", response_model=AdminStatsResponse)
    def admin_stats(
        x_admin_key: str | None = Header(default=None, alias="X-Admin-Key"),
        session: Session = Depends(get_db_session),
        app_settings: Settings = Depends(get_settings),
    ) -> AdminStatsResponse:
        """Return KPI totals, grouped unanswered questions, and latest eval run."""
        _require_admin_key(x_admin_key, app_settings)
        logs = list(
            session.execute(
                select(ConversationLog).order_by(ConversationLog.created_at.desc())
            ).scalars()
        )
        total_questions = len(logs)
        if total_questions == 0:
            answered_pct = 0.0
            handoff_pct = 0.0
            avg_latency_ms = 0.0
        else:
            handoff_count = sum(1 for row in logs if row.handed_off)
            answered_count = total_questions - handoff_count
            answered_pct = round((answered_count / total_questions) * 100.0, 1)
            handoff_pct = round((handoff_count / total_questions) * 100.0, 1)
            avg_latency_ms = round(
                sum(row.latency_ms for row in logs) / total_questions,
                1,
            )

        rated = [row for row in logs if row.feedback in (1, -1)]
        feedback_count = len(rated)
        thumbs_up_pct = (
            round((sum(1 for row in rated if row.feedback == 1) / feedback_count) * 100.0, 1)
            if feedback_count > 0
            else None
        )

        groups: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"question": "", "count": 0, "latest_reason": None, "last_asked_at": ""}
        )
        for row in logs:
            if not row.handed_off:
                continue
            key = _normalize_question_key(row.question) or row.question.strip()
            bucket = groups[key]
            if bucket["count"] == 0:
                bucket["question"] = row.question
                bucket["latest_reason"] = row.handoff_reason
                bucket["last_asked_at"] = row.created_at.isoformat()
            bucket["count"] += 1

        top_unanswered = [
            UnansweredGroup(**item)
            for item in sorted(
                groups.values(),
                key=lambda item: (-item["count"], item["last_asked_at"]),
            )[:10]
        ]

        latest_eval = session.execute(
            select(EvalRun).order_by(EvalRun.created_at.desc()).limit(1)
        ).scalar_one_or_none()
        latest_eval_out = (
            EvalRunOut(
                run_id=latest_eval.run_id,
                model_name=latest_eval.model_name,
                embedding_model=latest_eval.embedding_model,
                chunk_size=latest_eval.chunk_size,
                top_k=latest_eval.top_k,
                min_score=latest_eval.min_score,
                total_cases=latest_eval.total_cases,
                retrieval_hit_rate=latest_eval.retrieval_hit_rate,
                answer_correctness=latest_eval.answer_correctness,
                faithfulness=latest_eval.faithfulness,
                guardrail_accuracy=latest_eval.guardrail_accuracy,
                hallucination_rate=latest_eval.hallucination_rate,
                avg_latency_ms=latest_eval.avg_latency_ms,
                cost_per_100_usd=latest_eval.cost_per_100_usd,
                passed=latest_eval.passed,
                created_at=latest_eval.created_at.isoformat(),
            )
            if latest_eval is not None
            else None
        )

        return AdminStatsResponse(
            total_questions=total_questions,
            answered_pct=answered_pct,
            handoff_pct=handoff_pct,
            avg_latency_ms=avg_latency_ms,
            thumbs_up_pct=thumbs_up_pct,
            feedback_count=feedback_count,
            top_unanswered=top_unanswered,
            latest_eval_run=latest_eval_out,
        )

    @application.get("/admin/conversations", response_model=ConversationsResponse)
    def admin_conversations(
        limit: int = Query(default=20, ge=1, le=100),
        offset: int = Query(default=0, ge=0),
        category: str | None = Query(default=None),
        handed_off: bool | None = Query(default=None),
        x_admin_key: str | None = Header(default=None, alias="X-Admin-Key"),
        session: Session = Depends(get_db_session),
        app_settings: Settings = Depends(get_settings),
    ) -> ConversationsResponse:
        """Return paginated conversation logs with optional filters."""
        _require_admin_key(x_admin_key, app_settings)
        stmt = select(ConversationLog)
        count_stmt = select(func.count()).select_from(ConversationLog)

        if category:
            stmt = stmt.where(ConversationLog.category == category)
            count_stmt = count_stmt.where(ConversationLog.category == category)
        if handed_off is not None:
            stmt = stmt.where(ConversationLog.handed_off == handed_off)
            count_stmt = count_stmt.where(ConversationLog.handed_off == handed_off)

        total = int(session.execute(count_stmt).scalar_one())
        rows = list(
            session.execute(
                stmt.order_by(ConversationLog.id.desc()).limit(limit).offset(offset)
            ).scalars()
        )
        return ConversationsResponse(
            total=total,
            limit=limit,
            offset=offset,
            items=[
                ConversationLogOut(
                    id=row.id,
                    session_id=row.session_id,
                    question=row.question,
                    category=row.category,
                    best_score=row.best_score,
                    answer=row.answer,
                    sources=row.sources_json,
                    latency_ms=row.latency_ms,
                    tokens_used=row.tokens_used,
                    handed_off=row.handed_off,
                    handoff_reason=row.handoff_reason,
                    output_guard_passed=row.output_guard_passed,
                    feedback=row.feedback,
                    created_at=row.created_at.isoformat(),
                )
                for row in rows
            ],
        )

    return application


app = create_app()
