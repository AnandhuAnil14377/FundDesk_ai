"""FastAPI application exposing FundDesk AI support and admin endpoints."""

from collections import defaultdict, deque
from collections.abc import AsyncGenerator, Generator, Iterator
from contextlib import asynccontextmanager
import hmac
import json
import logging
import threading
import time
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.agent import handle_chat_message, stream_chat_message
from app.clustering import cluster_unanswered_questions
from app.config import Settings, get_settings
from app.db import (
    ConversationLog,
    EvalRun,
    HandoffTicket,
    create_db_engine,
    create_session_factory,
    init_db,
    update_conversation_feedback,
    update_handoff_ticket_status,
)
from app.embeddings import EmbeddingClient, get_embedding_client
from app.ingest import ingest_directory

logger = logging.getLogger("funddesk.api")

_SESSION_ID_PATTERN = r"^[a-zA-Z0-9_-]{1,128}$"


class _SlidingWindowLimiter:
    """Thread-safe per-IP sliding-window rate limiter."""

    def __init__(self, max_requests: int, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, client_key: str) -> None:
        if self.max_requests <= 0:
            return
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._hits[client_key]
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                raise HTTPException(
                    status_code=429,
                    detail="Rate limit exceeded. Please wait a minute and try again.",
                )
            bucket.append(now)


class ChatRequest(BaseModel):
    """Incoming chat message payload."""

    session_id: str = Field(..., pattern=_SESSION_ID_PATTERN)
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
    session_id: str | None = Field(default=None, pattern=_SESSION_ID_PATTERN)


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
    variants: list[str] = Field(default_factory=list)
    clustering_method: str = "exact"


class HandoffTicketOut(BaseModel):
    """Advisor escalation ticket summary."""

    ticket_ref: str
    session_id: str
    question: str
    category: str
    reason: str
    best_score: float | None = None
    webhook_status: str
    webhook_response_code: int | None = None
    status: str
    created_at: str


class TicketsResponse(BaseModel):
    """Paginated handoff tickets response."""

    total: int
    items: list[HandoffTicketOut]


class TicketStatusUpdateRequest(BaseModel):
    """Payload for updating a handoff ticket workflow status."""

    status: Literal["open", "in_progress", "resolved"]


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


def _maybe_embedding_client(settings: Settings) -> EmbeddingClient | None:
    """Return configured embedding client when credentials exist, else None."""
    try:
        return get_embedding_client(settings)
    except ValueError:
        return None


def _format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    if forwarded:
        return forwarded
    return request.client.host if request.client else "unknown"


def _require_admin_key(
    x_admin_key: str | None,
    settings: Settings,
) -> None:
    """Fail-closed validation of X-Admin-Key against configured ADMIN_API_KEY."""
    expected_key = settings.admin_api_key.strip()
    if not expected_key:
        raise HTTPException(
            status_code=503,
            detail="ADMIN_API_KEY is not configured on the server.",
        )
    if not x_admin_key or not hmac.compare_digest(x_admin_key.strip(), expected_key):
        raise HTTPException(status_code=401, detail="Invalid or missing admin key.")


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    cfg = settings or get_settings()
    rate_limiter = _SlidingWindowLimiter(max_requests=cfg.rate_limit_per_minute)

    @asynccontextmanager
    async def app_lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
        if cfg.database_url.strip():
            engine = create_db_engine(cfg)
            init_db(engine)
        yield

    application = FastAPI(
        title="FundDesk AI Support API",
        version="0.3.1",
        lifespan=app_lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins_list(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
        allow_headers=["Content-Type", "X-Admin-Key"],
    )

    @application.middleware("http")
    async def add_security_headers(request: Request, call_next):  # type: ignore[no-untyped-def]
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        if request.url.path != "/health":
            response.headers["Cache-Control"] = "no-store"
        return response

    @application.exception_handler(Exception)
    async def safe_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error in FundDesk API: %s", type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error. Please try again shortly."},
        )

    @application.get("/health")
    def health() -> dict[str, str]:
        """Lightweight readiness check."""
        return {"status": "ok"}

    @application.post("/chat", response_model=ChatResponse)
    def chat(
        request: Request,
        payload: ChatRequest,
        session: Session = Depends(get_db_session),
        app_settings: Settings = Depends(get_settings),
    ) -> ChatResponse:
        """Process an investor question through guardrails, RAG, and handoff."""
        rate_limiter.check(_client_ip(request))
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

    @application.post("/chat/stream")
    def chat_stream(
        request: Request,
        payload: ChatRequest,
        session: Session = Depends(get_db_session),
        app_settings: Settings = Depends(get_settings),
    ) -> StreamingResponse:
        """Stream an investor chat response over Server-Sent Events (SSE)."""
        rate_limiter.check(_client_ip(request))
        if not payload.message.strip():
            raise HTTPException(status_code=422, detail="Message must not be empty.")

        cleaned_session_id = payload.session_id.strip()

        def event_generator() -> Iterator[str]:
            try:
                for stream_event in stream_chat_message(
                    session=session,
                    session_id=cleaned_session_id,
                    message=payload.message,
                    settings=app_settings,
                ):
                    yield _format_sse(stream_event.event, stream_event.data)
            except Exception as exc:
                logger.exception("Unhandled error in /chat/stream: %s", type(exc).__name__)
                yield _format_sse(
                    "error",
                    {"detail": "Internal server error. Please try again shortly."},
                )

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @application.post("/ingest", response_model=IngestResponse)
    def trigger_ingest(
        x_admin_key: str | None = Header(default=None, alias="X-Admin-Key"),
        session: Session = Depends(get_db_session),
        app_settings: Settings = Depends(get_settings),
    ) -> IngestResponse:
        """Re-index backend/data/docs into pgvector (admin key required)."""
        _require_admin_key(x_admin_key, app_settings)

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
        request: Request,
        payload: FeedbackRequest,
        session: Session = Depends(get_db_session),
    ) -> FeedbackResponse:
        """Record thumbs-up (1) or thumbs-down (-1) on a logged answer."""
        rate_limiter.check(_client_ip(request))
        entry = session.get(ConversationLog, payload.conversation_id)
        if entry is None:
            raise HTTPException(status_code=404, detail="Conversation log not found.")
        if payload.session_id is not None and entry.session_id != payload.session_id:
            raise HTTPException(status_code=403, detail="Session mismatch for feedback.")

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

        handed_off_logs = [row for row in logs if row.handed_off]
        needs_fallback_embed = len(handed_off_logs) >= 2 and any(
            getattr(row, "question_embedding", None) is None
            for row in handed_off_logs
        )
        embed_client = (
            _maybe_embedding_client(app_settings) if needs_fallback_embed else None
        )
        clusters = cluster_unanswered_questions(
            logs,
            embedding_client=embed_client,
            similarity_threshold=app_settings.unanswered_cluster_threshold,
            limit=10,
        )
        top_unanswered = [
            UnansweredGroup(
                question=cluster.question,
                count=cluster.count,
                latest_reason=cluster.latest_reason,
                last_asked_at=cluster.last_asked_at,
                variants=cluster.variants,
                clustering_method=cluster.clustering_method,
            )
            for cluster in clusters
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

    @application.get("/admin/tickets", response_model=TicketsResponse)
    def admin_tickets(
        limit: int = Query(default=20, ge=1, le=100),
        status: Literal["open", "in_progress", "resolved"] | None = Query(default=None),
        x_admin_key: str | None = Header(default=None, alias="X-Admin-Key"),
        session: Session = Depends(get_db_session),
        app_settings: Settings = Depends(get_settings),
    ) -> TicketsResponse:
        """Return advisor handoff tickets ordered newest-first."""
        _require_admin_key(x_admin_key, app_settings)

        stmt = select(HandoffTicket)
        count_stmt = select(func.count()).select_from(HandoffTicket)
        if status:
            stmt = stmt.where(HandoffTicket.status == status)
            count_stmt = count_stmt.where(HandoffTicket.status == status)

        total = int(session.execute(count_stmt).scalar_one())
        rows = list(
            session.execute(
                stmt.order_by(HandoffTicket.id.desc()).limit(limit)
            ).scalars()
        )
        return TicketsResponse(
            total=total,
            items=[
                HandoffTicketOut(
                    ticket_ref=row.ticket_ref,
                    session_id=row.session_id,
                    question=row.question,
                    category=row.category,
                    reason=row.reason,
                    best_score=row.best_score,
                    webhook_status=row.webhook_status,
                    webhook_response_code=row.webhook_response_code,
                    status=row.status,
                    created_at=row.created_at.isoformat(),
                )
                for row in rows
            ],
        )

    @application.patch("/admin/tickets/{ticket_ref}", response_model=HandoffTicketOut)
    def update_ticket_status(
        ticket_ref: str,
        payload: TicketStatusUpdateRequest,
        x_admin_key: str | None = Header(default=None, alias="X-Admin-Key"),
        session: Session = Depends(get_db_session),
        app_settings: Settings = Depends(get_settings),
    ) -> HandoffTicketOut:
        """Update handoff ticket status (open, in_progress, resolved)."""
        _require_admin_key(x_admin_key, app_settings)

        updated = update_handoff_ticket_status(
            session=session,
            ticket_ref=ticket_ref.strip().upper(),
            status=payload.status,
        )
        if updated is None:
            raise HTTPException(status_code=404, detail="Handoff ticket not found.")
        session.commit()
        return HandoffTicketOut(
            ticket_ref=updated.ticket_ref,
            session_id=updated.session_id,
            question=updated.question,
            category=updated.category,
            reason=updated.reason,
            best_score=updated.best_score,
            webhook_status=updated.webhook_status,
            webhook_response_code=updated.webhook_response_code,
            status=updated.status,
            created_at=updated.created_at.isoformat(),
        )

    return application


app = create_app()
