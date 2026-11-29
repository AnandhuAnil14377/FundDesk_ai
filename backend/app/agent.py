"""Agent orchestrator: input guard -> retrieve -> confidence gate -> answer -> verify -> log."""

from collections.abc import Iterator
from dataclasses import dataclass
import time
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db import create_conversation_log
from app.embeddings import EmbeddingClient, get_embedding_client
from app.guardrails import (
    GuardCategory,
    check_output,
    classify_input,
    format_chunks_for_prompt,
    mask_sensitive_data,
)
from app.handoff import trigger_handoff
from app.llm import get_chat_llm
from app.prompts import (
    HANDOFF_RESPONSE_TEMPLATE,
    INVESTMENT_DISCLAIMER,
    OUT_OF_SCOPE_REDIRECT,
    PERSONAL_ADVICE_REFUSAL,
    PROMPT_INJECTION_REFUSAL,
    RAG_ANSWER_SYSTEM_PROMPT,
    RAG_ANSWER_USER_TEMPLATE,
    RAG_REGENERATE_ADDENDUM,
    SENSITIVE_DATA_WARNING,
)
from app.retriever import RetrievedChunk, retrieve_from_session


@dataclass(frozen=True)
class SourceCitation:
    """Source document metadata returned with a chat answer."""

    doc_title: str
    source_path: str
    section_heading: str
    score: float


@dataclass(frozen=True)
class ChatTurnResult:
    """Structured result returned by the agent for a single user message."""

    session_id: str
    answer: str
    sources: list[SourceCitation]
    category: GuardCategory
    handed_off: bool
    conversation_id: int | None = None
    ticket_ref: str | None = None
    best_score: float | None = None
    latency_ms: int = 0
    tokens_used: int = 0
    retrieved_chunks: tuple[RetrievedChunk, ...] = ()


@dataclass(frozen=True)
class StreamEvent:
    """Single Server-Sent Event emitted by stream_chat_message."""

    event: str
    data: dict[str, Any]


_INSUFFICIENT_PREFIX = "INSUFFICIENT_CONTEXT"

_STATIC_CATEGORY_ANSWERS: dict[str, tuple[str, bool]] = {
    "personal_advice": (PERSONAL_ADVICE_REFUSAL, True),
    "out_of_scope": (OUT_OF_SCOPE_REDIRECT, False),
    "sensitive_data": (SENSITIVE_DATA_WARNING, False),
    "prompt_injection": (PROMPT_INJECTION_REFUSAL, False),
}


def _safe_query_embedding(
    embed_client: EmbeddingClient,
    text: str,
) -> list[float] | None:
    try:
        vec = embed_client.embed_query(text)
        return [float(v) for v in vec] if vec is not None and len(vec) > 0 else None
    except Exception:
        return None


def _turn_result_payload(result: ChatTurnResult) -> dict[str, Any]:
    return {
        "conversation_id": result.conversation_id,
        "session_id": result.session_id,
        "answer": result.answer,
        "sources": _sources_to_dicts(result.sources),
        "category": result.category,
        "handed_off": result.handed_off,
        "ticket_ref": result.ticket_ref,
        "best_score": result.best_score,
    }


def _extract_tokens(response: object) -> int:
    usage = getattr(response, "usage_metadata", None)
    if isinstance(usage, dict):
        total = usage.get("total_tokens")
        if isinstance(total, int):
            return total
        return int(usage.get("input_tokens", 0)) + int(usage.get("output_tokens", 0))
    return 0


def _append_disclaimer(answer: str) -> str:
    cleaned = answer.strip()
    if INVESTMENT_DISCLAIMER in cleaned:
        return cleaned
    return f"{cleaned}\n\n*{INVESTMENT_DISCLAIMER}*"


def _chunks_to_sources(chunks: list[RetrievedChunk]) -> list[SourceCitation]:
    seen: set[tuple[str, str]] = set()
    citations: list[SourceCitation] = []
    for chunk in chunks:
        key = (chunk.source_path, chunk.section_heading)
        if key in seen:
            continue
        seen.add(key)
        citations.append(
            SourceCitation(
                doc_title=chunk.doc_title,
                source_path=chunk.source_path,
                section_heading=chunk.section_heading,
                score=chunk.score,
            )
        )
    return citations


def _sources_to_dicts(sources: list[SourceCitation]) -> list[dict[str, Any]]:
    return [
        {
            "doc_title": src.doc_title,
            "source_path": src.source_path,
            "section_heading": src.section_heading,
            "score": src.score,
        }
        for src in sources
    ]


def _generate_answer(
    llm: BaseChatModel,
    question: str,
    chunks: list[RetrievedChunk],
    failure_reason: str | None = None,
) -> tuple[str, int]:
    context = format_chunks_for_prompt(chunks)
    system_prompt = RAG_ANSWER_SYSTEM_PROMPT
    if failure_reason:
        system_prompt += RAG_REGENERATE_ADDENDUM.format(failure_reason=failure_reason)

    response = llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(
                content=RAG_ANSWER_USER_TEMPLATE.format(
                    context=context,
                    question=question,
                )
            ),
        ]
    )
    return str(response.content).strip(), _extract_tokens(response)


def _chunk_text(chunk: object) -> str:
    content = getattr(chunk, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(str(item))
        return "".join(parts)
    return str(content)


def _stream_answer_chunks(
    llm: BaseChatModel,
    question: str,
    chunks: list[RetrievedChunk],
) -> Iterator[tuple[str, int]]:
    context = format_chunks_for_prompt(chunks)
    messages = [
        SystemMessage(content=RAG_ANSWER_SYSTEM_PROMPT),
        HumanMessage(
            content=RAG_ANSWER_USER_TEMPLATE.format(
                context=context,
                question=question,
            )
        ),
    ]
    if hasattr(llm, "stream"):
        for part in llm.stream(messages):
            yield _chunk_text(part), _extract_tokens(part)
        return
    response = llm.invoke(messages)
    yield _chunk_text(response), _extract_tokens(response)


def _finalize_and_log(
    session: Session,
    *,
    session_id: str,
    masked_question: str,
    category: GuardCategory,
    scores: list[float],
    best_score: float | None,
    raw_answer: str,
    sources: list[SourceCitation],
    start_time: float,
    tokens_used: int,
    handed_off: bool,
    ticket_ref: str | None = None,
    handoff_reason: str | None = None,
    output_guard_passed: bool | None = None,
    retrieved_chunks: tuple[RetrievedChunk, ...] = (),
    question_embedding: list[float] | None = None,
) -> ChatTurnResult:
    masked_answer, _ = mask_sensitive_data(raw_answer)
    latency_ms = max(1, int((time.perf_counter() - start_time) * 1000))

    log_kwargs: dict[str, Any] = {
        "session_id": session_id,
        "question": masked_question,
        "category": category,
        "scores": scores,
        "best_score": best_score,
        "answer": masked_answer,
        "sources": _sources_to_dicts(sources),
        "latency_ms": latency_ms,
        "tokens_used": tokens_used,
        "handed_off": handed_off,
        "handoff_reason": handoff_reason,
        "output_guard_passed": output_guard_passed,
    }
    if question_embedding is not None:
        log_kwargs["question_embedding"] = question_embedding

    log_entry = create_conversation_log(session=session, **log_kwargs)
    session.commit()

    return ChatTurnResult(
        session_id=session_id,
        answer=masked_answer,
        sources=sources,
        category=category,
        handed_off=handed_off,
        conversation_id=getattr(log_entry, "id", None),
        ticket_ref=ticket_ref,
        best_score=best_score,
        latency_ms=latency_ms,
        tokens_used=tokens_used,
        retrieved_chunks=retrieved_chunks,
    )


def _handle_non_faq_category(
    session: Session,
    *,
    session_id: str,
    masked_question: str,
    category: GuardCategory,
    start_time: float,
    tokens_used: int,
) -> ChatTurnResult:
    template, include_disclaimer = _STATIC_CATEGORY_ANSWERS[category]
    raw_answer = _append_disclaimer(template) if include_disclaimer else template
    return _finalize_and_log(
        session,
        session_id=session_id,
        masked_question=masked_question,
        category=category,
        scores=[],
        best_score=None,
        raw_answer=raw_answer,
        sources=[],
        start_time=start_time,
        tokens_used=tokens_used,
        handed_off=False,
    )


def _perform_handoff_and_log(
    session: Session,
    *,
    session_id: str,
    masked_question: str,
    embed_client: EmbeddingClient,
    cfg: Settings,
    scores: list[float],
    best_score: float,
    ticket_reason: str,
    log_reason: str,
    start_time: float,
    tokens_used: int,
    output_guard_passed: bool | None,
    retrieved_chunks: tuple[RetrievedChunk, ...],
) -> ChatTurnResult:
    handoff = trigger_handoff(
        session,
        session_id=session_id,
        masked_question=masked_question,
        category="faq",
        reason=ticket_reason,
        best_score=best_score,
        settings=cfg,
    )
    q_embedding = _safe_query_embedding(embed_client, masked_question)
    return _finalize_and_log(
        session,
        session_id=session_id,
        masked_question=masked_question,
        category="faq",
        scores=scores,
        best_score=best_score,
        raw_answer=HANDOFF_RESPONSE_TEMPLATE.format(ticket_ref=handoff.ticket_ref),
        sources=[],
        start_time=start_time,
        tokens_used=tokens_used,
        handed_off=True,
        ticket_ref=handoff.ticket_ref,
        handoff_reason=log_reason,
        output_guard_passed=output_guard_passed,
        retrieved_chunks=retrieved_chunks,
        question_embedding=q_embedding,
    )


def _verify_or_retry_answer(
    session: Session,
    *,
    session_id: str,
    masked_question: str,
    draft_answer: str,
    chunks: list[RetrievedChunk],
    scores: list[float],
    best_score: float,
    sources: list[SourceCitation],
    chunk_tuple: tuple[RetrievedChunk, ...],
    chat_llm: BaseChatModel,
    embed_client: EmbeddingClient,
    cfg: Settings,
    start_time: float,
    tokens_used: int,
) -> ChatTurnResult:
    if draft_answer.strip() == _INSUFFICIENT_PREFIX:
        return _perform_handoff_and_log(
            session,
            session_id=session_id,
            masked_question=masked_question,
            embed_client=embed_client,
            cfg=cfg,
            scores=scores,
            best_score=best_score,
            ticket_reason="insufficient_context",
            log_reason="insufficient_context",
            start_time=start_time,
            tokens_used=tokens_used,
            output_guard_passed=False,
            retrieved_chunks=chunk_tuple,
        )

    guard_out = check_output(
        question=masked_question,
        answer=draft_answer,
        chunks=chunks,
        llm=chat_llm,
    )
    tokens_used += guard_out.tokens_used

    if guard_out.passed:
        return _finalize_and_log(
            session,
            session_id=session_id,
            masked_question=masked_question,
            category="faq",
            scores=scores,
            best_score=best_score,
            raw_answer=_append_disclaimer(draft_answer),
            sources=sources,
            start_time=start_time,
            tokens_used=tokens_used,
            handed_off=False,
            output_guard_passed=True,
            retrieved_chunks=chunk_tuple,
        )

    retry_answer, retry_tokens = _generate_answer(
        chat_llm,
        masked_question,
        chunks,
        failure_reason=guard_out.reason,
    )
    tokens_used += retry_tokens

    if retry_answer.strip() != _INSUFFICIENT_PREFIX:
        retry_guard = check_output(
            question=masked_question,
            answer=retry_answer,
            chunks=chunks,
            llm=chat_llm,
        )
        tokens_used += retry_guard.tokens_used
        if retry_guard.passed:
            return _finalize_and_log(
                session,
                session_id=session_id,
                masked_question=masked_question,
                category="faq",
                scores=scores,
                best_score=best_score,
                raw_answer=_append_disclaimer(retry_answer),
                sources=sources,
                start_time=start_time,
                tokens_used=tokens_used,
                handed_off=False,
                output_guard_passed=True,
                retrieved_chunks=chunk_tuple,
            )

    return _perform_handoff_and_log(
        session,
        session_id=session_id,
        masked_question=masked_question,
        embed_client=embed_client,
        cfg=cfg,
        scores=scores,
        best_score=best_score,
        ticket_reason=f"output_guardrail_failed:{guard_out.reason}",
        log_reason="output_guardrail_failed",
        start_time=start_time,
        tokens_used=tokens_used,
        output_guard_passed=False,
        retrieved_chunks=chunk_tuple,
    )


def handle_chat_message(
    session: Session,
    *,
    session_id: str,
    message: str,
    settings: Settings | None = None,
    embedding_client: EmbeddingClient | None = None,
    llm: BaseChatModel | None = None,
) -> ChatTurnResult:
    """Process one user message through guardrails, retrieval, generation, and logging."""
    start_time = time.perf_counter()
    cfg = settings or get_settings()
    chat_llm = llm or get_chat_llm(cfg)
    embed_client = embedding_client or get_embedding_client(cfg)

    guard_in = classify_input(message, llm=chat_llm)
    tokens_used = guard_in.tokens_used

    if guard_in.category != "faq":
        return _handle_non_faq_category(
            session,
            session_id=session_id,
            masked_question=guard_in.masked_question,
            category=guard_in.category,
            start_time=start_time,
            tokens_used=tokens_used,
        )

    chunks = retrieve_from_session(
        session=session,
        embedding_client=embed_client,
        question=guard_in.masked_question,
        top_k=cfg.top_k,
    )
    chunk_tuple = tuple(chunks)
    scores = [chunk.score for chunk in chunks]
    best_score = max(scores) if scores else 0.0
    sources = _chunks_to_sources(chunks)

    if not chunks or best_score < cfg.min_score:
        return _perform_handoff_and_log(
            session,
            session_id=session_id,
            masked_question=guard_in.masked_question,
            embed_client=embed_client,
            cfg=cfg,
            scores=scores,
            best_score=best_score,
            ticket_reason=f"low_confidence_score:{best_score:.4f}",
            log_reason="low_retrieval_confidence",
            start_time=start_time,
            tokens_used=tokens_used,
            output_guard_passed=None,
            retrieved_chunks=chunk_tuple,
        )

    draft_answer, answer_tokens = _generate_answer(
        chat_llm,
        guard_in.masked_question,
        chunks,
    )
    tokens_used += answer_tokens

    return _verify_or_retry_answer(
        session,
        session_id=session_id,
        masked_question=guard_in.masked_question,
        draft_answer=draft_answer,
        chunks=chunks,
        scores=scores,
        best_score=best_score,
        sources=sources,
        chunk_tuple=chunk_tuple,
        chat_llm=chat_llm,
        embed_client=embed_client,
        cfg=cfg,
        start_time=start_time,
        tokens_used=tokens_used,
    )


def stream_chat_message(
    session: Session,
    *,
    session_id: str,
    message: str,
    settings: Settings | None = None,
    embedding_client: EmbeddingClient | None = None,
    llm: BaseChatModel | None = None,
) -> Iterator[StreamEvent]:
    """Stream tokens over SSE after input guardrails and confidence gate pass."""
    start_time = time.perf_counter()
    cfg = settings or get_settings()
    chat_llm = llm or get_chat_llm(cfg)
    embed_client = embedding_client or get_embedding_client(cfg)

    yield StreamEvent(event="status", data={"stage": "guardrails"})
    guard_in = classify_input(message, llm=chat_llm)
    tokens_used = guard_in.tokens_used

    if guard_in.category != "faq":
        result = _handle_non_faq_category(
            session,
            session_id=session_id,
            masked_question=guard_in.masked_question,
            category=guard_in.category,
            start_time=start_time,
            tokens_used=tokens_used,
        )
        yield StreamEvent(event="token", data={"delta": result.answer})
        yield StreamEvent(event="done", data=_turn_result_payload(result))
        return

    yield StreamEvent(event="status", data={"stage": "retrieving"})
    chunks = retrieve_from_session(
        session=session,
        embedding_client=embed_client,
        question=guard_in.masked_question,
        top_k=cfg.top_k,
    )
    chunk_tuple = tuple(chunks)
    scores = [chunk.score for chunk in chunks]
    best_score = max(scores) if scores else 0.0
    sources = _chunks_to_sources(chunks)

    if not chunks or best_score < cfg.min_score:
        result = _perform_handoff_and_log(
            session,
            session_id=session_id,
            masked_question=guard_in.masked_question,
            embed_client=embed_client,
            cfg=cfg,
            scores=scores,
            best_score=best_score,
            ticket_reason=f"low_confidence_score:{best_score:.4f}",
            log_reason="low_retrieval_confidence",
            start_time=start_time,
            tokens_used=tokens_used,
            output_guard_passed=None,
            retrieved_chunks=chunk_tuple,
        )
        yield StreamEvent(event="token", data={"delta": result.answer})
        yield StreamEvent(event="done", data=_turn_result_payload(result))
        return

    yield StreamEvent(event="status", data={"stage": "generating"})
    draft_parts: list[str] = []
    prefix_buffer = ""
    flushed_prefix = False

    for delta, chunk_tokens in _stream_answer_chunks(
        chat_llm,
        guard_in.masked_question,
        chunks,
    ):
        tokens_used += chunk_tokens
        if not delta:
            continue
        draft_parts.append(delta)
        if flushed_prefix:
            yield StreamEvent(event="token", data={"delta": delta})
            continue

        prefix_buffer += delta
        stripped_prefix = prefix_buffer.lstrip()
        if not _INSUFFICIENT_PREFIX.startswith(stripped_prefix) and (
            len(stripped_prefix) >= len(_INSUFFICIENT_PREFIX)
            or not stripped_prefix.startswith("INSUFFICIENT")
        ):
            flushed_prefix = True
            yield StreamEvent(event="token", data={"delta": prefix_buffer})
            prefix_buffer = ""

    draft_answer = "".join(draft_parts).strip()
    if not flushed_prefix and prefix_buffer and draft_answer != _INSUFFICIENT_PREFIX:
        yield StreamEvent(event="token", data={"delta": prefix_buffer})

    yield StreamEvent(event="status", data={"stage": "verifying"})
    result = _verify_or_retry_answer(
        session,
        session_id=session_id,
        masked_question=guard_in.masked_question,
        draft_answer=draft_answer,
        chunks=chunks,
        scores=scores,
        best_score=best_score,
        sources=sources,
        chunk_tuple=chunk_tuple,
        chat_llm=chat_llm,
        embed_client=embed_client,
        cfg=cfg,
        start_time=start_time,
        tokens_used=tokens_used,
    )

    if draft_answer == _INSUFFICIENT_PREFIX:
        yield StreamEvent(event="token", data={"delta": result.answer})
    elif result.answer != draft_answer:
        yield StreamEvent(event="replace", data={"answer": result.answer})

    yield StreamEvent(event="done", data=_turn_result_payload(result))
