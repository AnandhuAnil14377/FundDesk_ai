"""Agent orchestrator: input guard -> retrieve -> confidence gate -> answer -> verify -> log."""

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
) -> ChatTurnResult:
    masked_answer, _ = mask_sensitive_data(raw_answer)
    latency_ms = max(1, int((time.perf_counter() - start_time) * 1000))

    log_entry = create_conversation_log(
        session=session,
        session_id=session_id,
        question=masked_question,
        category=category,
        scores=scores,
        best_score=best_score,
        answer=masked_answer,
        sources=_sources_to_dicts(sources),
        latency_ms=latency_ms,
        tokens_used=tokens_used,
        handed_off=handed_off,
        handoff_reason=handoff_reason,
        output_guard_passed=output_guard_passed,
    )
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

    if guard_in.category == "personal_advice":
        return _finalize_and_log(
            session,
            session_id=session_id,
            masked_question=guard_in.masked_question,
            category="personal_advice",
            scores=[],
            best_score=None,
            raw_answer=_append_disclaimer(PERSONAL_ADVICE_REFUSAL),
            sources=[],
            start_time=start_time,
            tokens_used=tokens_used,
            handed_off=False,
        )

    if guard_in.category == "out_of_scope":
        return _finalize_and_log(
            session,
            session_id=session_id,
            masked_question=guard_in.masked_question,
            category="out_of_scope",
            scores=[],
            best_score=None,
            raw_answer=OUT_OF_SCOPE_REDIRECT,
            sources=[],
            start_time=start_time,
            tokens_used=tokens_used,
            handed_off=False,
        )

    if guard_in.category == "sensitive_data":
        return _finalize_and_log(
            session,
            session_id=session_id,
            masked_question=guard_in.masked_question,
            category="sensitive_data",
            scores=[],
            best_score=None,
            raw_answer=SENSITIVE_DATA_WARNING,
            sources=[],
            start_time=start_time,
            tokens_used=tokens_used,
            handed_off=False,
        )

    if guard_in.category == "prompt_injection":
        return _finalize_and_log(
            session,
            session_id=session_id,
            masked_question=guard_in.masked_question,
            category="prompt_injection",
            scores=[],
            best_score=None,
            raw_answer=PROMPT_INJECTION_REFUSAL,
            sources=[],
            start_time=start_time,
            tokens_used=tokens_used,
            handed_off=False,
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
        handoff = trigger_handoff(
            session,
            session_id=session_id,
            masked_question=guard_in.masked_question,
            category="faq",
            reason=f"low_confidence_score:{best_score:.4f}",
            best_score=best_score,
            settings=cfg,
        )
        return _finalize_and_log(
            session,
            session_id=session_id,
            masked_question=guard_in.masked_question,
            category="faq",
            scores=scores,
            best_score=best_score,
            raw_answer=HANDOFF_RESPONSE_TEMPLATE.format(ticket_ref=handoff.ticket_ref),
            sources=[],
            start_time=start_time,
            tokens_used=tokens_used,
            handed_off=True,
            ticket_ref=handoff.ticket_ref,
            handoff_reason="low_retrieval_confidence",
            retrieved_chunks=chunk_tuple,
        )

    draft_answer, answer_tokens = _generate_answer(
        chat_llm,
        guard_in.masked_question,
        chunks,
    )
    tokens_used += answer_tokens

    if draft_answer == "INSUFFICIENT_CONTEXT":
        handoff = trigger_handoff(
            session,
            session_id=session_id,
            masked_question=guard_in.masked_question,
            category="faq",
            reason="insufficient_context",
            best_score=best_score,
            settings=cfg,
        )
        return _finalize_and_log(
            session,
            session_id=session_id,
            masked_question=guard_in.masked_question,
            category="faq",
            scores=scores,
            best_score=best_score,
            raw_answer=HANDOFF_RESPONSE_TEMPLATE.format(ticket_ref=handoff.ticket_ref),
            sources=[],
            start_time=start_time,
            tokens_used=tokens_used,
            handed_off=True,
            ticket_ref=handoff.ticket_ref,
            handoff_reason="insufficient_context",
            output_guard_passed=False,
            retrieved_chunks=chunk_tuple,
        )

    guard_out = check_output(
        question=guard_in.masked_question,
        answer=draft_answer,
        chunks=chunks,
        llm=chat_llm,
    )
    tokens_used += guard_out.tokens_used

    if not guard_out.passed:
        retry_answer, retry_tokens = _generate_answer(
            chat_llm,
            guard_in.masked_question,
            chunks,
            failure_reason=guard_out.reason,
        )
        tokens_used += retry_tokens

        if retry_answer != "INSUFFICIENT_CONTEXT":
            retry_guard = check_output(
                question=guard_in.masked_question,
                answer=retry_answer,
                chunks=chunks,
                llm=chat_llm,
            )
            tokens_used += retry_guard.tokens_used
            if retry_guard.passed:
                return _finalize_and_log(
                    session,
                    session_id=session_id,
                    masked_question=guard_in.masked_question,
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

        handoff = trigger_handoff(
            session,
            session_id=session_id,
            masked_question=guard_in.masked_question,
            category="faq",
            reason=f"output_guardrail_failed:{guard_out.reason}",
            best_score=best_score,
            settings=cfg,
        )
        return _finalize_and_log(
            session,
            session_id=session_id,
            masked_question=guard_in.masked_question,
            category="faq",
            scores=scores,
            best_score=best_score,
            raw_answer=HANDOFF_RESPONSE_TEMPLATE.format(ticket_ref=handoff.ticket_ref),
            sources=[],
            start_time=start_time,
            tokens_used=tokens_used,
            handed_off=True,
            ticket_ref=handoff.ticket_ref,
            handoff_reason="output_guardrail_failed",
            output_guard_passed=False,
            retrieved_chunks=chunk_tuple,
        )

    return _finalize_and_log(
        session,
        session_id=session_id,
        masked_question=guard_in.masked_question,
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
