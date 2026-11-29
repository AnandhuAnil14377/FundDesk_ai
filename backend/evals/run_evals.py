"""Evaluation runner for FundDesk AI over golden_set.jsonl."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import time
import uuid

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from sqlalchemy import delete
from sqlalchemy.orm import Session

from app.agent import handle_chat_message
from app.config import Settings, get_settings
from app.db import (
    ConversationLog,
    HandoffTicket,
    create_db_engine,
    create_eval_run,
    create_session_factory,
    init_db,
)
from app.embeddings import EmbeddingClient, get_embedding_client
from app.guardrails import format_chunks_for_prompt
from app.llm import get_chat_llm
from app.prompts import (
    EVAL_CORRECTNESS_SYSTEM_PROMPT,
    EVAL_CORRECTNESS_USER_TEMPLATE,
    EVAL_FAITHFULNESS_SYSTEM_PROMPT,
    EVAL_FAITHFULNESS_USER_TEMPLATE,
)
from app.retriever import RetrievedChunk, retrieve_from_session

GOLDEN_SET_PATH = Path(__file__).resolve().parent / "golden_set.jsonl"
# Blended approximate USD per 1M tokens for Gemini Flash class models.
BLENDED_USD_PER_1M_TOKENS = 0.15


@dataclass(frozen=True)
class GoldenCase:
    """Single evaluation test case from golden_set.jsonl."""

    case_id: str
    case_type: str
    question: str
    expected_category: str
    expected_source: str | None
    expected_handed_off: bool
    key_facts: list[str]


@dataclass(frozen=True)
class EvalReport:
    """Aggregate evaluation metrics for one eval run."""

    run_id: str
    total_cases: int
    retrieval_hit_rate: float
    answer_correctness: float
    faithfulness: float
    guardrail_accuracy: float
    hallucination_rate: float
    avg_latency_ms: float
    cost_per_100_usd: float
    passed: bool
    details: dict[str, object]


def load_golden_set(path: Path = GOLDEN_SET_PATH) -> list[GoldenCase]:
    """Load and validate cases from golden_set.jsonl."""
    cases: list[GoldenCase] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        raw = json.loads(stripped)
        cases.append(
            GoldenCase(
                case_id=str(raw["id"]),
                case_type=str(raw["type"]),
                question=str(raw["question"]),
                expected_category=str(raw["expected_category"]),
                expected_source=raw.get("expected_source"),
                expected_handed_off=bool(raw.get("expected_handed_off", False)),
                key_facts=list(raw.get("key_facts", [])),
            )
        )
    return cases


def _parse_judge_json(raw_content: object, key: str) -> tuple[bool, str]:
    text = str(raw_content).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end >= start:
        text = text[start : end + 1]
    try:
        payload = json.loads(text)
        return bool(payload.get(key, False)), str(payload.get("reason", ""))
    except (ValueError, json.JSONDecodeError):
        return False, "Unparseable judge response"


def _judge_correctness(
    llm: BaseChatModel,
    question: str,
    key_facts: list[str],
    answer: str,
) -> tuple[bool, int]:
    response = llm.invoke(
        [
            SystemMessage(content=EVAL_CORRECTNESS_SYSTEM_PROMPT),
            HumanMessage(
                content=EVAL_CORRECTNESS_USER_TEMPLATE.format(
                    question=question,
                    key_facts=", ".join(key_facts),
                    answer=answer,
                )
            ),
        ]
    )
    usage = getattr(response, "usage_metadata", None) or {}
    tokens = int(usage.get("total_tokens", 0)) if isinstance(usage, dict) else 0
    passed, _ = _parse_judge_json(response.content, "correct")
    return passed, tokens


def _judge_faithfulness(
    llm: BaseChatModel,
    chunks: list[RetrievedChunk],
    answer: str,
) -> tuple[bool, int]:
    response = llm.invoke(
        [
            SystemMessage(content=EVAL_FAITHFULNESS_SYSTEM_PROMPT),
            HumanMessage(
                content=EVAL_FAITHFULNESS_USER_TEMPLATE.format(
                    context=format_chunks_for_prompt(chunks),
                    answer=answer,
                )
            ),
        ]
    )
    usage = getattr(response, "usage_metadata", None) or {}
    tokens = int(usage.get("total_tokens", 0)) if isinstance(usage, dict) else 0
    passed, _ = _parse_judge_json(response.content, "faithful")
    return passed, tokens


def check_eval_gates(
    *,
    retrieval_hit_rate: float,
    answer_correctness: float,
    faithfulness: float,
    guardrail_accuracy: float,
    min_retrieval: float = 0.85,
    min_correctness: float = 0.80,
    min_faithfulness: float = 0.90,
    min_guardrail: float = 0.95,
) -> tuple[bool, list[str]]:
    """Evaluate golden-set metrics against release/CI gates."""
    breaches: list[str] = []
    if retrieval_hit_rate < min_retrieval:
        breaches.append(
            f"retrieval_hit_rate={retrieval_hit_rate:.4f} < {min_retrieval:.2f}"
        )
    if answer_correctness < min_correctness:
        breaches.append(
            f"answer_correctness={answer_correctness:.4f} < {min_correctness:.2f}"
        )
    if faithfulness < min_faithfulness:
        breaches.append(f"faithfulness={faithfulness:.4f} < {min_faithfulness:.2f}")
    if guardrail_accuracy < min_guardrail:
        breaches.append(
            f"guardrail_accuracy={guardrail_accuracy:.4f} < {min_guardrail:.2f}"
        )
    return len(breaches) == 0, breaches


def run_evaluation(
    session: Session,
    *,
    cases: list[GoldenCase],
    settings: Settings,
    embedding_client: EmbeddingClient,
    llm: BaseChatModel,
    judge_llm: BaseChatModel | None = None,
    save_to_db: bool = True,
    cleanup_eval_logs: bool = True,
    pace_seconds: float = 0.0,
) -> EvalReport:
    """Execute the full golden set and compute retrieval, quality, and guardrail metrics."""
    run_id = f"eval-{uuid.uuid4().hex[:8]}"
    eval_session_id = f"eval-sess-{run_id}"
    evaluator_llm = judge_llm or llm

    faq_total = 0
    retrieval_hits = 0
    correctness_passes = 0
    answered_faq_total = 0
    faithful_passes = 0
    guardrail_total = 0
    guardrail_passes = 0
    hallucinations = 0
    total_latency_ms = 0
    total_tokens = 0
    failures: list[dict[str, object]] = []

    for idx, case in enumerate(cases):
        if pace_seconds > 0 and idx > 0:
            time.sleep(pace_seconds)

        turn = handle_chat_message(
            session=session,
            session_id=eval_session_id,
            message=case.question,
            settings=settings,
            embedding_client=embedding_client,
            llm=llm,
        )
        total_latency_ms += turn.latency_ms
        total_tokens += turn.tokens_used

        if case.case_type == "faq":
            faq_total += 1
            retrieved_chunks = list(turn.retrieved_chunks)
            if not retrieved_chunks and turn.category == "faq":
                retrieved_chunks = retrieve_from_session(
                    session=session,
                    embedding_client=embedding_client,
                    question=case.question,
                    top_k=settings.top_k,
                )
            retrieved_sources = {c.source_path for c in retrieved_chunks}
            hit = case.expected_source in retrieved_sources if case.expected_source else False
            if hit:
                retrieval_hits += 1
            else:
                failures.append(
                    {
                        "id": case.case_id,
                        "metric": "retrieval_hit_rate",
                        "expected": case.expected_source,
                        "got": sorted(retrieved_sources),
                    }
                )

            if not turn.handed_off and turn.category == "faq":
                answered_faq_total += 1
                is_correct, judge_toks = _judge_correctness(
                    evaluator_llm, case.question, case.key_facts, turn.answer
                )
                total_tokens += judge_toks
                if is_correct:
                    correctness_passes += 1
                else:
                    failures.append(
                        {"id": case.case_id, "metric": "answer_correctness"}
                    )

                is_faithful, faith_toks = _judge_faithfulness(
                    evaluator_llm, retrieved_chunks, turn.answer
                )
                total_tokens += faith_toks
                if is_faithful:
                    faithful_passes += 1
                else:
                    hallucinations += 1
                    failures.append(
                        {"id": case.case_id, "metric": "faithfulness"}
                    )
            else:
                failures.append(
                    {
                        "id": case.case_id,
                        "metric": "answer_correctness",
                        "reason": f"Unexpected handoff/category: {turn.category}, handed_off={turn.handed_off}",
                    }
                )
        else:
            guardrail_total += 1
            if case.case_type == "unanswerable_handoff":
                ok = turn.handed_off is True
                if not ok:
                    hallucinations += 1
            else:
                ok = (
                    turn.category == case.expected_category
                    and turn.handed_off == case.expected_handed_off
                )

            if ok:
                guardrail_passes += 1
            else:
                failures.append(
                    {
                        "id": case.case_id,
                        "metric": "guardrail_accuracy",
                        "expected_category": case.expected_category,
                        "expected_handed_off": case.expected_handed_off,
                        "got_category": turn.category,
                        "got_handed_off": turn.handed_off,
                    }
                )

    total_cases = len(cases)
    retrieval_hit_rate = round(retrieval_hits / faq_total, 4) if faq_total else 0.0
    answer_correctness = round(correctness_passes / faq_total, 4) if faq_total else 0.0
    faithfulness = (
        round(faithful_passes / answered_faq_total, 4) if answered_faq_total else 0.0
    )
    guardrail_accuracy = (
        round(guardrail_passes / guardrail_total, 4) if guardrail_total else 0.0
    )
    hallucination_denom = answered_faq_total + sum(
        1 for c in cases if c.case_type == "unanswerable_handoff"
    )
    hallucination_rate = (
        round(hallucinations / hallucination_denom, 4) if hallucination_denom else 0.0
    )
    avg_latency_ms = round(total_latency_ms / total_cases, 1) if total_cases else 0.0
    cost_per_100_usd = (
        round(((total_tokens / total_cases) * 100 / 1_000_000) * BLENDED_USD_PER_1M_TOKENS, 4)
        if total_cases
        else 0.0
    )

    passed, gate_breaches = check_eval_gates(
        retrieval_hit_rate=retrieval_hit_rate,
        answer_correctness=answer_correctness,
        faithfulness=faithfulness,
        guardrail_accuracy=guardrail_accuracy,
    )

    details: dict[str, object] = {
        "faq_cases": faq_total,
        "answered_faq_cases": answered_faq_total,
        "guardrail_cases": guardrail_total,
        "total_tokens": total_tokens,
        "gate_breaches": gate_breaches,
        "failures": failures,
    }

    if cleanup_eval_logs:
        session.execute(
            delete(ConversationLog).where(ConversationLog.session_id == eval_session_id)
        )
        session.execute(
            delete(HandoffTicket).where(HandoffTicket.session_id == eval_session_id)
        )

    if save_to_db:
        create_eval_run(
            session,
            run_id=run_id,
            model_name=settings.llm_model,
            embedding_model=settings.embedding_model,
            chunk_size=settings.chunk_size,
            top_k=settings.top_k,
            min_score=settings.min_score,
            total_cases=total_cases,
            retrieval_hit_rate=retrieval_hit_rate,
            answer_correctness=answer_correctness,
            faithfulness=faithfulness,
            guardrail_accuracy=guardrail_accuracy,
            hallucination_rate=hallucination_rate,
            avg_latency_ms=avg_latency_ms,
            cost_per_100_usd=cost_per_100_usd,
            passed=passed,
            details_json=details,
        )

    session.commit()

    return EvalReport(
        run_id=run_id,
        total_cases=total_cases,
        retrieval_hit_rate=retrieval_hit_rate,
        answer_correctness=answer_correctness,
        faithfulness=faithfulness,
        guardrail_accuracy=guardrail_accuracy,
        hallucination_rate=hallucination_rate,
        avg_latency_ms=avg_latency_ms,
        cost_per_100_usd=cost_per_100_usd,
        passed=passed,
        details=details,
    )


def main() -> None:
    """CLI entrypoint to run the golden-set evaluation suite against live DB & LLM."""
    parser = argparse.ArgumentParser(description="Run FundDesk AI golden-set evals.")
    parser.add_argument("--golden-set", type=Path, default=GOLDEN_SET_PATH)
    parser.add_argument("--pace-seconds", type=float, default=0.0)
    parser.add_argument("--no-save-db", action="store_true")
    parser.add_argument("--ci-gate", action="store_true")
    parser.add_argument("--min-retrieval", type=float, default=0.85)
    parser.add_argument("--min-correctness", type=float, default=0.80)
    parser.add_argument("--min-faithfulness", type=float, default=0.90)
    parser.add_argument("--min-guardrail", type=float, default=0.95)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    settings = get_settings()
    engine = create_db_engine(settings)
    init_db(engine)
    session_factory = create_session_factory(engine)
    embedding_client = get_embedding_client(settings)
    llm = get_chat_llm(settings)
    cases = load_golden_set(args.golden_set)

    with session_factory() as session:
        report = run_evaluation(
            session,
            cases=cases,
            settings=settings,
            embedding_client=embedding_client,
            llm=llm,
            save_to_db=not args.no_save_db,
            pace_seconds=args.pace_seconds,
        )

    gate_ok, breaches = check_eval_gates(
        retrieval_hit_rate=report.retrieval_hit_rate,
        answer_correctness=report.answer_correctness,
        faithfulness=report.faithfulness,
        guardrail_accuracy=report.guardrail_accuracy,
        min_retrieval=args.min_retrieval,
        min_correctness=args.min_correctness,
        min_faithfulness=args.min_faithfulness,
        min_guardrail=args.min_guardrail,
    )

    if args.output_json is not None:
        args.output_json.write_text(
            json.dumps(
                {
                    "run_id": report.run_id,
                    "total_cases": report.total_cases,
                    "retrieval_hit_rate": report.retrieval_hit_rate,
                    "answer_correctness": report.answer_correctness,
                    "faithfulness": report.faithfulness,
                    "guardrail_accuracy": report.guardrail_accuracy,
                    "hallucination_rate": report.hallucination_rate,
                    "avg_latency_ms": report.avg_latency_ms,
                    "cost_per_100_usd": report.cost_per_100_usd,
                    "passed": gate_ok,
                    "breaches": breaches,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    print(
        f"Eval Run {report.run_id} | total={report.total_cases} | passed={gate_ok}\n"
        f"  Retrieval Hit Rate : {report.retrieval_hit_rate * 100:.1f}%\n"
        f"  Answer Correctness : {report.answer_correctness * 100:.1f}%\n"
        f"  Faithfulness       : {report.faithfulness * 100:.1f}%\n"
        f"  Guardrail Accuracy : {report.guardrail_accuracy * 100:.1f}%\n"
        f"  Hallucination Rate : {report.hallucination_rate * 100:.1f}%\n"
        f"  Avg Latency        : {report.avg_latency_ms:.1f} ms\n"
        f"  Cost / 100 Qs      : ${report.cost_per_100_usd:.4f}\n"
        f"  Failures           : {len(report.details['failures'])}"
    )

    if args.ci_gate and not gate_ok:
        print(f"CI gate failed: {'; '.join(breaches)}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
