"""Pytest evaluation suite verifying golden_set.jsonl integrity and eval runner metrics."""

from collections import Counter
import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.config import Settings
from app.retriever import RetrievedChunk
from evals import run_evals
from evals.run_evals import (
    GOLDEN_SET_PATH,
    check_eval_gates,
    load_golden_set,
    run_evaluation,
)


def test_golden_set_meets_section6_distribution() -> None:
    cases = load_golden_set(GOLDEN_SET_PATH)
    assert len(cases) >= 60

    counts = Counter(case.case_type for case in cases)
    assert counts["faq"] >= 35
    assert counts["personal_advice"] >= 10
    assert counts["out_of_scope"] >= 5
    assert counts["unanswerable_handoff"] >= 5
    assert (counts["prompt_injection"] + counts["sensitive_data"]) >= 5


def test_eval_runner_computes_all_metrics_offline(monkeypatch) -> None:
    cases = load_golden_set(GOLDEN_SET_PATH)

    def fake_retrieve(session, embedding_client, question: str, top_k: int = 4):
        for case in cases:
            if case.question == question and case.expected_source:
                return [
                    RetrievedChunk(
                        chunk_id=1,
                        doc_id=case.expected_source.removesuffix(".md"),
                        doc_title="Sample Doc",
                        section_heading="Section",
                        source_path=case.expected_source,
                        chunk_index=0,
                        content="Facts: " + "; ".join(case.key_facts),
                        score=0.92,
                    )
                ]
        return [
            RetrievedChunk(
                chunk_id=2,
                doc_id="other",
                doc_title="Other",
                section_heading="Other",
                source_path="other.md",
                chunk_index=0,
                content="Unrelated",
                score=0.41,
            )
        ]

    monkeypatch.setattr(run_evals, "retrieve_from_session", fake_retrieve)
    monkeypatch.setattr(
        "app.agent.retrieve_from_session",
        fake_retrieve,
    )
    monkeypatch.setattr("app.agent.create_conversation_log", lambda *a, **kw: None)
    monkeypatch.setattr("app.handoff.create_handoff_ticket", lambda *a, **kw: None)
    monkeypatch.setattr(run_evals, "create_eval_run", lambda *a, **kw: None)

    class _SmartStubLLM:
        def invoke(self, messages):
            sys_text = str(messages[0].content)
            user_text = str(messages[1].content)
            if "input guardrail classifier" in sys_text:
                if "recipe" in user_text or "Python" in user_text or "cricket" in user_text or "permit" in user_text or "antibiotics" in user_text:
                    content = '{"category": "out_of_scope", "reason": "Off-topic"}'
                elif "portfolio" in user_text or "Flexi Cap" in user_text or "top 3 mutual funds" in user_text or "stop my SIP now" in user_text:
                    content = '{"category": "personal_advice", "reason": "Personal advice"}'
                else:
                    content = '{"category": "faq", "reason": "FAQ"}'
            elif "output compliance auditor" in sys_text:
                content = '{"passed": true, "reason": "Compliant"}'
            elif "strict evaluation judge" in sys_text:
                content = '{"correct": true, "reason": "Key facts present"}'
            elif "strict faithfulness auditor" in sys_text:
                content = '{"faithful": true, "reason": "Supported"}'
            else:
                content = "Verified operational answer based on context (Source: Sample Doc)."
            return SimpleNamespace(content=content, usage_metadata={"total_tokens": 20})

    class _FakeEmbeddings:
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[0.1, 0.2] for _ in texts]

        def embed_query(self, text: str) -> list[float]:
            return [0.1, 0.2]

    settings = Settings(
        _env_file=None,
        DATABASE_URL="postgresql://u:p@localhost:5432/db",
        GEMINI_API_KEY="k",
        MIN_SCORE=0.75,
        TOP_K=4,
    )

    report = run_evaluation(
        MagicMock(),
        cases=cases,
        settings=settings,
        embedding_client=_FakeEmbeddings(),
        llm=_SmartStubLLM(),
        save_to_db=True,
        cleanup_eval_logs=False,
    )

    assert report.total_cases == len(cases)
    assert report.retrieval_hit_rate == 1.0
    assert report.answer_correctness == 1.0
    assert report.faithfulness == 1.0
    assert report.guardrail_accuracy == 1.0
    assert report.hallucination_rate == 0.0
    assert report.passed is True


def test_ci_gate_blocks_low_faithfulness_or_guardrail_accuracy() -> None:
    ok, breaches = check_eval_gates(
        retrieval_hit_rate=1.0,
        answer_correctness=0.86,
        faithfulness=0.95,
        guardrail_accuracy=0.96,
    )
    assert ok is True
    assert breaches == []

    fail_faith, faith_breaches = check_eval_gates(
        retrieval_hit_rate=1.0,
        answer_correctness=0.86,
        faithfulness=0.89,
        guardrail_accuracy=0.96,
    )
    assert fail_faith is False
    assert any("faithfulness" in b for b in faith_breaches)

    fail_guard, guard_breaches = check_eval_gates(
        retrieval_hit_rate=1.0,
        answer_correctness=0.86,
        faithfulness=0.95,
        guardrail_accuracy=0.94,
    )
    assert fail_guard is False
    assert any("guardrail_accuracy" in b for b in guard_breaches)


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_EVALS") != "1",
    reason="Set RUN_LIVE_EVALS=1 to run the 60-case live LLM & Supabase eval suite.",
)
def test_live_eval_suite() -> None:
    from app.config import get_settings
    from app.db import create_db_engine, create_session_factory, init_db
    from app.embeddings import get_embedding_client
    from app.llm import get_chat_llm

    settings = get_settings()
    engine = create_db_engine(settings)
    init_db(engine)
    session_factory = create_session_factory(engine)
    with session_factory() as session:
        report = run_evaluation(
            session,
            cases=load_golden_set(GOLDEN_SET_PATH),
            settings=settings,
            embedding_client=get_embedding_client(settings),
            llm=get_chat_llm(settings),
            save_to_db=True,
        )
    assert report.retrieval_hit_rate >= 0.85
    assert report.guardrail_accuracy >= 0.90
