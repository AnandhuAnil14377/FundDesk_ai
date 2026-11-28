"""Tests for agent orchestration, confidence gate, n8n handoff, PII-safe logging, and /chat API."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from app import agent, handoff, main as app_main
from app.agent import handle_chat_message
from app.config import Settings
from app.prompts import INVESTMENT_DISCLAIMER
from app.retriever import RetrievedChunk


class _FakeEmbeddings:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.1, 0.2, 0.3]


class _SequenceLLM:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)

    def invoke(self, _messages):
        return SimpleNamespace(
            content=self._responses.pop(0),
            usage_metadata={"total_tokens": 30},
        )


def _test_settings(**overrides) -> Settings:
    defaults = {
        "_env_file": None,
        "DATABASE_URL": "postgresql://user:pass@localhost:5432/testdb",
        "GEMINI_API_KEY": "test-key",
        "MIN_SCORE": 0.75,
        "TOP_K": 4,
        "N8N_WEBHOOK_URL": "",
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _chunk(score: float = 0.89) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=1,
        doc_id="04_sip_pause_modify_and_stop",
        doc_title="Pausing, Modifying, and Stopping a SIP",
        section_heading="How to Pause a SIP",
        source_path="04_sip_pause_modify_and_stop.md",
        chunk_index=0,
        content="Submit a pause request at least 10 calendar days before debit for 1, 2, or 3 months.",
        score=score,
    )


def test_faq_high_confidence_flow_answers_cites_and_logs(monkeypatch) -> None:
    logged_calls: list[dict] = []
    monkeypatch.setattr(agent, "retrieve_from_session", lambda **kwargs: [_chunk(0.91)])
    monkeypatch.setattr(
        agent,
        "create_conversation_log",
        lambda session, **kwargs: logged_calls.append(kwargs),
    )

    llm = _SequenceLLM(
        [
            '{"category": "faq", "reason": "Operational SIP question"}',
            "You can pause a SIP for 1 to 3 months at least 10 days before debit (Source: Pausing, Modifying, and Stopping a SIP).",
            '{"passed": true, "reason": "Grounded"}',
        ]
    )

    result = handle_chat_message(
        session=MagicMock(),
        session_id="sess-1",
        message="How do I pause my SIP?",
        settings=_test_settings(),
        embedding_client=_FakeEmbeddings(),
        llm=llm,
    )

    assert result.category == "faq"
    assert result.handed_off is False
    assert result.best_score == 0.91
    assert len(result.sources) == 1
    assert INVESTMENT_DISCLAIMER in result.answer
    assert len(logged_calls) == 1
    assert logged_calls[0]["handed_off"] is False
    assert logged_calls[0]["output_guard_passed"] is True


def test_confidence_gate_triggers_n8n_handoff_and_ticket(monkeypatch) -> None:
    logged_calls: list[dict] = []
    ticket_calls: list[dict] = []
    webhook_payloads: list[dict] = []

    monkeypatch.setattr(agent, "retrieve_from_session", lambda **kwargs: [_chunk(0.42)])
    monkeypatch.setattr(
        agent,
        "create_conversation_log",
        lambda session, **kwargs: logged_calls.append(kwargs),
    )
    monkeypatch.setattr(
        handoff,
        "create_handoff_ticket",
        lambda session, **kwargs: ticket_calls.append(kwargs),
    )

    def fake_post(url: str, json: dict, timeout: float):
        webhook_payloads.append({"url": url, "json": json, "timeout": timeout})
        return SimpleNamespace(status_code=200)

    monkeypatch.setattr(handoff.httpx, "post", fake_post)

    llm = _SequenceLLM(['{"category": "faq", "reason": "Uncovered topic"}'])

    result = handle_chat_message(
        session=MagicMock(),
        session_id="sess-2",
        message="How do I transfer units from my corporate treasury trust?",
        settings=_test_settings(N8N_WEBHOOK_URL="https://n8n.example/webhook/handoff"),
        embedding_client=_FakeEmbeddings(),
        llm=llm,
    )

    assert result.handed_off is True
    assert result.ticket_ref is not None and result.ticket_ref.startswith("FD-")
    assert "An advisor will contact you" in result.answer
    assert len(webhook_payloads) == 1
    assert webhook_payloads[0]["json"]["ticket_ref"] == result.ticket_ref
    assert len(ticket_calls) == 1
    assert ticket_calls[0]["webhook_status"] == "sent"
    assert logged_calls[0]["handed_off"] is True


def test_output_guardrail_regenerates_once_then_passes(monkeypatch) -> None:
    monkeypatch.setattr(agent, "retrieve_from_session", lambda **kwargs: [_chunk(0.90)])
    monkeypatch.setattr(agent, "create_conversation_log", lambda session, **kwargs: None)

    llm = _SequenceLLM(
        [
            '{"category": "faq", "reason": "SIP pause"}',
            "You should buy this fund and get guaranteed returns.",  # fails deterministic guard
            "You can pause your SIP for 1 to 3 months by requesting 10 days before debit (Source: Pausing, Modifying, and Stopping a SIP).",
            '{"passed": true, "reason": "Grounded on retry"}',
        ]
    )

    result = handle_chat_message(
        session=MagicMock(),
        session_id="sess-3",
        message="Can I pause my SIP?",
        settings=_test_settings(),
        embedding_client=_FakeEmbeddings(),
        llm=llm,
    )

    assert result.handed_off is False
    assert "1 to 3 months" in result.answer


def test_output_guardrail_double_failure_hands_off(monkeypatch) -> None:
    monkeypatch.setattr(agent, "retrieve_from_session", lambda **kwargs: [_chunk(0.90)])
    monkeypatch.setattr(agent, "create_conversation_log", lambda session, **kwargs: None)
    monkeypatch.setattr(handoff, "create_handoff_ticket", lambda session, **kwargs: None)

    llm = _SequenceLLM(
        [
            '{"category": "faq", "reason": "SIP pause"}',
            "Bad draft 1",
            '{"passed": false, "reason": "Ungrounded"}',
            "Bad draft 2",
            '{"passed": false, "reason": "Still ungrounded"}',
        ]
    )

    result = handle_chat_message(
        session=MagicMock(),
        session_id="sess-4",
        message="Can I pause my SIP?",
        settings=_test_settings(),
        embedding_client=_FakeEmbeddings(),
        llm=llm,
    )

    assert result.handed_off is True
    assert result.ticket_ref is not None


def test_sensitive_data_is_masked_before_logging(monkeypatch) -> None:
    logged_calls: list[dict] = []
    monkeypatch.setattr(
        agent,
        "create_conversation_log",
        lambda session, **kwargs: logged_calls.append(kwargs),
    )

    result = handle_chat_message(
        session=MagicMock(),
        session_id="sess-pii",
        message="My PAN is ABCDE1234F and Aadhaar is 1234 5678 9012.",
        settings=_test_settings(),
        embedding_client=_FakeEmbeddings(),
        llm=_SequenceLLM([]),
    )

    assert result.category == "sensitive_data"
    assert result.handed_off is False
    assert len(logged_calls) == 1
    assert "ABCDE1234F" not in logged_calls[0]["question"]
    assert "1234 5678 9012" not in logged_calls[0]["question"]
    assert "[PAN_REDACTED]" in logged_calls[0]["question"]
    assert "[AADHAAR_REDACTED]" in logged_calls[0]["question"]


def test_fastapi_chat_endpoint_returns_expected_contract(monkeypatch) -> None:
    settings = _test_settings(DATABASE_URL="")
    application = app_main.create_app(settings)
    application.dependency_overrides[app_main.get_settings] = lambda: settings
    application.dependency_overrides[app_main.get_db_session] = lambda: MagicMock()

    monkeypatch.setattr(
        app_main,
        "handle_chat_message",
        lambda **kwargs: agent.ChatTurnResult(
            session_id="ui-1",
            answer="Pause 10 days before debit.",
            sources=[
                agent.SourceCitation(
                    doc_title="Pausing, Modifying, and Stopping a SIP",
                    source_path="04_sip_pause_modify_and_stop.md",
                    section_heading="How to Pause a SIP",
                    score=0.91,
                )
            ],
            category="faq",
            handed_off=False,
            ticket_ref=None,
            best_score=0.91,
        ),
    )

    with TestClient(application) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}

        resp = client.post("/chat", json={"session_id": "ui-1", "message": "How do I pause SIP?"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["category"] == "faq"
        assert body["handed_off"] is False
        assert len(body["sources"]) == 1

        empty = client.post("/chat", json={"session_id": "ui-1", "message": "   "})
        assert empty.status_code == 422
