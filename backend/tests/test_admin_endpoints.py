"""Tests for /ingest, /feedback, /admin/stats, and /admin/conversations."""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from app import main as app_main
from app.config import Settings
from app.ingest import IngestSummary


def _settings(**overrides) -> Settings:
    defaults = {
        "_env_file": None,
        "DATABASE_URL": "",
        "GEMINI_API_KEY": "test-key",
        "ADMIN_API_KEY": "secret-admin-key",
    }
    defaults.update(overrides)
    return Settings(**defaults)


def test_ingest_endpoint_enforces_admin_key(monkeypatch) -> None:
    settings = _settings()
    app = app_main.create_app(settings)
    app.dependency_overrides[app_main.get_settings] = lambda: settings
    app.dependency_overrides[app_main.get_db_session] = lambda: MagicMock()

    monkeypatch.setattr(app_main, "get_embedding_client", lambda s: MagicMock())
    monkeypatch.setattr(
        app_main,
        "ingest_directory",
        lambda **kwargs: IngestSummary(
            files_discovered=24,
            files_updated=2,
            files_skipped=22,
            chunks_written=6,
        ),
    )

    with TestClient(app) as client:
        unauth = client.post("/ingest")
        assert unauth.status_code == 401

        wrong = client.post("/ingest", headers={"X-Admin-Key": "wrong"})
        assert wrong.status_code == 401

        ok = client.post("/ingest", headers={"X-Admin-Key": "secret-admin-key"})
        assert ok.status_code == 200
        assert ok.json()["files_discovered"] == 24
        assert ok.json()["chunks_written"] == 6


def test_feedback_endpoint_records_rating_and_enforces_session(monkeypatch) -> None:
    settings = _settings()
    app = app_main.create_app(settings)
    fake_db = MagicMock()
    fake_db.get.side_effect = (
        lambda model, cid: SimpleNamespace(id=10, session_id="sess-owner")
        if cid == 10
        else None
    )
    app.dependency_overrides[app_main.get_settings] = lambda: settings
    app.dependency_overrides[app_main.get_db_session] = lambda: fake_db

    monkeypatch.setattr(
        app_main,
        "update_conversation_feedback",
        lambda session, conversation_id, rating: SimpleNamespace(id=conversation_id)
        if conversation_id == 10
        else None,
    )

    with TestClient(app) as client:
        ok = client.post(
            "/feedback",
            json={"conversation_id": 10, "rating": 1, "session_id": "sess-owner"},
        )
        assert ok.status_code == 200
        assert ok.json() == {"conversation_id": 10, "rating": 1}

        mismatch = client.post(
            "/feedback",
            json={"conversation_id": 10, "rating": -1, "session_id": "other-session"},
        )
        assert mismatch.status_code == 403

        missing = client.post("/feedback", json={"conversation_id": 999, "rating": -1})
        assert missing.status_code == 404


def test_admin_routes_fail_closed_when_key_unset_and_rate_limit_applies() -> None:
    settings = _settings(ADMIN_API_KEY="", RATE_LIMIT_PER_MINUTE=2)
    app = app_main.create_app(settings)
    app.dependency_overrides[app_main.get_settings] = lambda: settings
    app.dependency_overrides[app_main.get_db_session] = lambda: MagicMock()

    with TestClient(app) as client:
        stats = client.get("/admin/stats")
        assert stats.status_code == 503
        assert stats.headers["x-content-type-options"] == "nosniff"
        assert stats.headers["x-frame-options"] == "DENY"
        assert stats.headers["cache-control"] == "no-store"

        bad_sid = client.post(
            "/chat",
            json={"session_id": "bad session\nlog", "message": "hello"},
        )
        assert bad_sid.status_code == 422

        # Rate limit check (limit=2/min)
        r1 = client.post("/feedback", json={"conversation_id": 1, "rating": 1})
        r2 = client.post("/feedback", json={"conversation_id": 1, "rating": 1})
        r3 = client.post("/feedback", json={"conversation_id": 1, "rating": 1})
        assert r1.status_code != 429
        assert r2.status_code != 429
        assert r3.status_code == 429


def test_admin_stats_and_conversations_endpoints() -> None:
    settings = _settings()
    app = app_main.create_app(settings)

    now = datetime.now(timezone.utc)
    fake_logs = [
        SimpleNamespace(
            id=2,
            session_id="s1",
            question="Can I pledge crypto ETF?",
            category="faq",
            best_score=0.61,
            answer="An advisor will contact you.",
            sources_json=[],
            latency_ms=420,
            tokens_used=120,
            handed_off=True,
            handoff_reason="low_retrieval_confidence",
            output_guard_passed=None,
            feedback=-1,
            created_at=now,
        ),
        SimpleNamespace(
            id=1,
            session_id="s1",
            question="How do I pause my SIP?",
            category="faq",
            best_score=0.91,
            answer="Pause 10 days before debit.",
            sources_json=[{"doc_title": "Pausing SIP", "source_path": "04.md", "section_heading": "Pause", "score": 0.91}],
            latency_ms=880,
            tokens_used=250,
            handed_off=False,
            handoff_reason=None,
            output_guard_passed=True,
            feedback=1,
            created_at=now,
        ),
    ]
    fake_eval = SimpleNamespace(
        run_id="eval-abc123",
        model_name="gemini-3.5-flash",
        embedding_model="models/gemini-embedding-001",
        chunk_size=500,
        top_k=4,
        min_score=0.75,
        total_cases=60,
        retrieval_hit_rate=0.97,
        answer_correctness=0.91,
        faithfulness=0.97,
        guardrail_accuracy=0.96,
        hallucination_rate=0.03,
        avg_latency_ms=1450.0,
        cost_per_100_usd=0.025,
        passed=True,
        created_at=now,
    )

    class _FakeSession:
        def __init__(self) -> None:
            self._call = 0

        def execute(self, stmt):
            self._call += 1
            sql_text = str(stmt)
            if "count(" in sql_text.lower():
                return SimpleNamespace(scalar_one=lambda: len(fake_logs))
            if "eval_runs" in sql_text.lower():
                return SimpleNamespace(scalar_one_or_none=lambda: fake_eval)
            return SimpleNamespace(scalars=lambda: fake_logs)

    app.dependency_overrides[app_main.get_settings] = lambda: settings
    app.dependency_overrides[app_main.get_db_session] = lambda: _FakeSession()

    with TestClient(app) as client:
        unauth_stats = client.get("/admin/stats")
        assert unauth_stats.status_code == 401

        stats = client.get("/admin/stats", headers={"X-Admin-Key": "secret-admin-key"})
        assert stats.status_code == 200
        body = stats.json()
        assert body["total_questions"] == 2
        assert body["answered_pct"] == 50.0
        assert body["handoff_pct"] == 50.0
        assert body["thumbs_up_pct"] == 50.0
        assert len(body["top_unanswered"]) == 1
        assert body["latest_eval_run"]["run_id"] == "eval-abc123"

        convs = client.get(
            "/admin/conversations?limit=10&offset=0",
            headers={"X-Admin-Key": "secret-admin-key"},
        )
        assert convs.status_code == 200
        assert convs.json()["total"] == 2
        assert len(convs.json()["items"]) == 2


def test_admin_tickets_list_and_status_update(monkeypatch) -> None:
    settings = _settings()
    app = app_main.create_app(settings)
    now = datetime.now(timezone.utc)
    fake_ticket = SimpleNamespace(
        id=1,
        ticket_ref="FD-ABCD1234",
        session_id="s1",
        question="Can I pledge crypto ETF?",
        category="faq",
        reason="low_confidence_score:0.6100",
        best_score=0.61,
        webhook_status="sent",
        webhook_response_code=200,
        status="open",
        created_at=now,
    )

    class _TicketSession:
        def execute(self, stmt):
            sql_text = str(stmt).lower()
            if "count(" in sql_text:
                return SimpleNamespace(scalar_one=lambda: 1)
            return SimpleNamespace(scalars=lambda: [fake_ticket])

        def commit(self) -> None:
            return None

    def _fake_update(session, ticket_ref: str, status: str):
        if ticket_ref != fake_ticket.ticket_ref:
            return None
        fake_ticket.status = status
        return fake_ticket

    monkeypatch.setattr(app_main, "update_handoff_ticket_status", _fake_update)
    app.dependency_overrides[app_main.get_settings] = lambda: settings
    app.dependency_overrides[app_main.get_db_session] = lambda: _TicketSession()

    with TestClient(app) as client:
        unauth = client.get("/admin/tickets")
        assert unauth.status_code == 401

        listed = client.get(
            "/admin/tickets",
            headers={"X-Admin-Key": "secret-admin-key"},
        )
        assert listed.status_code == 200
        assert listed.json()["total"] == 1
        assert listed.json()["items"][0]["ticket_ref"] == "FD-ABCD1234"

        patched = client.patch(
            "/admin/tickets/FD-ABCD1234",
            json={"status": "resolved"},
            headers={"X-Admin-Key": "secret-admin-key"},
        )
        assert patched.status_code == 200
        assert patched.json()["status"] == "resolved"

        missing = client.patch(
            "/admin/tickets/FD-NOTFOUND",
            json={"status": "resolved"},
            headers={"X-Admin-Key": "secret-admin-key"},
        )
        assert missing.status_code == 404
