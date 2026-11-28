"""Human advisor handoff ticket creation and n8n webhook notification."""

from dataclasses import dataclass
from datetime import datetime, timezone
import uuid

import httpx
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db import create_handoff_ticket


@dataclass(frozen=True)
class HandoffResult:
    """Outcome of creating a handoff ticket and calling the n8n webhook."""

    ticket_ref: str
    webhook_status: str
    webhook_response_code: int | None


def _post_to_n8n(
    webhook_url: str,
    payload: dict[str, object],
    timeout_seconds: float,
) -> tuple[str, int | None]:
    if not webhook_url.strip():
        return "skipped_unconfigured", None

    try:
        response = httpx.post(
            webhook_url.strip(),
            json=payload,
            timeout=timeout_seconds,
        )
        if 200 <= response.status_code < 300:
            return "sent", response.status_code
        return "failed", response.status_code
    except httpx.HTTPError:
        return "failed", None


def trigger_handoff(
    session: Session,
    *,
    session_id: str,
    masked_question: str,
    category: str,
    reason: str,
    best_score: float | None,
    settings: Settings | None = None,
) -> HandoffResult:
    """Create a handoff ticket and notify n8n webhook without exposing raw PII."""
    cfg = settings or get_settings()
    ticket_ref = f"FD-{uuid.uuid4().hex[:8].upper()}"

    payload: dict[str, object] = {
        "ticket_ref": ticket_ref,
        "session_id": session_id,
        "question": masked_question,
        "category": category,
        "reason": reason,
        "best_score": best_score,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    webhook_status, status_code = _post_to_n8n(
        webhook_url=cfg.n8n_webhook_url,
        payload=payload,
        timeout_seconds=cfg.n8n_timeout_seconds,
    )

    create_handoff_ticket(
        session=session,
        ticket_ref=ticket_ref,
        session_id=session_id,
        question=masked_question,
        category=category,
        reason=reason,
        best_score=best_score,
        webhook_status=webhook_status,
        webhook_response_code=status_code,
    )

    return HandoffResult(
        ticket_ref=ticket_ref,
        webhook_status=webhook_status,
        webhook_response_code=status_code,
    )
