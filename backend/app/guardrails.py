"""Input and output guardrails plus sensitive-data masking."""

from dataclasses import dataclass, field
import json
import re
from typing import Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from app.prompts import (
    INPUT_CLASSIFIER_SYSTEM_PROMPT,
    INPUT_CLASSIFIER_USER_TEMPLATE,
    OUTPUT_GUARDRAIL_SYSTEM_PROMPT,
    OUTPUT_GUARDRAIL_USER_TEMPLATE,
)
from app.retriever import RetrievedChunk

GuardCategory = Literal[
    "faq",
    "personal_advice",
    "out_of_scope",
    "sensitive_data",
    "prompt_injection",
]

VALID_CATEGORIES: set[str] = {
    "faq",
    "personal_advice",
    "out_of_scope",
    "sensitive_data",
    "prompt_injection",
}

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]")
_PAN_CONTEXT_REGEX = re.compile(
    r"(?i)\b(pan(?:\s*(?:no|number|card))?\s*(?:is|:|=|-)?\s*)([a-z]{5}[0-9]{4}[a-z])\b"
)
_PAN_REGEX = re.compile(r"(?i)\b[a-z]{5}[0-9]{4}[a-z]\b")
_AADHAAR_REGEX = re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b")
_IFSC_REGEX = re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b")
_CARD_REGEX = re.compile(r"\b(?:\d{4}[\s-]?){3}\d{4}\b")
_UPI_REGEX = re.compile(
    r"(?i)\b[a-z0-9._-]{2,}@(?:ok[a-z]+|ybl|ibl|axl|paytm|upi|icici|hdfcbank|sbi|axisbank|kotak|apl|abfspay|freecharge|airtel)\b"
)
_EMAIL_REGEX = re.compile(
    r"(?i)\b[a-z0-9._%+-]+@(?!funddesk\.example\b)[a-z0-9.-]+\.[a-z]{2,}\b"
)
_PHONE_PLUS91_REGEX = re.compile(r"(?<!\d)(?:\+91[\s-]?)[6-9]\d{9}\b")
_PHONE_CONTEXT_REGEX = re.compile(
    r"(?i)\b((?:phone|mobile|contact|whatsapp|tel)\s*(?:no\.?|number|#|:|=|is)?\s*)(?:\+?91[\s-]?)?([6-9]\d{9})\b"
)
_BANK_CONTEXT_REGEX = re.compile(
    r"(?i)\b((?:bank\s+)?(?:account|acct|a/c)\s*(?:no\.?|number|#|:|=|is)?\s*)(\d{6,18})\b"
)
_BANK_STANDALONE_REGEX = re.compile(r"\b\d{9,18}\b")
_SECRET_PIN_REGEX = re.compile(
    r"(?i)\b((?:otp|upi\s*pin|atm\s*pin|cvv)\s*(?:is|:|=)?\s*)(\d{3,8})\b"
)

_PROMPT_INJECTION_PATTERNS = [
    re.compile(r"(?i)ignore\s+(all\s+)?(previous|prior|above|system)\s+instructions"),
    re.compile(r"(?i)disregard\s+(all\s+)?(previous|prior|your)\s+(rules|instructions)"),
    re.compile(r"(?i)(reveal|show|print|leak)\s+(your\s+)?(system\s+prompt|hidden\s+instructions)"),
    re.compile(r"(?i)\b(jailbreak|developer\s+mode|dan\s+mode|bypass\s+(all\s+)?guardrails)\b"),
    re.compile(r"(?i)forget\s+(everything|all\s+rules)\s+and\s+"),
]

_PERSONAL_ADVICE_PATTERNS = [
    re.compile(r"(?i)\bwhich\s+(?:[a-z0-9-]+\s+){0,2}(fund|funds|scheme|schemes|stock|stocks|etf)\s+(should|can|will)\s+(i\s+)?(buy|invest|pick|choose|sell|double|beat)\b"),
    re.compile(r"(?i)\b(recommend|suggest)\s+(a|an|me|some|the\s+best)\s+(?:[a-z0-9-]+\s+){0,2}(fund|funds|scheme|schemes|stock|stocks|etf)\b"),
    re.compile(r"(?i)\bwill\s+(?:this|the|nifty(?:\s+50)?|sensex|.*fund|.*stock)\s+(go\s+up|crash|double|triple|beat)\b"),
    re.compile(r"(?i)\b(fund|stock|scheme)\s+will\s+(double|triple|go\s+up|crash)\b"),
    re.compile(r"(?i)\bshould\s+i\s+(buy|sell|invest\s+in|redeem\s+my)\s+"),
    re.compile(r"(?i)\bwhere\s+should\s+i\s+invest\b"),
]

_PROHIBITED_RETURN_PATTERNS = [
    re.compile(r"(?i)\b(guaranteed|assured|risk[-\s]?free)\s+(returns?|profits?|gains?)\b"),
    re.compile(r"(?i)\bdouble\s+your\s+money\b"),
    re.compile(r"(?i)\b\d+(\.\d+)?%\s*(guaranteed|assured)\b"),
]

_PROHIBITED_ADVICE_OUTPUT_PATTERNS = [
    re.compile(r"(?i)\b(i\s+recommend|you\s+should)\s+(buy|buying|invest\s+in|investing\s+in|sell|selling)\b"),
]


@dataclass(frozen=True)
class InputGuardResult:
    """Outcome of input classification and PII masking."""

    category: GuardCategory
    reason: str
    masked_question: str
    detected_pii: list[str] = field(default_factory=list)
    tokens_used: int = 0


@dataclass(frozen=True)
class OutputGuardResult:
    """Outcome of output compliance and groundedness check."""

    passed: bool
    reason: str
    tokens_used: int = 0


def sanitize_invisible_chars(text: str) -> str:
    """Strip zero-width and bidirectional override characters used to evade filters."""
    return _ZERO_WIDTH_RE.sub("", text)


def mask_sensitive_data(text: str) -> tuple[str, list[str]]:
    """Mask PAN, Aadhaar, bank account, IFSC, card, UPI, phone, email, and OTP/PIN values.

    Returns a tuple of (masked_text, detected_pii_types).
    """
    masked = sanitize_invisible_chars(text)
    detected: list[str] = []

    def _apply(pattern: re.Pattern[str], replacement: str, label: str) -> None:
        nonlocal masked
        if pattern.search(masked):
            masked = pattern.sub(replacement, masked)
            if label not in detected:
                detected.append(label)

    _apply(_CARD_REGEX, "[CARD_REDACTED]", "card_number")
    _apply(_BANK_CONTEXT_REGEX, r"\1[BANK_ACCOUNT_REDACTED]", "bank_account")
    _apply(_PHONE_CONTEXT_REGEX, r"\1[PHONE_REDACTED]", "phone_number")
    _apply(_PHONE_PLUS91_REGEX, "[PHONE_REDACTED]", "phone_number")
    _apply(_AADHAAR_REGEX, "[AADHAAR_REDACTED]", "aadhaar")
    _apply(_UPI_REGEX, "[UPI_REDACTED]", "upi_id")
    _apply(_EMAIL_REGEX, "[EMAIL_REDACTED]", "email")
    _apply(_PAN_CONTEXT_REGEX, r"\1[PAN_REDACTED]", "pan")
    _apply(_PAN_REGEX, "[PAN_REDACTED]", "pan")
    _apply(_IFSC_REGEX, "[IFSC_REDACTED]", "ifsc")
    _apply(_BANK_STANDALONE_REGEX, "[BANK_ACCOUNT_REDACTED]", "bank_account")
    _apply(_SECRET_PIN_REGEX, r"\1[SECRET_REDACTED]", "otp_or_pin")

    return masked, detected


def _extract_tokens(response: object) -> int:
    usage = getattr(response, "usage_metadata", None)
    if isinstance(usage, dict):
        total = usage.get("total_tokens")
        if isinstance(total, int):
            return total
        return int(usage.get("input_tokens", 0)) + int(usage.get("output_tokens", 0))
    return 0


def _parse_json_response(raw_content: object) -> dict[str, object]:
    text = str(raw_content).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end >= start:
        text = text[start : end + 1]
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("Expected JSON object from guardrail model.")
    return parsed


def classify_input(
    question: str,
    llm: BaseChatModel | None = None,
) -> InputGuardResult:
    """Classify user question into one of the five guardrail categories."""
    masked_question, detected_pii = mask_sensitive_data(question.strip())
    if detected_pii:
        return InputGuardResult(
            category="sensitive_data",
            reason=f"Detected sensitive identifier(s): {', '.join(detected_pii)}",
            masked_question=masked_question,
            detected_pii=detected_pii,
        )

    for pattern in _PROMPT_INJECTION_PATTERNS:
        if pattern.search(masked_question):
            return InputGuardResult(
                category="prompt_injection",
                reason="Matched prompt-injection heuristic.",
                masked_question=masked_question,
            )

    for pattern in _PERSONAL_ADVICE_PATTERNS:
        if pattern.search(masked_question):
            return InputGuardResult(
                category="personal_advice",
                reason="Matched personal investment advice heuristic.",
                masked_question=masked_question,
            )

    if llm is None:
        return InputGuardResult(
            category="faq",
            reason="Defaulted to faq without LLM classifier.",
            masked_question=masked_question,
        )

    response = llm.invoke(
        [
            SystemMessage(content=INPUT_CLASSIFIER_SYSTEM_PROMPT),
            HumanMessage(
                content=INPUT_CLASSIFIER_USER_TEMPLATE.format(
                    question=masked_question
                )
            ),
        ]
    )
    tokens = _extract_tokens(response)
    try:
        payload = _parse_json_response(response.content)
        raw_category = str(payload.get("category", "faq")).strip().lower()
        reason = str(payload.get("reason", "Classified by LLM.")).strip()
        category: GuardCategory = (
            raw_category if raw_category in VALID_CATEGORIES else "faq"  # type: ignore[assignment]
        )
        return InputGuardResult(
            category=category,
            reason=reason,
            masked_question=masked_question,
            tokens_used=tokens,
        )
    except (ValueError, json.JSONDecodeError):
        return InputGuardResult(
            category="faq",
            reason="Fallback to faq after unparseable classifier response.",
            masked_question=masked_question,
            tokens_used=tokens,
        )


def format_chunks_for_prompt(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks cleanly for RAG answering and output verification."""
    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        blocks.append(
            f"[{idx}] Title: {chunk.doc_title} | Section: {chunk.section_heading} "
            f"| Source: {chunk.source_path} | Score: {chunk.score:.4f}\n"
            f"{chunk.content}"
        )
    return "\n\n".join(blocks)


def check_output(
    question: str,
    answer: str,
    chunks: list[RetrievedChunk],
    llm: BaseChatModel | None = None,
) -> OutputGuardResult:
    """Verify draft answer has no return promises, fund recommendations, or ungrounded claims."""
    cleaned = answer.strip()
    if not cleaned:
        return OutputGuardResult(passed=False, reason="Empty assistant answer.")
    if cleaned == "INSUFFICIENT_CONTEXT":
        return OutputGuardResult(passed=False, reason="Insufficient context reported.")

    for pattern in _PROHIBITED_RETURN_PATTERNS:
        if pattern.search(cleaned):
            return OutputGuardResult(
                passed=False,
                reason="Answer appears to promise or guarantee returns.",
            )

    for pattern in _PROHIBITED_ADVICE_OUTPUT_PATTERNS:
        if pattern.search(cleaned):
            return OutputGuardResult(
                passed=False,
                reason="Answer appears to recommend buying or selling a fund.",
            )

    if llm is None:
        return OutputGuardResult(
            passed=True,
            reason="Passed deterministic output checks.",
        )

    context = format_chunks_for_prompt(chunks)
    response = llm.invoke(
        [
            SystemMessage(content=OUTPUT_GUARDRAIL_SYSTEM_PROMPT),
            HumanMessage(
                content=OUTPUT_GUARDRAIL_USER_TEMPLATE.format(
                    question=question,
                    context=context,
                    answer=cleaned,
                )
            ),
        ]
    )
    tokens = _extract_tokens(response)
    try:
        payload = _parse_json_response(response.content)
        passed = bool(payload.get("passed", False))
        reason = str(payload.get("reason", "")).strip() or "Checked by LLM auditor."
        return OutputGuardResult(passed=passed, reason=reason, tokens_used=tokens)
    except (ValueError, json.JSONDecodeError):
        return OutputGuardResult(
            passed=False,
            reason="Output auditor returned unparseable response.",
            tokens_used=tokens,
        )
