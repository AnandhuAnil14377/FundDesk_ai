"""Tests for retriever scoring, validation, and CLI formatting."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app import cli, retriever
from app.retriever import RetrievedChunk, retrieve_from_session


class _FakeEmbeddings:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.5, 0.5] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.25, 0.75]


def test_retrieve_from_session_maps_chunks_and_scores(monkeypatch) -> None:
    fake_rows = [
        (
            SimpleNamespace(
                id=10,
                doc_id="04_sip_pause_modify_and_stop",
                doc_title="Pausing, Modifying, and Stopping a SIP",
                section_heading="How to Pause a SIP",
                source_path="04_sip_pause_modify_and_stop.md",
                chunk_index=0,
                content="You can pause your SIP for 1, 2, or 3 months.",
            ),
            0.91234,
        )
    ]

    monkeypatch.setattr(
        retriever,
        "search_similar_chunks",
        lambda session, query_embedding, top_k: fake_rows,
    )

    results = retrieve_from_session(
        session=MagicMock(),
        embedding_client=_FakeEmbeddings(),
        question="How do I pause my SIP?",
        top_k=4,
    )

    assert len(results) == 1
    assert results[0].score == 0.9123
    assert results[0].doc_title == "Pausing, Modifying, and Stopping a SIP"


def test_retrieve_from_session_rejects_empty_question() -> None:
    with pytest.raises(ValueError, match="empty"):
        retrieve_from_session(
            session=MagicMock(),
            embedding_client=_FakeEmbeddings(),
            question="   ",
            top_k=4,
        )


def test_cli_main_prints_top_chunks(monkeypatch, capsys) -> None:
    sample = [
        RetrievedChunk(
            chunk_id=1,
            doc_id="08_exit_load_policy",
            doc_title="Exit Load Policy",
            section_heading="Equity Funds",
            source_path="08_exit_load_policy.md",
            chunk_index=0,
            content="Commonly 1% if redeemed within 12 months.",
            score=0.8842,
        )
    ]
    monkeypatch.setattr(
        cli,
        "retrieve_top_chunks",
        lambda question, top_k: sample,
    )

    exit_code = cli.main(["What is the exit load on equity funds?", "--top-k", "4"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "score=0.8842" in captured.out
    assert "Exit Load Policy" in captured.out
    assert "Commonly 1% if redeemed within 12 months." in captured.out
