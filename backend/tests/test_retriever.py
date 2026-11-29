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


def test_tokenize_for_bm25_preserves_regulatory_codes() -> None:
    tokens = retriever.tokenize_for_bm25(
        "Section 80C ELSS lock-in, T+2 redemption, 0.005% stamp duty, Form T2"
    )
    assert "80c" in tokens
    assert "t+2" in tokens
    assert "0.005%" in tokens
    assert "0.005" in tokens
    assert "t2" in tokens


def test_hybrid_rrf_boosts_exact_regulatory_code_chunk(monkeypatch) -> None:
    dense_chunk = SimpleNamespace(
        id=1,
        doc_id="07_redemption",
        doc_title="Redemption Process",
        section_heading="General",
        source_path="07_redemption.md",
        chunk_index=0,
        content="Mutual fund redemptions follow standard settlement cycles.",
        embedding=[0.9, 0.1],
    )
    exact_code_chunk = SimpleNamespace(
        id=2,
        doc_id="10_elss",
        doc_title="ELSS Lock-In and Tax Saving",
        section_heading="Section 80C",
        source_path="10_elss.md",
        chunk_index=0,
        content="Investments qualify under Section 80C up to Rs 1.5 lakh and Form T2 is not used.",
        embedding=[0.85, 0.15],
    )

    # Dense search puts general chunk #1, exact code chunk #2
    monkeypatch.setattr(
        retriever,
        "search_similar_chunks",
        lambda session, query_embedding, top_k: [
            (dense_chunk, 0.91),
            (exact_code_chunk, 0.87),
        ],
    )
    monkeypatch.setattr(
        retriever,
        "fetch_all_chunks",
        lambda session: [dense_chunk, exact_code_chunk],
    )

    hybrid_results = retrieve_from_session(
        session=MagicMock(),
        embedding_client=_FakeEmbeddings(),
        question="What is the Section 80C rule and Form T2?",
        top_k=2,
        hybrid=True,
    )
    assert hybrid_results[0].doc_id == "10_elss"
    assert hybrid_results[0].bm25_score is not None and hybrid_results[0].bm25_score > 0
    assert hybrid_results[0].rrf_score is not None

    dense_only = retrieve_from_session(
        session=MagicMock(),
        embedding_client=_FakeEmbeddings(),
        question="What is the Section 80C rule and Form T2?",
        top_k=2,
        hybrid=False,
    )
    assert dense_only[0].doc_id == "07_redemption"


def test_cli_main_prints_hybrid_metrics_when_present(monkeypatch, capsys) -> None:
    sample = [
        RetrievedChunk(
            chunk_id=1,
            doc_id="10_elss",
            doc_title="ELSS Tax Saving",
            section_heading="80C",
            source_path="10_elss.md",
            chunk_index=0,
            content="Section 80C deduction up to 1.5 lakh.",
            score=0.89,
            dense_score=0.89,
            bm25_score=2.45,
            rrf_score=0.032787,
        )
    ]
    monkeypatch.setattr(cli, "retrieve_top_chunks", lambda question, top_k: sample)
    exit_code = cli.main(["80C deduction", "--top-k", "1"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "bm25=2.4500" in captured.out
    assert "rrf=0.032787" in captured.out


def test_hybrid_rrf_handles_numpy_array_embeddings_from_pgvector(monkeypatch) -> None:
    import numpy as np

    dense_chunk = SimpleNamespace(
        id=1,
        doc_id="07_redemption",
        doc_title="Redemption Process",
        section_heading="General",
        source_path="07_redemption.md",
        chunk_index=0,
        content="Redemption proceeds settle in T+2 working days.",
        embedding=np.array([0.9, 0.1], dtype=float),
    )
    bm25_only_chunk = SimpleNamespace(
        id=2,
        doc_id="10_elss",
        doc_title="ELSS Lock-In",
        section_heading="80C",
        source_path="10_elss.md",
        chunk_index=0,
        content="Section 80C deduction limit is Rs 1.5 lakh.",
        embedding=np.array([0.25, 0.75], dtype=float),
    )

    monkeypatch.setattr(
        retriever,
        "search_similar_chunks",
        lambda session, query_embedding, top_k: [(dense_chunk, 0.85)],
    )
    monkeypatch.setattr(
        retriever,
        "fetch_all_chunks",
        lambda session: [dense_chunk, bm25_only_chunk],
    )

    results = retrieve_from_session(
        session=MagicMock(),
        embedding_client=_FakeEmbeddings(),
        question="Section 80C deduction",
        top_k=2,
        hybrid=True,
    )

    assert len(results) == 2
    assert any(r.doc_id == "10_elss" and r.score > 0.9 for r in results)
