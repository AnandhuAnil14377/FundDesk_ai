"""Tests for semantic clustering of unanswered / handed-off questions."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from app.clustering import cluster_unanswered_questions


def _log(
    question: str,
    *,
    handed_off: bool = True,
    embedding: list[float] | None = None,
    minutes_ago: int = 0,
    reason: str = "low_retrieval_confidence",
):
    return SimpleNamespace(
        question=question,
        handed_off=handed_off,
        handoff_reason=reason,
        question_embedding=embedding,
        created_at=datetime.now(timezone.utc) - timedelta(minutes=minutes_ago),
    )


def test_semantic_clustering_groups_near_duplicate_embeddings() -> None:
    logs = [
        _log("How much does folio consolidation cost?", embedding=[0.99, 0.14, 0.0], minutes_ago=1),
        _log("What is the fee for consolidating multiple folios?", embedding=[0.98, 0.19, 0.0], minutes_ago=5),
        _log("Can NRIs invest in GIFT City feeder funds?", embedding=[0.0, 0.1, 0.99], minutes_ago=3),
        _log("How do I pause my SIP?", handed_off=False, embedding=[0.5, 0.5, 0.5], minutes_ago=2),
    ]

    clusters = cluster_unanswered_questions(logs, similarity_threshold=0.86)
    assert len(clusters) == 2
    assert clusters[0].count == 2
    assert clusters[0].clustering_method == "embedding"
    assert len(clusters[0].variants) == 2
    assert clusters[1].count == 1
    assert "GIFT City" in clusters[1].question


def test_semantic_clustering_backfills_missing_embeddings_with_client() -> None:
    class _FakeEmbedder:
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            vectors: list[list[float]] = []
            for t in texts:
                if "folio" in t.lower():
                    vectors.append([0.95, 0.31])
                else:
                    vectors.append([0.05, 0.99])
            return vectors

        def embed_query(self, text: str) -> list[float]:
            return [0.95, 0.31]

    logs = [
        _log("Fee to merge two folios?", embedding=None, minutes_ago=1),
        _log("Charges for folio consolidation?", embedding=None, minutes_ago=2),
        _log("Can I pledge SGB as collateral?", embedding=None, minutes_ago=3),
    ]

    clusters = cluster_unanswered_questions(
        logs,
        embedding_client=_FakeEmbedder(),
        similarity_threshold=0.86,
    )
    assert len(clusters) == 2
    assert clusters[0].count == 2
    assert clusters[0].clustering_method == "embedding"


def test_semantic_clustering_falls_back_to_exact_key_when_no_embeddings() -> None:
    logs = [
        _log("What is the GIFT City tax rate?", embedding=None, minutes_ago=1),
        _log("what is the gift city tax rate", embedding=None, minutes_ago=2),
    ]

    clusters = cluster_unanswered_questions(logs, embedding_client=None)
    assert len(clusters) == 1
    assert clusters[0].count == 2
    assert clusters[0].clustering_method == "exact"
