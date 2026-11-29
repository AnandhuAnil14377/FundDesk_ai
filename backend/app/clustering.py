"""Semantic clustering for unanswered / handed-off investor questions."""

from dataclasses import dataclass, field
import math
import re
from typing import Any, Sequence

from app.embeddings import EmbeddingClient


def normalize_question_key(text: str) -> str:
    """Normalize punctuation, casing, and whitespace for exact-match fallback."""
    cleaned = re.sub(r"[^a-z0-9\s]", "", text.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length embedding vectors."""
    if vec_a is None or vec_b is None or len(vec_a) == 0 or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(float(a) * float(b) for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(float(a) * float(a) for a in vec_a))
    norm_b = math.sqrt(sum(float(b) * float(b) for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


@dataclass
class UnansweredCluster:
    """Grouped cluster of near-duplicate unanswered investor questions."""

    question: str
    count: int
    latest_reason: str | None
    last_asked_at: str
    variants: list[str] = field(default_factory=list)
    clustering_method: str = "exact"


@dataclass
class _ClusterState:
    question: str
    count: int
    latest_reason: str | None
    last_asked_at: str
    variants: list[str]
    norm_keys: set[str]
    centroid: list[float] | None
    embedded_count: int
    clustering_method: str = "exact"


def _add_vector(
    centroid: list[float] | None,
    embedded_count: int,
    new_vec: Sequence[float] | None,
) -> tuple[list[float] | None, int]:
    if new_vec is None:
        return centroid, embedded_count
    vec_list = [float(v) for v in new_vec]
    if centroid is None or len(centroid) != len(vec_list):
        return vec_list, 1
    total = embedded_count + 1
    updated = [
        ((c * embedded_count) + v) / total
        for c, v in zip(centroid, vec_list)
    ]
    return updated, total


def cluster_unanswered_questions(
    logs: Sequence[Any],
    *,
    embedding_client: EmbeddingClient | None = None,
    similarity_threshold: float = 0.86,
    limit: int = 10,
) -> list[UnansweredCluster]:
    """Group handed-off questions by embedding cosine similarity with exact fallback."""
    handed_off_rows = [row for row in logs if getattr(row, "handed_off", False)]
    if not handed_off_rows:
        return []

    handed_off_rows.sort(
        key=lambda r: r.created_at.isoformat() if hasattr(r.created_at, "isoformat") else str(r.created_at),
        reverse=True,
    )

    row_vectors: list[list[float] | None] = []
    missing_indices: list[int] = []
    missing_texts: list[str] = []

    for idx, row in enumerate(handed_off_rows):
        raw_vec = getattr(row, "question_embedding", None)
        if raw_vec is not None and len(raw_vec) > 0:
            row_vectors.append([float(v) for v in raw_vec])
        else:
            row_vectors.append(None)
            missing_indices.append(idx)
            missing_texts.append(str(row.question))

    if missing_indices and embedding_client is not None:
        unique_texts = list(dict.fromkeys(missing_texts))
        try:
            vectors = embedding_client.embed_documents(unique_texts)
            if len(vectors) == len(unique_texts):
                text_to_vec = {
                    text: [float(v) for v in vec]
                    for text, vec in zip(unique_texts, vectors)
                }
                for idx in missing_indices:
                    row_vectors[idx] = text_to_vec.get(str(handed_off_rows[idx].question))
        except Exception:
            # Graceful fallback to stored embeddings + exact string normalization.
            pass

    clusters: list[_ClusterState] = []

    for row, vec in zip(handed_off_rows, row_vectors):
        question_text = str(row.question).strip()
        norm_key = normalize_question_key(question_text) or question_text
        asked_at = (
            row.created_at.isoformat()
            if hasattr(row.created_at, "isoformat")
            else str(row.created_at)
        )

        matched_cluster: _ClusterState | None = None
        matched_via_embedding = False

        for cluster in clusters:
            if norm_key in cluster.norm_keys:
                matched_cluster = cluster
                break

        if matched_cluster is None and vec is not None:
            best_sim = -1.0
            for cluster in clusters:
                if cluster.centroid is None:
                    continue
                sim = cosine_similarity(vec, cluster.centroid)
                if sim >= similarity_threshold and sim > best_sim:
                    best_sim = sim
                    matched_cluster = cluster
                    matched_via_embedding = True

        if matched_cluster is not None:
            matched_cluster.count += 1
            matched_cluster.norm_keys.add(norm_key)
            if question_text not in matched_cluster.variants:
                matched_cluster.variants.append(question_text)
            if matched_via_embedding:
                matched_cluster.clustering_method = "embedding"
            matched_cluster.centroid, matched_cluster.embedded_count = _add_vector(
                matched_cluster.centroid,
                matched_cluster.embedded_count,
                vec,
            )
            continue

        clusters.append(
            _ClusterState(
                question=question_text,
                count=1,
                latest_reason=getattr(row, "handoff_reason", None),
                last_asked_at=asked_at,
                variants=[question_text],
                norm_keys={norm_key},
                centroid=list(vec) if vec is not None else None,
                embedded_count=1 if vec is not None else 0,
                clustering_method="embedding" if vec is not None else "exact",
            )
        )

    clusters.sort(key=lambda item: (-item.count, item.last_asked_at))
    return [
        UnansweredCluster(
            question=item.question,
            count=item.count,
            latest_reason=item.latest_reason,
            last_asked_at=item.last_asked_at,
            variants=item.variants,
            clustering_method=item.clustering_method,
        )
        for item in clusters[:limit]
    ]
