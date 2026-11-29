"""Hybrid retriever combining pgvector cosine search and Okapi BM25 via RRF."""

from collections import Counter
from dataclasses import dataclass
import math
import re
from typing import Any, Sequence

from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db import (
    create_db_engine,
    create_session_factory,
    fetch_all_chunks,
    search_similar_chunks,
)
from app.embeddings import EmbeddingClient, get_embedding_client

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[+.-][a-z0-9]+)*%?")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "my",
        "of",
        "on",
        "or",
        "the",
        "this",
        "to",
        "what",
        "when",
        "where",
        "which",
        "who",
        "with",
        "you",
        "your",
    }
)


@dataclass(frozen=True)
class RetrievedChunk:
    """Single retrieved chunk paired with similarity and hybrid fusion scores."""

    chunk_id: int
    doc_id: str
    doc_title: str
    section_heading: str
    source_path: str
    chunk_index: int
    content: str
    score: float
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text while preserving regulatory codes like 80C, T+2, 0.005%, Form T2."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        if raw in _STOPWORDS:
            continue
        tokens.append(raw)
        if raw.endswith("%") and len(raw) > 1:
            tokens.append(raw[:-1])
    return tokens


def score_bm25_corpus(
    query_tokens: Sequence[str],
    docs_tokens: Sequence[Sequence[str]],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    """Compute Okapi BM25 scores for a query against a tokenized corpus."""
    num_docs = len(docs_tokens)
    if num_docs == 0 or not query_tokens:
        return [0.0] * num_docs

    avg_dl = sum(len(doc) for doc in docs_tokens) / num_docs
    if avg_dl <= 0:
        return [0.0] * num_docs

    doc_freqs: Counter[str] = Counter()
    term_freqs: list[Counter[str]] = []
    unique_query_terms = set(query_tokens)

    for doc in docs_tokens:
        tf = Counter(doc)
        term_freqs.append(tf)
        for term in unique_query_terms:
            if tf.get(term, 0) > 0:
                doc_freqs[term] += 1

    scores: list[float] = []
    for idx, doc in enumerate(docs_tokens):
        dl = len(doc)
        tf_map = term_freqs[idx]
        total = 0.0
        for term in unique_query_terms:
            tf = tf_map.get(term, 0)
            if tf == 0:
                continue
            df = doc_freqs.get(term, 0)
            idf = math.log((num_docs - df + 0.5) / (df + 0.5) + 1.0)
            denom = tf + k1 * (1.0 - b + b * (dl / avg_dl))
            total += idf * ((tf * (k1 + 1.0)) / denom)
        scores.append(total)
    return scores


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    if vec_a is None or vec_b is None or len(vec_a) == 0 or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(float(a) * float(b) for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(float(a) * float(a) for a in vec_a))
    norm_b = math.sqrt(sum(float(b) * float(b) for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


def _chunk_key(chunk: Any) -> tuple[str, int]:
    return (str(chunk.source_path), int(chunk.chunk_index))


def _chunk_bm25_text(chunk: Any) -> str:
    return f"{chunk.doc_title} {chunk.section_heading} {chunk.content}"


def retrieve_from_session(
    session: Session,
    embedding_client: EmbeddingClient,
    question: str,
    top_k: int = 4,
    *,
    hybrid: bool = True,
    rrf_k: int = 60,
) -> list[RetrievedChunk]:
    """Embed question and return top-k chunks fused via pgvector + BM25 RRF."""
    cleaned = question.strip()
    if not cleaned:
        raise ValueError("Question must not be empty.")
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    query_embedding = embedding_client.embed_query(cleaned)
    candidate_k = max(top_k * 3, 12) if hybrid else top_k
    dense_rows = search_similar_chunks(
        session=session,
        query_embedding=query_embedding,
        top_k=candidate_k,
    )

    dense_rank_map: dict[tuple[str, int], tuple[int, Any, float]] = {}
    for rank, (chunk, score) in enumerate(dense_rows, start=1):
        dense_rank_map[_chunk_key(chunk)] = (rank, chunk, float(score))

    bm25_rank_map: dict[tuple[str, int], tuple[int, Any, float]] = {}
    if hybrid:
        corpus = fetch_all_chunks(session)
        if corpus:
            query_tokens = tokenize_for_bm25(cleaned)
            docs_tokens = [tokenize_for_bm25(_chunk_bm25_text(c)) for c in corpus]
            bm25_scores = score_bm25_corpus(query_tokens, docs_tokens)
            ranked_bm25 = sorted(
                (
                    (chunk, bm25)
                    for chunk, bm25 in zip(corpus, bm25_scores)
                    if bm25 > 0.0
                ),
                key=lambda item: item[1],
                reverse=True,
            )[:candidate_k]
            for rank, (chunk, bm25) in enumerate(ranked_bm25, start=1):
                bm25_rank_map[_chunk_key(chunk)] = (rank, chunk, float(bm25))

    if not bm25_rank_map:
        return [
            RetrievedChunk(
                chunk_id=chunk.id,
                doc_id=chunk.doc_id,
                doc_title=chunk.doc_title,
                section_heading=chunk.section_heading,
                source_path=chunk.source_path,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                score=round(float(score), 4),
                dense_score=round(float(score), 4),
                bm25_score=None,
                rrf_score=None,
            )
            for chunk, score in dense_rows[:top_k]
        ]

    all_keys = set(dense_rank_map) | set(bm25_rank_map)
    fused: list[tuple[float, float, float, RetrievedChunk]] = []
    for key in all_keys:
        dense_entry = dense_rank_map.get(key)
        bm25_entry = bm25_rank_map.get(key)
        chunk = dense_entry[1] if dense_entry is not None else bm25_entry[1]  # type: ignore[index]

        rrf = 0.0
        if dense_entry is not None:
            rrf += 1.0 / (rrf_k + dense_entry[0])
            dense_sim = dense_entry[2]
        else:
            raw_vec = getattr(chunk, "embedding", None)
            dense_sim = (
                _cosine_similarity(query_embedding, raw_vec)
                if raw_vec is not None
                else 0.0
            )

        bm25_val = bm25_entry[2] if bm25_entry is not None else 0.0
        if bm25_entry is not None:
            rrf += 1.0 / (rrf_k + bm25_entry[0])

        rounded_sim = round(dense_sim, 4)
        rounded_bm25 = round(bm25_val, 4) if bm25_entry is not None else 0.0
        rounded_rrf = round(rrf, 6)
        fused.append(
            (
                rrf,
                dense_sim,
                bm25_val,
                RetrievedChunk(
                    chunk_id=chunk.id,
                    doc_id=chunk.doc_id,
                    doc_title=chunk.doc_title,
                    section_heading=chunk.section_heading,
                    source_path=chunk.source_path,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    score=rounded_sim,
                    dense_score=rounded_sim,
                    bm25_score=rounded_bm25,
                    rrf_score=rounded_rrf,
                ),
            )
        )

    fused.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    return [item[3] for item in fused[:top_k]]


def retrieve_top_chunks(
    question: str,
    top_k: int | None = None,
    settings: Settings | None = None,
) -> list[RetrievedChunk]:
    """Retrieve the top-k most similar chunks for a user question."""
    cfg = settings or get_settings()
    k = top_k if top_k is not None else cfg.top_k
    engine = create_db_engine(cfg)
    session_factory = create_session_factory(engine)
    embedding_client = get_embedding_client(cfg)

    with session_factory() as session:
        return retrieve_from_session(
            session=session,
            embedding_client=embedding_client,
            question=question,
            top_k=k,
            hybrid=cfg.hybrid_search_enabled,
            rrf_k=cfg.hybrid_rrf_k,
        )
