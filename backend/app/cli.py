"""CLI script to query pgvector and print the top-k retrieved chunks with scores."""

import argparse
import sys

from app.retriever import RetrievedChunk, retrieve_top_chunks


def format_results(question: str, chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks and similarity scores for terminal display."""
    lines = [f"Question: {question}", f"Top {len(chunks)} chunks:", ""]
    if not chunks:
        lines.append("No matching chunks found. Did you run `python -m app.ingest`?")
        return "\n".join(lines)

    for rank, chunk in enumerate(chunks, start=1):
        extra = ""
        if chunk.rrf_score is not None:
            bm25_val = chunk.bm25_score if chunk.bm25_score is not None else 0.0
            extra = f" | bm25={bm25_val:.4f} | rrf={chunk.rrf_score:.6f}"
        lines.append(
            f"[{rank}] score={chunk.score:.4f}{extra} | "
            f"doc={chunk.doc_title} | section={chunk.section_heading} | "
            f"source={chunk.source_path}#chunk-{chunk.chunk_index}"
        )
        lines.append("-" * 80)
        lines.append(chunk.content)
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Run CLI question lookup and print top 4 chunks with similarity scores."""
    parser = argparse.ArgumentParser(
        description="Query FundDesk AI pgvector store and print top retrieved chunks."
    )
    parser.add_argument(
        "question",
        nargs="?",
        default=None,
        help="Investor question to retrieve matching FAQ chunks for.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Number of top chunks to display (default: 4).",
    )
    args = parser.parse_args(argv)

    question = args.question
    if not question:
        question = input("Enter your question: ").strip()

    if not question:
        print("Error: question cannot be empty.", file=sys.stderr)
        return 1

    chunks = retrieve_top_chunks(question=question, top_k=args.top_k)
    print(format_results(question, chunks))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
