"""Document ingestion pipeline: load -> chunk -> embed -> upsert into pgvector."""

import argparse
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Iterable

from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from pypdf import PdfReader
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db import (
    ChunkUpsertRecord,
    create_db_engine,
    create_session_factory,
    init_db,
    is_document_unchanged,
    upsert_document_chunks,
)
from app.embeddings import EmbeddingClient, get_embedding_client

SUPPORTED_EXTENSIONS = {".md", ".pdf"}
HEADER_LEVELS = [
    ("#", "h1"),
    ("##", "h2"),
    ("###", "h3"),
]


@dataclass(frozen=True)
class RawChunk:
    """Chunk text and metadata before embedding."""

    doc_id: str
    doc_title: str
    section_heading: str
    source_path: str
    chunk_index: int
    content: str
    content_hash: str
    metadata_json: dict[str, str | int]


@dataclass(frozen=True)
class IngestSummary:
    """Aggregate statistics returned after running ingestion."""

    files_discovered: int
    files_updated: int
    files_skipped: int
    chunks_written: int


def extract_markdown_title(text: str, fallback_stem: str) -> str:
    """Extract the first top-level Markdown heading or fall back to filename."""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped[2:].strip()
    return fallback_stem.replace("_", " ").replace("-", " ").title()


def compute_content_hash(doc_title: str, section_heading: str, content: str) -> str:
    """Compute a deterministic SHA-256 hash for change detection."""
    payload = f"{doc_title}\n{section_heading}\n{content}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _format_section_heading(metadata: dict[str, str], fallback_title: str) -> str:
    parts = [
        metadata[key].strip()
        for key in ("h1", "h2", "h3")
        if metadata.get(key) and metadata[key].strip()
    ]
    if not parts:
        return fallback_title
    # Avoid repeating the top-level document title when subheadings exist.
    if len(parts) > 1 and parts[0] == fallback_title:
        return " > ".join(parts[1:])
    return " > ".join(parts)


def chunk_markdown_file(
    file_path: Path,
    base_dir: Path,
    chunk_size: int,
    chunk_overlap: int,
) -> list[RawChunk]:
    """Split a Markdown file by headings and token budget while keeping metadata."""
    raw_text = file_path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []

    rel_path = file_path.relative_to(base_dir).as_posix()
    doc_id = file_path.stem
    doc_title = extract_markdown_title(raw_text, file_path.stem)

    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=HEADER_LEVELS,
        strip_headers=False,
    )
    token_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    header_docs = header_splitter.split_text(raw_text)
    if not header_docs:
        header_docs = token_splitter.create_documents([raw_text])

    split_docs = token_splitter.split_documents(header_docs)
    chunks: list[RawChunk] = []
    for idx, doc in enumerate(split_docs):
        content = doc.page_content.strip()
        if not content:
            continue
        section_heading = _format_section_heading(doc.metadata, doc_title)
        content_hash = compute_content_hash(doc_title, section_heading, content)
        chunks.append(
            RawChunk(
                doc_id=doc_id,
                doc_title=doc_title,
                section_heading=section_heading,
                source_path=rel_path,
                chunk_index=idx,
                content=content,
                content_hash=content_hash,
                metadata_json={
                    "doc_id": doc_id,
                    "doc_title": doc_title,
                    "section_heading": section_heading,
                    "source_path": rel_path,
                    "chunk_index": idx,
                    "file_type": "markdown",
                },
            )
        )
    return chunks


def chunk_pdf_file(
    file_path: Path,
    base_dir: Path,
    chunk_size: int,
    chunk_overlap: int,
) -> list[RawChunk]:
    """Extract text per page from a PDF file and split into token-sized chunks."""
    reader = PdfReader(str(file_path))
    rel_path = file_path.relative_to(base_dir).as_posix()
    doc_id = file_path.stem
    pdf_title = (reader.metadata.title or "").strip() if reader.metadata else ""
    doc_title = pdf_title or file_path.stem.replace("_", " ").replace("-", " ").title()

    token_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunks: list[RawChunk] = []
    chunk_idx = 0
    for page_number, page in enumerate(reader.pages, start=1):
        page_text = (page.extract_text() or "").strip()
        if not page_text:
            continue
        section_heading = f"Page {page_number}"
        for split_text in token_splitter.split_text(page_text):
            cleaned = split_text.strip()
            if not cleaned:
                continue
            content_hash = compute_content_hash(doc_title, section_heading, cleaned)
            chunks.append(
                RawChunk(
                    doc_id=doc_id,
                    doc_title=doc_title,
                    section_heading=section_heading,
                    source_path=rel_path,
                    chunk_index=chunk_idx,
                    content=cleaned,
                    content_hash=content_hash,
                    metadata_json={
                        "doc_id": doc_id,
                        "doc_title": doc_title,
                        "section_heading": section_heading,
                        "source_path": rel_path,
                        "chunk_index": chunk_idx,
                        "page_number": page_number,
                        "file_type": "pdf",
                    },
                )
            )
            chunk_idx += 1
    return chunks


def discover_documents(docs_dir: Path) -> list[Path]:
    """Return sorted list of supported source documents under docs_dir."""
    if not docs_dir.exists():
        raise FileNotFoundError(f"Documents directory not found: {docs_dir}")
    return sorted(
        path
        for path in docs_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def _batched(items: list[RawChunk], batch_size: int) -> Iterable[list[RawChunk]]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def _embed_chunks(
    chunks: list[RawChunk],
    embedding_client: EmbeddingClient,
    batch_size: int = 32,
) -> list[ChunkUpsertRecord]:
    records: list[ChunkUpsertRecord] = []
    for batch in _batched(chunks, batch_size):
        texts = [
            f"{chunk.doc_title} — {chunk.section_heading}\n\n{chunk.content}"
            for chunk in batch
        ]
        vectors = embedding_client.embed_documents(texts)
        for chunk, vector in zip(batch, vectors, strict=True):
            records.append(
                ChunkUpsertRecord(
                    doc_id=chunk.doc_id,
                    doc_title=chunk.doc_title,
                    section_heading=chunk.section_heading,
                    source_path=chunk.source_path,
                    chunk_index=chunk.chunk_index,
                    content=chunk.content,
                    content_hash=chunk.content_hash,
                    metadata_json=dict(chunk.metadata_json),
                    embedding=vector,
                )
            )
    return records


def ingest_directory(
    session: Session,
    embedding_client: EmbeddingClient,
    docs_dir: Path,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> IngestSummary:
    """Load, chunk, embed, and upsert all documents in docs_dir."""
    files = discover_documents(docs_dir)
    files_updated = 0
    files_skipped = 0
    chunks_written = 0

    for file_path in files:
        if file_path.suffix.lower() == ".md":
            raw_chunks = chunk_markdown_file(
                file_path=file_path,
                base_dir=docs_dir,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        else:
            raw_chunks = chunk_pdf_file(
                file_path=file_path,
                base_dir=docs_dir,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )

        if not raw_chunks:
            files_skipped += 1
            continue

        source_path = raw_chunks[0].source_path
        content_hashes = [chunk.content_hash for chunk in raw_chunks]
        if is_document_unchanged(session, source_path, content_hashes):
            files_skipped += 1
            continue

        records = _embed_chunks(raw_chunks, embedding_client)
        written, skipped = upsert_document_chunks(
            session=session,
            source_path=source_path,
            records=records,
        )
        if skipped:
            files_skipped += 1
        else:
            files_updated += 1
            chunks_written += written

    session.commit()
    return IngestSummary(
        files_discovered=len(files),
        files_updated=files_updated,
        files_skipped=files_skipped,
        chunks_written=chunks_written,
    )


def run_ingest(
    settings: Settings | None = None,
    docs_dir: Path | None = None,
) -> IngestSummary:
    """Initialize database schema and run document ingestion end to end."""
    cfg = settings or get_settings()
    target_dir = docs_dir or cfg.docs_dir
    engine = create_db_engine(cfg)
    init_db(engine)
    session_factory = create_session_factory(engine)
    embedding_client = get_embedding_client(cfg)

    with session_factory() as session:
        return ingest_directory(
            session=session,
            embedding_client=embedding_client,
            docs_dir=target_dir,
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
        )


def main() -> None:
    """CLI entrypoint for ingesting knowledge-base documents."""
    parser = argparse.ArgumentParser(
        description="Ingest FAQ and policy documents into Supabase pgvector."
    )
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=None,
        help="Optional override path to source documents directory.",
    )
    args = parser.parse_args()

    summary = run_ingest(docs_dir=args.docs_dir)
    print(
        f"Ingestion complete: discovered={summary.files_discovered}, "
        f"updated={summary.files_updated}, skipped={summary.files_skipped}, "
        f"chunks_written={summary.chunks_written}"
    )


if __name__ == "__main__":
    main()
