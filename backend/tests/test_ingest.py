"""Tests for document discovery, Markdown chunking, and ingestion orchestration."""

from pathlib import Path
from unittest.mock import MagicMock

from app import ingest
from app.ingest import (
    chunk_markdown_file,
    discover_documents,
    extract_markdown_title,
    ingest_directory,
)


class _FakeEmbeddings:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.1, 0.2, 0.3]


def test_extract_markdown_title_uses_h1_or_fallback() -> None:
    assert extract_markdown_title("# Exit Load Rules\n\nBody", "fallback") == "Exit Load Rules"
    assert extract_markdown_title("No heading here", "sip_pause-guide") == "Sip Pause Guide"


def test_chunk_markdown_file_preserves_title_and_sections(tmp_path: Path) -> None:
    doc_path = tmp_path / "sample_faq.md"
    doc_path.write_text(
        "# SIP Rules\n\n## Pausing a SIP\nSubmit 10 days before debit.\n\n"
        "## Stopping a SIP\nTakes 7 to 10 business days.\n",
        encoding="utf-8",
    )

    chunks = chunk_markdown_file(
        file_path=doc_path,
        base_dir=tmp_path,
        chunk_size=500,
        chunk_overlap=80,
    )

    assert len(chunks) == 2
    assert chunks[0].doc_title == "SIP Rules"
    assert chunks[0].section_heading == "Pausing a SIP"
    assert chunks[1].section_heading == "Stopping a SIP"
    assert chunks[0].source_path == "sample_faq.md"
    assert chunks[0].metadata_json["doc_title"] == "SIP Rules"


def test_discover_documents_filters_and_sorts(tmp_path: Path) -> None:
    (tmp_path / "b.md").write_text("# B", encoding="utf-8")
    (tmp_path / "a.md").write_text("# A", encoding="utf-8")
    (tmp_path / "ignore.txt").write_text("ignored", encoding="utf-8")

    found = discover_documents(tmp_path)
    assert [p.name for p in found] == ["a.md", "b.md"]


def test_ingest_directory_reports_updated_and_skipped(
    tmp_path: Path, monkeypatch
) -> None:
    (tmp_path / "kyc.md").write_text("# KYC\n\n## Docs\nPAN and Aadhaar.", encoding="utf-8")
    (tmp_path / "sip.md").write_text("# SIP\n\n## Pause\nUp to 3 months.", encoding="utf-8")

    calls: list[tuple[str, int]] = []

    def fake_upsert(session, source_path: str, records) -> tuple[int, bool]:
        calls.append((source_path, len(records)))
        if source_path == "kyc.md":
            return len(records), False
        return 0, True

    monkeypatch.setattr(ingest, "is_document_unchanged", lambda s, p, h: p == "sip.md")
    monkeypatch.setattr(ingest, "upsert_document_chunks", fake_upsert)
    fake_session = MagicMock()

    summary = ingest_directory(
        session=fake_session,
        embedding_client=_FakeEmbeddings(),
        docs_dir=tmp_path,
        chunk_size=500,
        chunk_overlap=80,
    )

    assert summary.files_discovered == 2
    assert summary.files_updated == 1
    assert summary.files_skipped == 1
    assert summary.chunks_written == 1
    assert calls == [("kyc.md", 1)]
    fake_session.commit.assert_called_once()
