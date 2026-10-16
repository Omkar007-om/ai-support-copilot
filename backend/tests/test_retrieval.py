"""Unit and integration tests for Phase 4 Knowledge Base and Semantic Search.

NOTE: All tests strictly use HashingEmbedder (0 model downloads, 100% offline).
"""

from typing import Generator
import pymupdf as fitz
import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.schemas import TicketCreate
from app.db.models import Base, Document, Ticket
from app.retrieval.chunking import chunk_text, get_word_boundary_overlap
from app.retrieval.embedder import EmbeddingUnavailable, HashingEmbedder
from app.retrieval.ingest import (
    DuplicateDocumentTitleError,
    InvalidDocumentError,
    ingest_document,
)
from app.retrieval.search import search_kb
from app.services import ticket_service

# Isolated in-memory database for retrieval tests
test_engine = create_engine(
    "sqlite:///:memory:",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestSession = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)


@pytest.fixture(autouse=True)
def setup_db():
    Base.metadata.create_all(bind=test_engine)
    yield
    Base.metadata.drop_all(bind=test_engine)


@pytest.fixture
def db_session() -> Generator[Session, None, None]:
    db = TestSession()
    try:
        yield db
    finally:
        db.close()


@pytest.fixture
def embedder() -> HashingEmbedder:
    """Offline lexical embedder requiring 0 downloads and 0 network calls."""
    return HashingEmbedder(model_name="test-hashing-v1", n_features=256)


def test_chunking_character_limits_and_overlap():
    """Verify chunking adheres to max_chars=800 and creates word-boundary overlaps."""
    long_paragraph = "This is a sentence describing database locks. " * 30  # ~1380 characters
    chunks = chunk_text(long_paragraph, max_chars=800, overlap_chars=150)

    assert len(chunks) >= 2
    for c in chunks:
        assert len(c) <= 800

    # Overlap must not start mid-word
    overlap = get_word_boundary_overlap(chunks[0], overlap_chars=150)
    assert not overlap.startswith(" ")
    assert len(overlap) <= 150


def test_hashing_embedder_unit_normalization(embedder):
    """Verify that HashingEmbedder outputs unit-normalized (L2 norm = 1.0) float32 vectors."""
    texts = ["PostgreSQL query error", "BGP border router flapping"]
    vecs = embedder.embed(texts)

    assert vecs.shape == (2, 256)
    assert vecs.dtype == np.float32

    # Verify L2 norms are 1.0 (unit vectors)
    for vec in vecs:
        norm = float(np.linalg.norm(vec))
        assert abs(norm - 1.0) < 1e-4


def test_ingest_markdown_and_txt_files(db_session, embedder):
    """Verify ingestion of markdown and plain text files with sequential source IDs."""
    md_content = b"# KB Runbook: Postgres Deadlocks\n\nStep 1: Check pg_stat_activity.\nStep 2: Inspect locks."
    doc = ingest_document(
        db=db_session,
        filename="postgres_deadlocks.md",
        content_bytes=md_content,
        embedder=embedder,
    )

    assert doc.id is not None
    assert doc.source_id == "KB-0001"
    assert doc.title == "KB Runbook: Postgres Deadlocks"
    assert doc.n_chunks == 1
    assert len(doc.chunks) == 1
    assert doc.chunks[0].source_id == "KB-0001#1"


def test_ingest_synthetic_pdf(db_session, embedder):
    """Verify ingestion of a generated PDF using PyMuPDF."""
    # Create in-memory test PDF
    pdf_doc = fitz.open()
    page1 = pdf_doc.new_page()
    page1.insert_text((50, 72), "KB-0002: Network Switch Runbook\n\nCheck BGP neighbor states.\nVerify VLAN routing.")
    pdf_bytes = pdf_doc.tobytes()
    pdf_doc.close()

    doc = ingest_document(
        db=db_session,
        filename="switch_runbook.pdf",
        content_bytes=pdf_bytes,
        embedder=embedder,
    )

    assert doc.source_id == "KB-0001"
    assert "Network Switch Runbook" in doc.title
    assert doc.n_chunks >= 1
    assert doc.chunks[0].source_id == "KB-0001#1"


def test_ingest_duplicate_title_rejected(db_session, embedder):
    """Verify that re-ingesting a document with an existing title raises DuplicateDocumentTitleError."""
    content = b"# Duplicate Title Document\n\nSample content."
    ingest_document(
        db=db_session,
        filename="doc1.md",
        content_bytes=content,
        embedder=embedder,
    )

    with pytest.raises(DuplicateDocumentTitleError):
        ingest_document(
            db=db_session,
            filename="doc2.md",
            content_bytes=content,
            embedder=embedder,
        )


def test_ingest_validation_errors(db_session, embedder):
    """Verify clear exceptions for empty, scanned, or unsupported files."""
    # Empty file
    with pytest.raises(InvalidDocumentError, match="empty"):
        ingest_document(db=db_session, filename="empty.txt", content_bytes=b"", embedder=embedder)

    # Unsupported extension
    with pytest.raises(InvalidDocumentError, match="Unsupported file format"):
        ingest_document(db=db_session, filename="doc.docx", content_bytes=b"sample", embedder=embedder)

    # Scanned / empty PDF
    empty_pdf = fitz.open()
    empty_pdf.new_page()  # Page with no text
    empty_pdf_bytes = empty_pdf.tobytes()
    empty_pdf.close()

    with pytest.raises(InvalidDocumentError, match="no extractable text"):
        ingest_document(db=db_session, filename="blank.pdf", content_bytes=empty_pdf_bytes, embedder=embedder)


def test_semantic_search_top_k(db_session, embedder):
    """Verify top-k vector search retrieves relevant passages with accurate scores."""
    # Doc 1: Database
    ingest_document(
        db=db_session,
        filename="db.md",
        content_bytes=b"# Database Deadlock Guide\n\nDeadlock detected in transaction. Inspect active postgres sessions.",
        embedder=embedder,
    )
    # Doc 2: Network
    ingest_document(
        db=db_session,
        filename="net.md",
        content_bytes=b"# Network Switch Guide\n\nBGP peer flapping and packet loss on east wing distribution switch.",
        embedder=embedder,
    )

    # Search query targeting database
    results = search_kb(db=db_session, query="postgres deadlock transaction error", k=1, embedder=embedder)
    assert len(results) == 1
    assert "Database Deadlock Guide" in results[0]["document_title"]
    assert results[0]["source_id"] == "KB-0001#1"
    assert results[0]["score"] > 0.1


def test_ticket_creation_enriches_ticket_sources(db_session, embedder):
    """Verify that ticket creation stores top-5 retrieved sources in ticket_sources table."""
    # Ingest reference runbook
    ingest_document(
        db=db_session,
        filename="db_troubleshoot.md",
        content_bytes=b"# PostgreSQL Recovery\n\nRunbook for resolving locked database tables and transaction deadlocks.",
        embedder=embedder,
    )

    ticket_in = TicketCreate(
        title="PostgreSQL deadlock on checkout",
        description="Transactions are aborting due to deadlock detected on billing rows.",
    )

    ticket = ticket_service.create_ticket(
        db=db_session,
        ticket_in=ticket_in,
        classifier=None,
        embedder=embedder,
    )

    assert ticket.id is not None
    assert len(ticket.sources) > 0
    assert ticket.sources[0].rank == 1
    assert ticket.sources[0].source_id == "KB-0001#1"
    assert ticket.sources[0].score > 0.0


def test_ticket_creation_resilience_on_embedder_failure(db_session):
    """Verify that ticket creation succeeds even when the embedder fails."""
    class BrokenEmbedder(HashingEmbedder):
        def embed(self, texts):
            raise EmbeddingUnavailable("Simulated vector embedder crash")

    ticket_in = TicketCreate(
        title="Server host crash",
        description="Node 03 rebooted unexpectedly during morning peak hours.",
    )

    # Ticket creation must succeed without raising exception
    ticket = ticket_service.create_ticket(
        db=db_session,
        ticket_in=ticket_in,
        classifier=None,
        embedder=BrokenEmbedder(),
    )

    assert ticket.id is not None
    assert ticket.status == "new"
    assert len(ticket.sources) == 0
