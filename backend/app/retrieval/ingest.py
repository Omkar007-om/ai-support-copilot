"""Document ingestion engine for .txt, .md, and .pdf files with PyMuPDF."""

import os
from typing import List, Optional, Tuple
import pymupdf as fitz
import numpy as np
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.db.models import Chunk, Document
from app.retrieval.chunking import chunk_text
from app.retrieval.embedder import BaseEmbedder

MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB


class DuplicateDocumentTitleError(Exception):
    """Raised when attempting to ingest a document with an already existing title."""


class InvalidDocumentError(Exception):
    """Raised when an uploaded document is unsupported, empty, or scanned."""


def extract_text_and_title(filename: str, content_bytes: bytes) -> Tuple[str, str]:
    """Parse document bytes and extract clean text and document title.

    Supported formats: .txt, .md, .pdf
    """
    if len(content_bytes) > MAX_FILE_SIZE_BYTES:
        raise InvalidDocumentError(f"File size exceeds maximum allowed limit of 5 MB ({len(content_bytes)} bytes).")

    if not content_bytes or len(content_bytes.strip()) == 0:
        raise InvalidDocumentError("Uploaded file is empty (0 bytes).")

    _, ext = os.path.splitext(filename.lower())

    if ext in (".txt", ".md"):
        try:
            full_text = content_bytes.decode("utf-8").strip()
        except UnicodeDecodeError:
            try:
                full_text = content_bytes.decode("latin-1").strip()
            except Exception as exc:
                raise InvalidDocumentError(f"Could not decode text file: {exc}") from exc

        if not full_text:
            raise InvalidDocumentError("File contains no readable text.")

        # Title: First non-empty line (stripping markdown headers like '#')
        lines = [line.strip() for line in full_text.splitlines() if line.strip()]
        if not lines:
            raise InvalidDocumentError("File contains only whitespace.")

        first_line = lines[0].lstrip("#").lstrip("*").strip()
        title = first_line[:150] if first_line else filename

        return title, full_text

    elif ext == ".pdf":
        try:
            doc = fitz.open(stream=content_bytes, filetype="pdf")
        except Exception as exc:
            raise InvalidDocumentError(f"Invalid or corrupted PDF file: {exc}") from exc

        page_texts: List[str] = []
        for page in doc:
            t = page.get_text()
            if t and t.strip():
                page_texts.append(t.strip())

        full_text = "\n\n".join(page_texts).strip()
        if not full_text:
            raise InvalidDocumentError(
                "PDF contains no extractable text (document is scanned image-only or blank)."
            )

        # Title extraction: check PDF metadata title or use first line
        meta_title = (doc.metadata.get("title") or "").strip() if doc.metadata else ""
        if meta_title and len(meta_title) >= 3:
            title = meta_title[:150]
        else:
            first_line = full_text.splitlines()[0].lstrip("#").strip()
            title = first_line[:150] if first_line else filename

        return title, full_text

    else:
        raise InvalidDocumentError(
            f"Unsupported file format '{ext}'. Only .txt, .md, and .pdf are supported."
        )


def ingest_document(
    db: Session,
    filename: str,
    content_bytes: bytes,
    embedder: BaseEmbedder,
    custom_title: Optional[str] = None,
) -> Document:
    """Ingest a support document into the knowledge base.

    1. Validates size, format, and content.
    2. Extracts title and text.
    3. Checks for duplicate title (raises DuplicateDocumentTitleError).
    4. Generates source ID (e.g. KB-0001).
    5. Chunks text using paragraph-sentence strategy with word-boundary overlap.
    6. Generates L2-normalized float32 embeddings.
    7. Atomically persists Document and Chunk rows.
    """
    extracted_title, full_text = extract_text_and_title(filename, content_bytes)
    title = (custom_title or extracted_title).strip()

    # Check for title uniqueness
    existing = db.query(Document).filter(Document.title == title).first()
    if existing:
        raise DuplicateDocumentTitleError(f"Document with title '{title}' already exists in knowledge base.")

    # Determine next document source_id (KB-0001 format)
    doc_count = db.query(func.count(Document.id)).scalar() or 0
    source_id = f"KB-{doc_count + 1:04d}"

    # Chunk text
    raw_chunks = chunk_text(full_text, max_chars=800, overlap_chars=150)
    if not raw_chunks:
        raise InvalidDocumentError("Document produced 0 text chunks after processing.")

    # Compute vector embeddings (float32 unit vectors)
    vectors = embedder.embed(raw_chunks)

    # Create Document record
    doc = Document(
        source_id=source_id,
        title=title,
        filename=filename,
        embedding_model=embedder.model_name,
        n_chunks=len(raw_chunks),
    )
    db.add(doc)
    db.flush()  # assign doc.id

    # Create Chunk records
    for idx, (chunk_str, vec) in enumerate(zip(raw_chunks, vectors)):
        chunk_source_id = f"{doc.source_id}#{idx + 1}"
        chunk_obj = Chunk(
            document_id=doc.id,
            chunk_index=idx + 1,
            source_id=chunk_source_id,
            text=chunk_str,
            embedding=vec.astype(np.float32).tobytes(),
        )
        db.add(chunk_obj)

    db.commit()
    db.refresh(doc)
    return doc
