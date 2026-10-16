"""Knowledge base ingestion CLI script.

Scans `backend/data/kb_docs/` for troubleshooting runbooks (.md, .txt, .pdf),
chunks documents, generates vector embeddings, and stores them in the database.
Skips documents with titles that are already present in the database.

Usage:
    python -m scripts.ingest_kb
    python -m scripts.ingest_kb --hashing
"""

import argparse
import os
import sys

from app.db.models import Document
from app.db.session import Base, SessionLocal, engine
from app.retrieval.embedder import HashingEmbedder, SentenceTransformerEmbedder
from app.retrieval.ingest import (
    DuplicateDocumentTitleError,
    extract_text_and_title,
    ingest_document,
)


def run_ingest(use_hashing: bool = False) -> None:
    backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    kb_dir = os.path.join(backend_dir, "data", "kb_docs")

    if not os.path.exists(kb_dir):
        print(f"Error: Knowledge base directory not found at {kb_dir}")
        sys.exit(1)

    # Ensure tables exist
    Base.metadata.create_all(bind=engine)

    # Select embedder
    if use_hashing:
        print("[Embedder] Using offline lexical HashingEmbedder (0 download, test mode)...")
        embedder = HashingEmbedder()
    else:
        print("[Embedder] Using local SentenceTransformerEmbedder (all-MiniLM-L6-v2)...")
        embedder = SentenceTransformerEmbedder()

    db = SessionLocal()
    try:
        files = sorted(os.listdir(kb_dir))
        supported_files = [f for f in files if f.endswith((".md", ".txt", ".pdf"))]

        print(f"\nFound {len(supported_files)} supported documents in {kb_dir}:")
        ingested_count = 0
        skipped_count = 0

        for filename in supported_files:
            file_path = os.path.join(kb_dir, filename)
            with open(file_path, "rb") as f:
                content_bytes = f.read()

            try:
                title, _ = extract_text_and_title(filename, content_bytes)
                existing = db.query(Document).filter(Document.title == title).first()
                if existing:
                    print(f"  [SKIP] '{title}' ({filename}) already exists in database (Source ID: {existing.source_id})")
                    skipped_count += 1
                    continue

                doc = ingest_document(
                    db=db,
                    filename=filename,
                    content_bytes=content_bytes,
                    embedder=embedder,
                )
                print(f"  [INGESTED] {doc.source_id}: '{doc.title}' ({doc.n_chunks} chunks, {filename})")
                ingested_count += 1

            except DuplicateDocumentTitleError:
                print(f"  [SKIP] Document '{filename}' title collision, skipped.")
                skipped_count += 1
            except Exception as exc:
                print(f"  [ERROR] Failed to ingest '{filename}': {exc}")

        print("\nIngestion Summary:")
        print(f"  Ingested: {ingested_count}")
        print(f"  Skipped:  {skipped_count}")
        print(f"  Total In Database: {db.query(Document).count()}")

    finally:
        db.close()


def main():
    parser = argparse.ArgumentParser(description="Ingest knowledge base runbooks into database")
    parser.add_argument(
        "--hashing",
        action="store_true",
        help="Use offline lexical HashingEmbedder instead of SentenceTransformer",
    )
    args = parser.parse_args()
    run_ingest(use_hashing=args.hashing)


if __name__ == "__main__":
    main()
