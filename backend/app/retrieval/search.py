"""Semantic vector search using unit-normalized dot products over knowledge base chunks."""

from typing import Any, Dict, List, Optional
import numpy as np
from sqlalchemy.orm import Session, joinedload

from app.db.models import Chunk, Document
from app.retrieval.embedder import BaseEmbedder


def search_kb(
    db: Session,
    query: str,
    k: int = 5,
    embedder: Optional[BaseEmbedder] = None,
) -> List[Dict[str, Any]]:
    r"""Retrieve top-k relevant knowledge base passages using cosine similarity.

    ARCHITECTURE / MATHEMATICS NOTE:
    Both query vectors and chunk embeddings are L2-normalized ($||\mathbf{u}||_2 = 1$).
    The cosine similarity between two unit vectors reduces directly to their dot product:
    $$\cos(\theta) = \frac{\mathbf{u} \cdot \mathbf{v}}{||\mathbf{u}|| \cdot ||\mathbf{v}||} = \mathbf{u} \cdot \mathbf{v}$$
    This allows exact, ultra-fast similarity computation without an external vector database.

    Args:
        db: Active database session.
        query: User search query or ticket symptom text.
        k: Maximum number of candidate passages to retrieve (default: 5).
        embedder: Embedding engine instance (must match the model used to embed chunks).

    Returns:
        List of dicts containing document_title, source_id, excerpt, score, and chunk_id.
    """
    clean_query = query.strip()
    if not clean_query or embedder is None:
        return []

    # Query vector is unit-normalized
    query_vec = embedder.embed([clean_query])[0]

    # Query only chunks whose parent document was embedded with the EXACT SAME model
    chunks = (
        db.query(Chunk)
        .join(Chunk.document)
        .options(joinedload(Chunk.document))
        .filter(Document.embedding_model == embedder.model_name)
        .all()
    )

    if not chunks:
        return []

    scored_chunks: List[Dict[str, Any]] = []

    for chunk in chunks:
        # Deserialize float32 byte array into numpy vector
        chunk_vec = np.frombuffer(chunk.embedding, dtype=np.float32)

        # Dot product of unit vectors equals cosine similarity
        sim = float(np.dot(query_vec, chunk_vec))

        scored_chunks.append({
            "chunk_id": chunk.id,
            "document_title": chunk.document.title,
            "source_id": chunk.source_id,
            "excerpt": chunk.text,
            "score": round(sim, 4),
        })

    # Sort descending by similarity score
    scored_chunks.sort(key=lambda x: x["score"], reverse=True)

    return scored_chunks[:k]
