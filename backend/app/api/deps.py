"""FastAPI route dependencies for database access, authentication, ML inference, and embeddings."""

import os
from typing import Optional
from sqlalchemy.orm import Session

from app.core.security import verify_api_key
from app.db.session import get_db
from app.ml.inference import TicketClassifier
from app.retrieval.embedder import BaseEmbedder, SentenceTransformerEmbedder

_classifier_instance: Optional[TicketClassifier] = None
_embedder_instance: Optional[BaseEmbedder] = None


def get_classifier() -> Optional[TicketClassifier]:
    """Dependency that lazily initializes and provides the TicketClassifier instance."""
    global _classifier_instance
    if _classifier_instance is None:
        backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        model_path = os.path.join(backend_dir, "models", "active", "model.joblib")
        if os.path.exists(model_path):
            try:
                _classifier_instance = TicketClassifier()
            except Exception:
                _classifier_instance = None
    return _classifier_instance


def get_embedder() -> BaseEmbedder:
    """Dependency that provides the configured vector embedder.

    In production/local runs, defaults to SentenceTransformerEmbedder.
    Can be overridden in test fixtures with HashingEmbedder for 100% offline testing.
    """
    global _embedder_instance
    if _embedder_instance is None:
        _embedder_instance = SentenceTransformerEmbedder()
    return _embedder_instance
