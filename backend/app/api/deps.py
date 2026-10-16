"""FastAPI route dependencies for database access, authentication, ML inference, embeddings, and LLM client."""

import os
from typing import Optional
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.security import verify_api_key
from app.db.session import get_db
from app.llm.providers import OpenAICompatibleClient
from app.ml.inference import TicketClassifier
from app.retrieval.embedder import BaseEmbedder, SentenceTransformerEmbedder

_classifier_instance: Optional[TicketClassifier] = None
_embedder_instance: Optional[BaseEmbedder] = None
_llm_client_instance: Optional[OpenAICompatibleClient] = None


def get_classifier() -> Optional[TicketClassifier]:
    """Dependency that lazily initializes and provides the TicketClassifier instance.

    HOT-RELOAD NOTE:
    Every request checks the file modification timestamp of models/active/model.joblib.
    If a new model was promoted or rolled back on disk, the in-memory pipeline is reloaded
    immediately with zero downtime.
    """
    global _classifier_instance
    if _classifier_instance is None:
        backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        model_path = os.path.join(backend_dir, "models", "active", "model.joblib")
        if os.path.exists(model_path):
            try:
                _classifier_instance = TicketClassifier()
            except Exception:
                _classifier_instance = None
    else:
        _classifier_instance.check_for_reload()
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


def get_llm_client() -> Optional[OpenAICompatibleClient]:
    """Dependency that provides the configured OpenAI-compatible LLM client.

    Returns None if LLM_PROVIDER is 'none' or unconfigured.
    """
    global _llm_client_instance
    if settings.LLM_PROVIDER == "none":
        return None

    if _llm_client_instance is None:
        _llm_client_instance = OpenAICompatibleClient()
    return _llm_client_instance
