"""FastAPI route dependencies for database access, authentication, and ML inference."""

import os
from typing import Optional
from fastapi import Depends
from sqlalchemy.orm import Session

from app.core.security import verify_api_key
from app.db.session import get_db
from app.ml.inference import TicketClassifier

_classifier_instance: Optional[TicketClassifier] = None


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
