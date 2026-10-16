"""Inference engine for ticket category prediction and confidence scoring."""

import json
import os
from typing import Any, Dict, List, Optional

import joblib
import numpy as np

from app.ml.text import build_ticket_text


class TicketClassifier:
    """Production runtime classifier for support tickets.

    SECURITY WARNING:
        This class uses `joblib.load()`, which deserializes Python objects using `pickle`.
        Unpickling untrusted files can execute arbitrary bytecode.
        Only load model files generated internally by this pipeline in the designated
        models directory. Never load untrusted external models.
    """

    def __init__(self, model_dir: Optional[str] = None) -> None:
        if model_dir is None:
            backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            self.model_dir = os.path.join(backend_dir, "models", "active")
        else:
            self.model_dir = model_dir

        self.model_path = os.path.join(self.model_dir, "model.joblib")
        self.metadata_path = os.path.join(self.model_dir, "metadata.json")

        self.pipeline: Any = None
        self.metadata: Dict[str, Any] = {}
        self.version: str = "unknown"
        self._last_mtime: float = -1.0

        self.load_model()

    def load_model(self) -> None:
        """Load or reload model and metadata from disk if the artifact has changed."""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Active model not found at {self.model_path}. "
                "Ensure Phase 2 baseline training has been executed."
            )

        current_mtime = os.path.getmtime(self.model_path)
        if current_mtime == self._last_mtime and self.pipeline is not None:
            return

        # Load pipeline and metadata
        self.pipeline = joblib.load(self.model_path)
        self._last_mtime = current_mtime

        if os.path.exists(self.metadata_path):
            try:
                with open(self.metadata_path, "r", encoding="utf-8") as f:
                    self.metadata = json.load(f)
                self.version = self.metadata.get("version", "v1")
            except Exception:
                self.metadata = {}
                self.version = "v1"
        else:
            self.version = "v1"

    def check_for_reload(self) -> bool:
        """Check if model.joblib on disk was updated (e.g. by promotion or rollback) and reload.

        Returns:
            True if a new model was reloaded, False otherwise.
        """
        if not os.path.exists(self.model_path):
            return False
        current_mtime = os.path.getmtime(self.model_path)
        if current_mtime != self._last_mtime:
            self.load_model()
            return True
        return False

    @property
    def classes_(self) -> List[str]:
        """Return list of category class labels recognized by the active pipeline."""
        if self.pipeline is not None and hasattr(self.pipeline, "classes_"):
            return list(self.pipeline.classes_)
        return []

    def predict(
        self,
        title: str,
        description: str,
        error_message: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Perform category inference with calibrated confidence and top-3 ranking.

        Args:
            title: Ticket title / subject.
            description: Ticket body text.
            error_message: Optional error log or stack trace.

        Returns:
            Dict containing:
                - category: predicted category name (model guess, not verified fact)
                - confidence: calibrated probability (0.0 to 1.0)
                - top3: list of dicts with {"category": str, "probability": float}
                - model_version: active model version string

        Raises:
            ValueError: If input text is completely empty.
        """
        # Ensure fresh model if modified on disk
        self.check_for_reload()

        clean_text = build_ticket_text(title, description, error_message)
        if not clean_text or not clean_text.strip():
            raise ValueError("Ticket text is empty. Title or description is required for classification.")

        classes = list(self.pipeline.classes_)

        # Logistic Regression outputs calibrated probabilities
        if hasattr(self.pipeline, "predict_proba"):
            probs = self.pipeline.predict_proba([clean_text])[0]
        else:
            # Fallback for models without predict_proba
            pred_idx = self.pipeline.predict([clean_text])[0]
            probs = np.zeros(len(classes))
            if pred_idx in classes:
                probs[classes.index(pred_idx)] = 1.0

        top_indices = np.argsort(probs)[::-1]
        best_idx = int(top_indices[0])

        top3 = [
            {
                "category": str(classes[idx]),
                "probability": round(float(probs[idx]), 4),
            }
            for idx in top_indices[:3]
        ]

        return {
            "category": str(classes[best_idx]),
            "confidence": round(float(probs[best_idx]), 4),
            "top3": top3,
            "model_version": self.version,
        }
