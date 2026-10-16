"""Embedding providers with SentenceTransformer and offline HashingEmbedder."""

from abc import ABC, abstractmethod
from typing import Any, List, Optional
import numpy as np


class EmbeddingUnavailable(Exception):
    """Raised when an embedding model cannot be loaded or executed."""


class BaseEmbedder(ABC):
    """Abstract base class for vector embedding engines."""

    model_name: str
    dimension: int = 384

    @abstractmethod
    def embed(self, texts: List[str]) -> np.ndarray:
        """Encode a list of text strings into L2-normalized float32 vectors.

        Returns:
            2D numpy array of shape (len(texts), vector_dim) with unit-normalized rows.
        """
        pass


class SentenceTransformerEmbedder(BaseEmbedder):
    """Neural text embedder using local HuggingFace SentenceTransformer models."""

    dimension: int = 384

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self.dimension = 384
        self._model: Optional[Any] = None

    def _get_model(self) -> Any:
        """Lazy load model on first inference request."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name)
            except Exception as exc:
                raise EmbeddingUnavailable(
                    f"SentenceTransformer model '{self.model_name}' could not be initialized: {exc}"
                ) from exc
        return self._model

    def embed(self, texts: List[str]) -> np.ndarray:
        """Compute unit-normalized embeddings."""
        if not texts:
            return np.empty((0, 384), dtype=np.float32)

        model = self._get_model()
        try:
            embeddings = model.encode(
                texts,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            return np.asarray(embeddings, dtype=np.float32)
        except Exception as exc:
            raise EmbeddingUnavailable(f"Embedding computation failed: {exc}") from exc


class HashingEmbedder(BaseEmbedder):
    """Offline lexical embedder using feature hashing (zero download, zero external requests).

    TESTING / INTERVIEW NOTE:
    HashingEmbedder maps n-grams directly into a fixed 256-dimensional space using
    murmurhash. It runs in microseconds, requires no model downloads or internet connection,
    and serves as our evaluation baseline and offline test fixture.
    """

    def __init__(self, model_name: str = "lexical-hashing-v1", n_features: int = 256) -> None:
        self.model_name = model_name
        self.n_features = n_features
        self.dimension = n_features
        from sklearn.feature_extraction.text import HashingVectorizer

        self._vectorizer = HashingVectorizer(
            n_features=n_features,
            norm="l2",
            alternate_sign=False,
        )

    def embed(self, texts: List[str]) -> np.ndarray:
        """Compute L2-normalized lexical hash vectors."""
        if not texts:
            return np.empty((0, self.n_features), dtype=np.float32)

        # HashingVectorizer with norm='l2' produces unit vectors
        mat = self._vectorizer.transform(texts)
        return mat.toarray().astype(np.float32)
