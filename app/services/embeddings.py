"""Text embedding service with local model and deterministic fallback."""

from __future__ import annotations

import hashlib
from typing import List

from app.config import DEFAULT_EMBEDDING_MODEL, DEFAULT_VECTOR_SIZE, USE_LOCAL_EMBEDDINGS


class EmbeddingService:
    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or DEFAULT_EMBEDDING_MODEL
        self.vector_size = DEFAULT_VECTOR_SIZE
        self._model = None
        self._error: Exception | None = None

    def _load_model(self):
        if self._model is not None:
            return self._model

        if not USE_LOCAL_EMBEDDINGS:
            return None

        try:
            from sentence_transformers import SentenceTransformer
        except Exception as exc:
            self._error = exc
            return None

        try:
            self._model = SentenceTransformer(self.model_name)
        except Exception as exc:
            self._error = exc
            self._model = None

        return self._model

    def _fallback_embedding(self, text: str) -> List[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [
            (digest[index % len(digest)] / 255.0) * 2 - 1
            for index in range(self.vector_size)
        ]

    def embed(self, text: str) -> List[float]:
        if not text:
            return [0.0] * self.vector_size

        model = self._load_model()
        if model is None:
            return self._fallback_embedding(text)

        try:
            vector = model.encode(text, normalize_embeddings=True)
            return vector.tolist() if hasattr(vector, "tolist") else list(vector)
        except Exception as exc:
            self._error = exc
            return self._fallback_embedding(text)
