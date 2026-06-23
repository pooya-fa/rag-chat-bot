"""Qdrant vector store with in-memory fallback for indexing and search."""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any

from app.config import (
    DEFAULT_QDRANT_COLLECTION,
    DEFAULT_QDRANT_URL,
    DEFAULT_VECTOR_SIZE,
    QDRANT_RETRY_DELAY_SECONDS,
    QDRANT_STARTUP_RETRIES,
)

logger = logging.getLogger("chatbot.qdrant")


class QdrantStore:
    def __init__(self, url: str | None = None, collection_name: str | None = None) -> None:
        self.url = url or DEFAULT_QDRANT_URL
        self.collection_name = collection_name or DEFAULT_QDRANT_COLLECTION
        self.vector_size = DEFAULT_VECTOR_SIZE
        self._memory_store: list[dict[str, Any]] = []
        self._client = None
        self._error: Exception | None = None
        self._using_qdrant = False

    @property
    def using_qdrant(self) -> bool:
        return self._using_qdrant

    def _connect(self):
        if self._client is not None:
            return self._client

        try:
            from qdrant_client import QdrantClient
        except Exception as exc:
            self._error = exc
            return None

        try:
            self._client = QdrantClient(url=self.url)
        except Exception as exc:
            self._error = exc
            return None

        return self._client

    def wait_for_ready(self, retries: int | None = None, delay: float | None = None) -> bool:
        retries = QDRANT_STARTUP_RETRIES if retries is None else retries
        delay = QDRANT_RETRY_DELAY_SECONDS if delay is None else delay

        for attempt in range(1, retries + 1):
            client = self._connect()
            if client is None:
                logger.warning(
                    "Qdrant client unavailable",
                    extra={"attempt": attempt, "retries": retries},
                )
            else:
                try:
                    client.get_collections()
                    logger.info("Qdrant is ready", extra={"url": self.url, "attempt": attempt})
                    return True
                except Exception as exc:
                    self._error = exc
                    logger.warning(
                        "Qdrant not ready yet",
                        extra={"attempt": attempt, "retries": retries, "error": str(exc)},
                    )

            if attempt < retries:
                time.sleep(delay)

        return False

    def recreate_collection(self) -> bool:
        client = self._connect()
        if client is None:
            return False

        try:
            from qdrant_client.http.models import Distance, VectorParams

            try:
                client.delete_collection(self.collection_name)
                logger.info("Removed existing collection", extra={"collection": self.collection_name})
            except Exception:
                pass

            client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=self.vector_size, distance=Distance.COSINE),
            )
            logger.info("Created collection", extra={"collection": self.collection_name})
            return True
        except Exception as exc:
            self._error = exc
            logger.exception("Failed to recreate Qdrant collection")
            return False

    def ensure_collection(self) -> bool:
        client = self._connect()
        if client is None:
            return False

        try:
            from qdrant_client.http.models import Distance, VectorParams

            try:
                client.get_collection(self.collection_name)
            except Exception:
                client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(size=self.vector_size, distance=Distance.COSINE),
                )
            return True
        except Exception as exc:
            self._error = exc
            return False

    def get_last_error(self) -> str | None:
        return str(self._error) if self._error else None

    def _sync_memory_store(self, chunks: list[str], embeddings: list[list[float]]) -> None:
        self._memory_store = [
            {"text": chunk, "embedding": embedding, "chunk_id": f"chunk_{index:03d}"}
            for index, (chunk, embedding) in enumerate(zip(chunks, embeddings))
        ]

    def index_chunks(
        self,
        chunks: list[str],
        embeddings: list[list[float]],
        *,
        recreate: bool = False,
    ) -> bool:
        if not chunks:
            return False

        self._sync_memory_store(chunks, embeddings)

        client = self._connect()
        if client is None:
            self._using_qdrant = False
            logger.warning(
                "Indexed in memory only (Qdrant unavailable)",
                extra={"chunks": len(chunks), "error": self.get_last_error()},
            )
            return False

        if recreate and not self.recreate_collection():
            self._using_qdrant = False
            logger.warning(
                "Indexed in memory only (collection recreate failed)",
                extra={"chunks": len(chunks), "error": self.get_last_error()},
            )
            return False

        if not self.ensure_collection():
            self._using_qdrant = False
            logger.warning(
                "Indexed in memory only (collection unavailable)",
                extra={"chunks": len(chunks), "error": self.get_last_error()},
            )
            return False

        try:
            from qdrant_client.http.models import PointStruct

            points = [
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=embedding,
                    payload={"text": chunk, "chunk_id": f"chunk_{index:03d}"},
                )
                for index, (chunk, embedding) in enumerate(zip(chunks, embeddings))
            ]
            client.upsert(collection_name=self.collection_name, points=points)
            self._using_qdrant = True
            logger.info(
                "Indexed in Qdrant with memory backup",
                extra={"chunks": len(chunks), "collection": self.collection_name},
            )
            return True
        except Exception as exc:
            self._error = exc
            self._using_qdrant = False
            logger.exception("Qdrant upsert failed; memory backup available")
            return False

    def _search_memory(self, embedding: list[float], limit: int) -> list[dict[str, Any]]:
        scored = [
            (self._cosine_similarity(embedding, item["embedding"]), item)
            for item in self._memory_store
        ]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [
            {"text": item["text"], "chunk_id": item["chunk_id"]}
            for _, item in scored[:limit]
        ]

    def search(self, embedding: list[float], limit: int = 5) -> list[dict[str, Any]]:
        client = self._connect()
        if client is not None and self.ensure_collection():
            try:
                results = client.search(
                    collection_name=self.collection_name,
                    query_vector=embedding,
                    limit=limit,
                )
                hits = [
                    {
                        "text": item.payload.get("text", ""),
                        "chunk_id": item.payload.get("chunk_id", ""),
                    }
                    for item in results
                ]
                if hits:
                    return hits
                if self._memory_store:
                    logger.warning("Qdrant returned no results; using memory fallback")
                    return self._search_memory(embedding, limit)
                return []
            except Exception as exc:
                self._error = exc
                logger.warning("Qdrant search failed; using memory fallback", exc_info=exc)

        return self._search_memory(embedding, limit)

    @staticmethod
    def _cosine_similarity(left: list[float], right: list[float]) -> float:
        if not left or not right:
            return 0.0

        common = min(len(left), len(right))
        dot = sum(left[i] * right[i] for i in range(common))
        left_norm = sum(v * v for v in left[:common]) ** 0.5
        right_norm = sum(v * v for v in right[:common]) ** 0.5

        if left_norm == 0 or right_norm == 0:
            return 0.0

        return dot / (left_norm * right_norm)
