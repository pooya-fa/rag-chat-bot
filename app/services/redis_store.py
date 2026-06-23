"""In-memory session store (Redis integration reserved for future use)."""

from __future__ import annotations

from typing import Any


class RedisStore:
    def __init__(self, url: str | None = None, queue_name: str | None = None) -> None:
        self.url = url
        self.queue_name = queue_name
        self._sessions: dict[str, dict[str, Any]] = {}
        self._queue: list[dict[str, Any]] = []

    async def save_session(self, session_data: dict[str, Any]) -> dict[str, Any]:
        self._sessions[session_data["session_id"]] = session_data
        return session_data

    async def get_session(self, session_id: str) -> dict[str, Any] | None:
        return self._sessions.get(session_id)

    async def update_session(self, session_id: str, session_data: dict[str, Any]) -> dict[str, Any]:
        self._sessions[session_id] = session_data
        return session_data

    async def enqueue(self, payload: dict[str, Any]) -> dict[str, Any]:
        self._queue.append(payload)
        return payload

    async def list_queue(self) -> list[dict[str, Any]]:
        return list(self._queue)
