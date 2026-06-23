"""Pydantic request and response models."""

from __future__ import annotations

from pydantic import BaseModel, Field


class SessionPayload(BaseModel):
    first_name: str = Field(..., min_length=1)
    last_name: str = Field(..., min_length=1)
    phone: str = Field(..., min_length=1)
    email: str | None = None


class ChatPayload(BaseModel):
    session_id: str = Field(..., min_length=1)
    message: str = Field(..., min_length=1)


class EndConversationPayload(BaseModel):
    session_id: str = Field(..., min_length=1)


class SessionResponse(BaseModel):
    session_id: str
    status: str


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    context_used: int


class EndConversationResponse(BaseModel):
    session_id: str
    status: str
    job_id: str
