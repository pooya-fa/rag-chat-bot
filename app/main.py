"""FastAPI application entry point."""

from __future__ import annotations

import logging
import re
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from starlette.staticfiles import StaticFiles

from app.config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_KNOWLEDGE_FILE,
    LOG_LEVEL,
    QDRANT_RECREATE_ON_STARTUP,
    STARTUP_STRICT,
)
from app.models import (
    ChatPayload,
    ChatResponse,
    EndConversationPayload,
    EndConversationResponse,
    SessionPayload,
    SessionResponse,
)
from app.services.embeddings import EmbeddingService
from app.services.llm import LLMService
from app.services.qdrant_store import QdrantStore
from app.services.redis_store import RedisStore

logger = logging.getLogger("chatbot.app")

STATIC_DIR = Path(__file__).parent / "static"


def configure_logging() -> None:
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    logging.getLogger("uvicorn.access").setLevel(getattr(logging, LOG_LEVEL, logging.INFO))


def chunk_text(
    content: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    cleaned = re.sub(r"\s+", " ", content).strip()
    if not cleaned:
        return []

    words = cleaned.split(" ")
    chunks: list[str] = []
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = max(0, end - overlap)

    return chunks


async def index_knowledge(app: FastAPI, knowledge_path: Path) -> None:
    content = knowledge_path.read_text(encoding="utf-8-sig")
    chunks = chunk_text(content)

    if not chunks:
        logger.warning("Knowledge file is empty", extra={"path": str(knowledge_path)})
        return

    qdrant_ready = app.state.qdrant_store.wait_for_ready()
    if not qdrant_ready:
        message = "Qdrant unreachable; using in-memory storage only"
        if STARTUP_STRICT:
            raise RuntimeError(message)
        logger.warning(
            message,
            extra={"url": app.state.qdrant_store.url, "error": app.state.qdrant_store.get_last_error()},
        )

    embeddings = [app.state.embedding_service.embed(chunk) for chunk in chunks]
    indexed_in_qdrant = app.state.qdrant_store.index_chunks(
        chunks,
        embeddings,
        recreate=qdrant_ready and QDRANT_RECREATE_ON_STARTUP,
    )

    storage = "qdrant+memory" if indexed_in_qdrant else "memory"
    logger.info(
        "Knowledge indexing complete",
        extra={"chunks": len(chunks), "storage": storage, "qdrant_ready": qdrant_ready},
    )

    if STARTUP_STRICT and qdrant_ready and not indexed_in_qdrant:
        raise RuntimeError("Failed to index knowledge into Qdrant")


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    logger.info("Starting application")

    knowledge_path = Path(DEFAULT_KNOWLEDGE_FILE)
    if not knowledge_path.exists():
        if STARTUP_STRICT:
            raise RuntimeError(f"Knowledge file not found: {knowledge_path}")
        logger.warning("Knowledge file not found", extra={"path": str(knowledge_path)})
    else:
        await index_knowledge(app, knowledge_path)

    yield
    logger.info("Shutting down application")


app = FastAPI(
    title="Persian RAG Chatbot",
    description="Knowledge-grounded Persian chatbot powered by FastAPI and Qdrant",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.state.embedding_service = EmbeddingService()
app.state.qdrant_store = QdrantStore()
app.state.redis_store = RedisStore()
app.state.llm_service = LLMService()

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("Unhandled error", extra={"method": request.method, "path": request.url.path})
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})

    duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
    logger.info(
        "Request completed",
        extra={
            "method": request.method,
            "path": request.url.path,
            "status_code": response.status_code,
            "duration_ms": duration_ms,
        },
    )
    return response


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/session", response_model=SessionResponse)
async def create_session(payload: SessionPayload) -> SessionResponse:
    session_id = uuid.uuid4().hex
    session_data = {
        "session_id": session_id,
        "user_info": {
            "first_name": payload.first_name,
            "last_name": payload.last_name,
            "phone": payload.phone,
            "email": payload.email,
        },
        "conversation": [],
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "active",
    }
    await app.state.redis_store.save_session(session_data)
    logger.info("Session created", extra={"session_id": session_id})
    return SessionResponse(session_id=session_id, status="active")


@app.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatPayload) -> ChatResponse:
    session = await app.state.redis_store.get_session(payload.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    history = session.get("conversation", [])
    query_embedding = app.state.embedding_service.embed(payload.message)
    context = app.state.qdrant_store.search(query_embedding, limit=5)
    reply = app.state.llm_service.generate_answer(payload.message, history, context)

    now = datetime.now(timezone.utc).isoformat()
    history.extend(
        [
            {"role": "user", "message": payload.message, "timestamp": now},
            {"role": "assistant", "message": reply, "timestamp": now},
        ]
    )
    session["conversation"] = history
    session["updated_at"] = now
    await app.state.redis_store.update_session(payload.session_id, session)

    logger.info(
        "Chat completed",
        extra={"session_id": payload.session_id, "context_used": len(context)},
    )
    return ChatResponse(
        session_id=payload.session_id,
        reply=reply,
        context_used=len(context),
    )


@app.post("/conversation/end", response_model=EndConversationResponse)
async def end_conversation(payload: EndConversationPayload) -> EndConversationResponse:
    session = await app.state.redis_store.get_session(payload.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    session["status"] = "ended"
    session["ended_at"] = datetime.now(timezone.utc).isoformat()
    await app.state.redis_store.update_session(payload.session_id, session)

    job_id = uuid.uuid4().hex
    await app.state.redis_store.enqueue(
        {
            "job_id": job_id,
            "session_id": payload.session_id,
            "user_info": session.get("user_info", {}),
            "conversation": session.get("conversation", []),
            "ended_at": session["ended_at"],
        }
    )
    logger.info("Conversation ended", extra={"session_id": payload.session_id, "job_id": job_id})
    return EndConversationResponse(session_id=payload.session_id, status="queued", job_id=job_id)
