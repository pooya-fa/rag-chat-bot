"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()

# Qdrant
DEFAULT_QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
DEFAULT_QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "company_knowledge")
DEFAULT_VECTOR_SIZE = int(os.getenv("VECTOR_SIZE", "384"))
QDRANT_STARTUP_RETRIES = int(os.getenv("QDRANT_STARTUP_RETRIES", "10"))
QDRANT_RETRY_DELAY_SECONDS = float(os.getenv("QDRANT_RETRY_DELAY_SECONDS", "1.5"))
QDRANT_RECREATE_ON_STARTUP = os.getenv("QDRANT_RECREATE_ON_STARTUP", "true").lower() == "true"

# Redis
DEFAULT_REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
DEFAULT_REDIS_QUEUE = os.getenv("REDIS_QUEUE_NAME", "conversation_queue")

# Embeddings
DEFAULT_EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
)
USE_LOCAL_EMBEDDINGS = os.getenv("USE_LOCAL_EMBEDDINGS", "true").lower() == "true"

# Knowledge base
DEFAULT_KNOWLEDGE_FILE = os.getenv("KNOWLEDGE_FILE", "knowledge/knowledge.txt")
DEFAULT_CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "300"))
DEFAULT_CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))

# LLM
DEFAULT_OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
DEFAULT_OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
DEFAULT_OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# Application
STARTUP_STRICT = os.getenv("STARTUP_STRICT", "false").lower() == "true"
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
