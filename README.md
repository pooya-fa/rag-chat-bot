# Persian RAG Chatbot

A knowledge-grounded Persian chatbot built with **FastAPI**, **Qdrant**, and **OpenAI-compatible LLMs**. The assistant answers questions strictly from your company knowledge base — no hallucinated or external information.

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-green.svg)
![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)

## Features

- **RAG pipeline** — chunks knowledge, embeds with a multilingual model, stores vectors in Qdrant
- **Persian-first UI** — RTL chat interface with session management
- **Strict grounding** — LLM prompt restricts answers to retrieved context only
- **Resilient storage** — Qdrant with in-memory fallback if the vector DB is unavailable
- **Docker support** — Qdrant and Redis via Docker Compose

## Architecture

```
knowledge/knowledge.txt
        │
        ▼
  Chunk + Embed (sentence-transformers)
        │
        ▼
   Qdrant (vector search)
        │
        ▼
  Retrieved context + user question
        │
        ▼
  OpenAI-compatible LLM → Persian answer
```

## Project Structure

```
.
├── app/
│   ├── main.py              # FastAPI app and routes
│   ├── config.py            # Environment configuration
│   ├── models.py            # Pydantic schemas
│   ├── services/
│   │   ├── embeddings.py    # Text embedding service
│   │   ├── qdrant_store.py  # Vector store (Qdrant + memory fallback)
│   │   ├── llm.py           # LLM answer generation
│   │   └── redis_store.py   # Session store (in-memory)
│   └── static/
│       └── index.html       # Chat UI
├── knowledge/
│   └── knowledge.txt        # Company knowledge base
├── tests/
│   └── test_app.py
├── docker-compose.yml
├── requirements.txt
├── requirements-dev.txt
└── .env.example
```

## Prerequisites

- Python 3.11+
- Docker & Docker Compose (for Qdrant)
- OpenAI-compatible API key (OpenAI, Azure OpenAI, or compatible proxy)

## Quick Start

### 1. Clone and set up the environment

```bash
git clone https://github.com/YOUR_USERNAME/persian-rag-chatbot.git
cd persian-rag-chatbot

python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` and set your API key:

```env
OPENAI_API_KEY=your-api-key-here
OPENAI_BASE_URL=https://api.openai.com/v1
```

> **Important:** Never commit your `.env` file. It is listed in `.gitignore`.

### 3. Start infrastructure

```bash
docker compose up -d
```

Wait a few seconds for Qdrant to become ready.

### 4. Run the application

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

## Updating the Knowledge Base

1. Edit `knowledge/knowledge.txt` with your company information
2. Restart the application — knowledge is re-indexed on startup

When Qdrant is running, the collection is recreated by default (`QDRANT_RECREATE_ON_STARTUP=true`) so changes are picked up cleanly.

## API Endpoints

| Method | Endpoint            | Description              |
|--------|---------------------|--------------------------|
| GET    | `/`                 | Chat UI                  |
| GET    | `/health`           | Health check             |
| POST   | `/session`          | Create a chat session    |
| POST   | `/chat`             | Send a message           |
| POST   | `/conversation/end` | End session and queue log |

### Example: Chat request

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "YOUR_SESSION_ID", "message": "خدمات فروش چیست؟"}'
```

## Configuration

| Variable                     | Default                                                          | Description                          |
|------------------------------|------------------------------------------------------------------|--------------------------------------|
| `OPENAI_API_KEY`             | —                                                                | LLM API key                          |
| `OPENAI_BASE_URL`            | `https://api.openai.com/v1`                                      | OpenAI-compatible base URL           |
| `OPENAI_MODEL`               | `gpt-4o-mini`                                                    | Chat model name                      |
| `EMBEDDING_MODEL`            | `paraphrase-multilingual-MiniLM-L12-v2`                          | Sentence-transformers model          |
| `QDRANT_URL`                 | `http://localhost:6333`                                          | Qdrant HTTP endpoint                 |
| `KNOWLEDGE_FILE`             | `knowledge/knowledge.txt`                                        | Path to knowledge source             |
| `QDRANT_RECREATE_ON_STARTUP` | `true`                                                           | Recreate collection on each startup  |
| `STARTUP_STRICT`             | `false`                                                          | Fail startup if indexing fails       |

See `.env.example` for the full list.

## Running Tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Troubleshooting

**Bot always says "not in knowledge" after starting Docker**

- Ensure Qdrant is running before uvicorn: `docker compose up -d`
- Check startup logs for `Indexed in Qdrant with memory backup`
- Reset Qdrant data if needed:
  ```bash
  docker compose down
  rm -rf qdrant_storage   # Windows: Remove-Item -Recurse qdrant_storage
  docker compose up -d
  ```

**Slow first startup**

- The embedding model downloads on first run (~400 MB). Subsequent starts are faster.

**Qdrant dashboard**

- [http://localhost:6333/dashboard](http://localhost:6333/dashboard)

## Tech Stack

- [FastAPI](https://fastapi.tiangolo.com/) — async web framework
- [Qdrant](https://qdrant.tech/) — vector database
- [sentence-transformers](https://www.sbert.net/) — multilingual embeddings
- [OpenAI API](https://platform.openai.com/) — LLM generation (compatible endpoints supported)

## License

MIT
