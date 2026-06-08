# DOCIQ — RAG Document Intelligence

> A production-grade Retrieval-Augmented Generation (RAG) application built with React, FastAPI, ChromaDB, and Claude.

![RAG Architecture](docs/architecture.png)

## What This Is

DOCIQ lets users upload documents and ask questions about them. Instead of relying on LLM training data, answers are grounded exclusively in the uploaded content — eliminating hallucination and enabling verifiable, source-cited responses.

This project demonstrates the #1 most in-demand AI engineering skill in 2026: **production RAG systems**.

---

## Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────────┐
│              React Frontend             │
│  Document upload · Chat UI · Sources   │
└────────────────────┬────────────────────┘
                     │ HTTP
                     ▼
┌─────────────────────────────────────────┐
│           FastAPI Backend               │
│                                         │
│  1. Chunk text (400w, 20% overlap)      │
│  2. Embed via sentence-transformers     │
│  3. Store in ChromaDB (cosine sim)      │
│  4. Retrieve top-K at query time        │
│  5. Inject context → Claude API         │
└─────────────────────────────────────────┘
```

## Key Technical Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Chunk size | 400 words / 80 overlap | Balances precision vs. context richness |
| Embeddings | `all-MiniLM-L6-v2` | Fast, accurate, runs locally |
| Vector store | ChromaDB | Zero-config, cosine similarity, production-ready |
| Generation | Claude Sonnet 4 | Best reasoning quality for grounded Q&A |
| Retrieval | Dense (semantic) | Outperforms BM25 on paraphrased queries |

---

## Stack

**Frontend:** React 18 · Vite · CSS Modules  
**Backend:** FastAPI · ChromaDB · sentence-transformers · Anthropic SDK  
**Infrastructure:** Docker · Docker Compose  
**AI:** Claude claude-sonnet-4-20250514 via Anthropic API

---

## Getting Started

### Prerequisites
- [Docker](https://docs.docker.com/get-docker/) & Docker Compose
- [Anthropic API key](https://console.anthropic.com/)

### 1. Clone
```bash
git clone https://github.com/YOUR_USERNAME/dociq.git
cd dociq
```

### 2. Configure
```bash
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY
```

### 3. Run
```bash
docker-compose up --build
```

Open [http://localhost:5173](http://localhost:5173)

---

### Manual Setup (no Docker)

**Backend**
```bash
cd backend
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your_key_here
uvicorn main:app --reload --port 8000
```

**Frontend**
```bash
cd frontend
npm install
npm run dev
```

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Health check + doc count |
| `POST` | `/upload` | Ingest a document (multipart) |
| `GET` | `/documents` | List all indexed documents |
| `DELETE` | `/documents/{id}` | Remove a document |
| `POST` | `/query` | RAG query → grounded answer |

### Example Query
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the main chunking strategies?"}'
```

Response:
```json
{
  "answer": "The document describes two primary chunking strategies...",
  "sources": ["rag-overview.md"],
  "retrieved_chunks": [
    { "chunk": "Chunk size is a critical hyperparameter...", "doc_name": "rag-overview.md", "similarity": 0.91 }
  ]
}
```

---

## Production Roadmap

- [ ] Hybrid search (BM25 + dense retrieval)
- [ ] Query rewriting for better recall
- [ ] RAGAS evaluation metrics (faithfulness, relevance)
- [ ] Persistent ChromaDB (Docker volume)
- [ ] Multi-tenant support with auth
- [ ] Streaming responses via SSE
- [ ] PDF parsing with `pdfplumber`

---

## Why This Project Matters

RAG is the dominant pattern for enterprise AI in 2026. This project demonstrates:

- **Retrieval engineering** — chunking strategy, embedding selection, similarity search
- **LLM grounding** — preventing hallucination via system prompt constraints
- **Full-stack AI** — end-to-end from file upload to cited answer
- **Production thinking** — Docker, env config, error handling, typed API

---

## License

MIT
