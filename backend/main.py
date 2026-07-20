"""
DOCIQ — RAG Document Intelligence Backend
FastAPI + ChromaDB + Anthropic SDK

Install:
    pip install -r requirements.txt

Run:
    uvicorn main:app --reload --port 8000
"""

import os
import uuid
from typing import List, Optional

import anthropic
import chromadb
from chromadb.config import Settings
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from chunking import chunk_text, extract_text

# ── Config ────────────────────────────────────────────────────────────────────
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_data")
CORS_ORIGINS = os.getenv(
    "CORS_ORIGINS", "http://localhost:5173,http://localhost:3000"
).split(",")
TOP_K = 3                   # retrieved chunks per query
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
MODEL = "claude-sonnet-5"

if not ANTHROPIC_API_KEY:
    raise RuntimeError(
        "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key."
    )

# ── Init ──────────────────────────────────────────────────────────────────────
app = FastAPI(title="DOCIQ RAG API", version="1.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

anthropic_client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

embed_fn = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
chroma_client = chromadb.PersistentClient(
    path=CHROMA_DIR, settings=Settings(anonymized_telemetry=False)
)
collection = chroma_client.get_or_create_collection(
    name="documents",
    embedding_function=embed_fn,
    metadata={"hnsw:space": "cosine"},
)


def _load_registry() -> dict[str, dict]:
    """Rebuild the document registry from what's already persisted in Chroma."""
    registry: dict[str, dict] = {}
    existing = collection.get(include=["metadatas"])
    for meta in existing["metadatas"] or []:
        doc_id = meta["doc_id"]
        entry = registry.setdefault(
            doc_id, {"name": meta["doc_name"], "chunk_count": 0, "doc_id": doc_id}
        )
        entry["chunk_count"] += 1
    return registry


doc_registry: dict[str, dict] = _load_registry()

# ── Prompt ────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a precise document Q&A assistant powered by RAG (Retrieval-Augmented Generation).

Rules:
1. Answer ONLY using the provided context. Do NOT use prior knowledge.
2. If the answer is not in the context, say: "I don't have enough context to answer that."
3. Be concise and cite the source document naturally in your answer.
4. Never mention "chunks", "context", or internal RAG mechanics in your response.
"""

# ── Routes ────────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str
    doc_ids: Optional[List[str]] = None


class QueryResponse(BaseModel):
    answer: str
    sources: List[str]
    retrieved_chunks: List[dict]


@app.get("/health")
def health():
    return {"status": "ok", "docs_indexed": len(doc_registry)}


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Ingest a document: chunk it and store embeddings in ChromaDB."""
    if not file.filename.endswith((".txt", ".md", ".pdf")):
        raise HTTPException(status_code=400, detail="Only .txt, .md, .pdf files supported")

    content = await file.read()
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit",
        )

    text = extract_text(file.filename, content)
    chunks = chunk_text(text)

    if not chunks:
        raise HTTPException(status_code=400, detail="Document appears empty")

    doc_id = str(uuid.uuid4())
    chunk_ids = [f"{doc_id}_{i}" for i in range(len(chunks))]

    collection.add(
        documents=chunks,
        ids=chunk_ids,
        metadatas=[{"doc_id": doc_id, "doc_name": file.filename, "chunk_index": i} for i in range(len(chunks))],
    )

    doc_registry[doc_id] = {
        "name": file.filename,
        "chunk_count": len(chunks),
        "doc_id": doc_id,
    }

    return {
        "doc_id": doc_id,
        "name": file.filename,
        "chunks_indexed": len(chunks),
        "message": f"Successfully indexed {len(chunks)} chunks from '{file.filename}'",
    }


@app.get("/documents")
def list_documents():
    return {"documents": list(doc_registry.values())}


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str):
    if doc_id not in doc_registry:
        raise HTTPException(status_code=404, detail="Document not found")

    # Remove from ChromaDB
    results = collection.get(where={"doc_id": doc_id})
    if results["ids"]:
        collection.delete(ids=results["ids"])

    doc_info = doc_registry.pop(doc_id)
    return {"message": f"Deleted '{doc_info['name']}' and {len(results['ids'])} chunks"}


@app.post("/query", response_model=QueryResponse)
def query_documents(req: QueryRequest):
    """Retrieve top-K chunks and generate a grounded answer via Claude."""
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    if not doc_registry:
        raise HTTPException(status_code=400, detail="No documents indexed yet")

    # Build where filter for specific docs if provided
    where = None
    available = collection.count()
    if req.doc_ids:
        where = {"doc_id": {"$in": req.doc_ids}}
        # n_results is applied after filtering, so bound it by the filtered
        # subset — not the whole collection.
        available = sum(
            doc_registry[d]["chunk_count"] for d in req.doc_ids if d in doc_registry
        )

    if available == 0:
        return QueryResponse(
            answer="No relevant content found in the indexed documents.",
            sources=[],
            retrieved_chunks=[],
        )

    results = collection.query(
        query_texts=[req.query],
        n_results=min(TOP_K, available),
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    chunks = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    if not chunks:
        return QueryResponse(answer="No relevant content found in the indexed documents.", sources=[], retrieved_chunks=[])

    # Build context
    context_parts = []
    for i, (chunk, meta) in enumerate(zip(chunks, metadatas)):
        context_parts.append(f'[Source {i+1} — "{meta["doc_name"]}"]:\n{chunk}')

    context = "\n\n---\n\n".join(context_parts)
    sources = list({m["doc_name"] for m in metadatas})

    # Call Claude. Thinking is disabled deliberately: on Sonnet 5 it runs
    # adaptively by default, and grounded extraction from retrieved context
    # doesn't need it — it would just spend the output budget and add latency.
    try:
        response = anthropic_client.messages.create(
            model=MODEL,
            max_tokens=2048,
            thinking={"type": "disabled"},
            system=SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion: {req.query}",
                }
            ],
        )
    except anthropic.APIStatusError as exc:
        raise HTTPException(
            status_code=502, detail=f"Claude API error: {exc.message}"
        ) from exc
    except anthropic.APIConnectionError as exc:
        raise HTTPException(
            status_code=503, detail="Could not reach the Claude API"
        ) from exc

    answer = next((b.text for b in response.content if b.type == "text"), "")

    retrieved = [
        {
            "chunk": chunk[:200] + "...",
            "doc_name": meta["doc_name"],
            "similarity": round(1 - dist, 3),
        }
        for chunk, meta, dist in zip(chunks, metadatas, distances)
    ]

    return QueryResponse(answer=answer, sources=sources, retrieved_chunks=retrieved)
