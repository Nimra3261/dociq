"""
DOCIQ — RAG Document Intelligence Backend
FastAPI + ChromaDB + Anthropic SDK

Install:
    pip install fastapi uvicorn chromadb anthropic python-multipart sentence-transformers

Run:
    uvicorn main:app --reload --port 8000
"""

import os
import re
import uuid
from typing import List, Optional

import anthropic
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ── Config ────────────────────────────────────────────────────────────────────
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
CHUNK_SIZE = 400        # words per chunk
CHUNK_OVERLAP = 80      # word overlap between chunks
TOP_K = 3               # retrieved chunks per query
MODEL = "claude-sonnet-4-20250514"

# ── Init ──────────────────────────────────────────────────────────────────────
app = FastAPI(title="DOCIQ RAG API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

anthropic_client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

embed_fn = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
chroma_client = chromadb.Client()
collection = chroma_client.create_collection(
    name="documents",
    embedding_function=embed_fn,
    metadata={"hnsw:space": "cosine"},
)

# In-memory document registry
doc_registry: dict[str, dict] = {}

# ── Helpers ───────────────────────────────────────────────────────────────────

def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i : i + size])
        if chunk.strip():
            chunks.append(chunk)
        i += size - overlap
    return chunks


def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()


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
    text = clean_text(content.decode("utf-8", errors="ignore"))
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
    if req.doc_ids:
        where = {"doc_id": {"$in": req.doc_ids}}

    results = collection.query(
        query_texts=[req.query],
        n_results=min(TOP_K, collection.count()),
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

    # Call Claude
    response = anthropic_client.messages.create(
        model=MODEL,
        max_tokens=1000,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {req.query}",
            }
        ],
    )

    answer = response.content[0].text

    retrieved = [
        {
            "chunk": chunk[:200] + "...",
            "doc_name": meta["doc_name"],
            "similarity": round(1 - dist, 3),
        }
        for chunk, meta, dist in zip(chunks, metadatas, distances)
    ]

    return QueryResponse(answer=answer, sources=sources, retrieved_chunks=retrieved)
