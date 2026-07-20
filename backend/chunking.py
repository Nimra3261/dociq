"""Text extraction and chunking.

Kept separate from `main` so it can be imported without API credentials or a
running Chroma instance — the eval harness and unit tests both rely on that.
"""

import io
import re
from typing import List

from fastapi import HTTPException
from pypdf import PdfReader

CHUNK_SIZE = 400    # words per chunk
CHUNK_OVERLAP = 80  # word overlap between chunks


def chunk_text(
    text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> List[str]:
    if size <= 0:
        raise ValueError("chunk size must be positive")
    if overlap >= size:
        # step would be <= 0, looping forever on the same words
        raise ValueError("chunk overlap must be smaller than chunk size")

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


def extract_text(filename: str, content: bytes) -> str:
    """Decode an uploaded file to plain text, dispatching on extension.

    PDFs need real parsing — decoding the raw bytes as UTF-8 yields binary
    noise that embeds and retrieves as if it were prose.
    """
    if filename.lower().endswith(".pdf"):
        try:
            reader = PdfReader(io.BytesIO(content))
        except Exception as exc:
            raise HTTPException(
                status_code=400, detail=f"Could not read PDF: {exc}"
            ) from exc
        pages = [page.extract_text() or "" for page in reader.pages]
        text = "\n".join(pages)
        if not text.strip():
            raise HTTPException(
                status_code=400,
                detail="No extractable text in this PDF — it may be a scanned image.",
            )
        return clean_text(text)

    return clean_text(content.decode("utf-8", errors="replace"))
