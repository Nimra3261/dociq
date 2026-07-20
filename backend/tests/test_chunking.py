"""Unit tests for the text-processing layer — no model, no network."""

import io

import pytest
from fastapi import HTTPException

import chunking


class TestChunkText:
    def test_short_text_is_one_chunk(self):
        assert chunking.chunk_text("hello world", size=10, overlap=2) == ["hello world"]

    def test_empty_text_yields_no_chunks(self):
        assert chunking.chunk_text("") == []
        assert chunking.chunk_text("     ") == []

    def test_chunks_overlap_by_the_configured_amount(self):
        words = [f"w{i}" for i in range(25)]
        chunks = chunking.chunk_text(" ".join(words), size=10, overlap=3)

        # step = size - overlap = 7, so chunks start at words 0, 7, 14, 21
        assert len(chunks) == 4
        assert chunks[0].split()[0] == "w0"
        assert chunks[1].split()[0] == "w7"

        # The tail of one chunk is the head of the next.
        assert chunks[0].split()[-3:] == chunks[1].split()[:3]

    def test_every_word_survives_chunking(self):
        words = [f"w{i}" for i in range(100)]
        chunks = chunking.chunk_text(" ".join(words), size=12, overlap=4)
        seen = {w for chunk in chunks for w in chunk.split()}
        assert seen == set(words)

    def test_overlap_not_smaller_than_size_is_rejected(self):
        # Guards a real hang: step <= 0 loops forever on the same words.
        with pytest.raises(ValueError, match="overlap must be smaller"):
            chunking.chunk_text("a b c", size=5, overlap=5)
        with pytest.raises(ValueError, match="overlap must be smaller"):
            chunking.chunk_text("a b c", size=5, overlap=9)

    def test_nonpositive_size_is_rejected(self):
        with pytest.raises(ValueError, match="size must be positive"):
            chunking.chunk_text("a b c", size=0, overlap=0)


class TestCleanText:
    def test_collapses_all_whitespace_runs(self):
        assert chunking.clean_text("a  \n\n b\t\tc") == "a b c"

    def test_strips_leading_and_trailing(self):
        assert chunking.clean_text("  padded  ") == "padded"


class TestExtractText:
    def test_plain_text_roundtrips(self):
        assert chunking.extract_text("notes.txt", b"hello  world") == "hello world"

    def test_markdown_roundtrips(self):
        assert chunking.extract_text("README.md", b"# Title\n\nBody") == "# Title Body"

    def test_invalid_utf8_does_not_crash(self):
        out = chunking.extract_text("weird.txt", b"caf\xe9 noir")
        assert "noir" in out

    def test_pdf_bytes_are_parsed_not_decoded(self):
        """A PDF must go through the parser.

        The original bug: PDFs were UTF-8 decoded with errors ignored, which
        silently indexed binary noise as if it were the document text.
        """
        pdf_bytes = _make_pdf("Quarterly revenue grew by twelve percent.")
        out = chunking.extract_text("report.pdf", pdf_bytes)
        assert "Quarterly revenue" in out
        assert "twelve percent" in out

    def test_corrupt_pdf_raises_400_not_garbage(self):
        with pytest.raises(HTTPException) as exc:
            chunking.extract_text("broken.pdf", b"this is definitely not a pdf")
        assert exc.value.status_code == 400

    def test_pdf_with_no_extractable_text_is_rejected(self):
        empty = _make_pdf(None)
        with pytest.raises(HTTPException) as exc:
            chunking.extract_text("scan.pdf", empty)
        assert exc.value.status_code == 400
        assert "scanned" in exc.value.detail.lower()


def _make_pdf(text: str | None) -> bytes:
    """Build a minimal valid single-page PDF, optionally carrying one line of text.

    Written out by hand rather than via a PDF-generation library so the tests
    stay dependency-free — pypdf can read PDFs but not typeset new ones.
    """
    content = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET" if text is not None else ""
    stream = content.encode("latin-1")

    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream
        + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"

    xref_at = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_at}\n%%EOF\n"
    ).encode()

    return bytes(out)
