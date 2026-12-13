"""End-to-end API tests.

Retrieval runs for real against a temporary Chroma store; only the LLM call
is stubbed (see conftest). These assert the contract the frontend depends on.
"""

import io


def _upload(client, name: str, body: str):
    return client.post(
        "/upload", files={"file": (name, io.BytesIO(body.encode()), "text/plain")}
    )


class TestHealth:
    def test_reports_ok_and_document_count(self, client):
        res = client.get("/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert body["docs_indexed"] == 0
        assert body["model"]  # the frontend shows which model is answering


class TestUpload:
    def test_indexes_a_text_file(self, client):
        res = _upload(client, "notes.txt", "The mitochondria is the powerhouse.")
        assert res.status_code == 200

        body = res.json()
        assert body["name"] == "notes.txt"
        assert body["chunks_indexed"] >= 1
        assert body["doc_id"]

    def test_rejects_unsupported_extension(self, client):
        res = client.post(
            "/upload",
            files={"file": ("archive.zip", io.BytesIO(b"PK\x03\x04"), "application/zip")},
        )
        assert res.status_code == 400

    def test_rejects_empty_document(self, client):
        res = _upload(client, "blank.txt", "   ")
        assert res.status_code == 400

    def test_rejects_oversized_upload(self, client):
        import main

        oversized = "word " * ((main.MAX_UPLOAD_BYTES // 5) + 1000)
        res = _upload(client, "huge.txt", oversized)
        assert res.status_code == 413


class TestDocuments:
    def test_lists_uploaded_documents(self, client):
        _upload(client, "a.txt", "alpha content here")
        _upload(client, "b.txt", "beta content here")

        docs = client.get("/documents").json()["documents"]
        assert {d["name"] for d in docs} == {"a.txt", "b.txt"}

    def test_delete_removes_document_and_its_chunks(self, client):
        doc_id = _upload(client, "temp.txt", "some indexed content").json()["doc_id"]

        assert client.delete(f"/documents/{doc_id}").status_code == 200
        assert client.get("/documents").json()["documents"] == []

    def test_delete_unknown_document_is_404(self, client):
        assert client.delete("/documents/does-not-exist").status_code == 404


class TestQuery:
    def test_rejects_query_with_no_documents_indexed(self, client):
        res = client.post("/query", json={"query": "anything?"})
        assert res.status_code == 400

    def test_rejects_empty_query(self, client):
        _upload(client, "doc.txt", "content")
        res = client.post("/query", json={"query": "   "})
        assert res.status_code == 400

    def test_returns_answer_with_sources_and_chunks(self, client):
        _upload(
            client,
            "biology.txt",
            "The mitochondria is the powerhouse of the cell. "
            "It generates most of the cell's supply of ATP.",
        )

        res = client.post("/query", json={"query": "What makes ATP?"})
        assert res.status_code == 200

        body = res.json()
        assert body["answer"] == "Stubbed grounded answer."
        assert body["sources"] == ["biology.txt"]
        assert len(body["retrieved_chunks"]) >= 1
        assert "similarity" in body["retrieved_chunks"][0]

    def test_doc_ids_filter_restricts_retrieval(self, client):
        """Filtered search must not leak chunks from other documents.

        This also covers the n_results bug: bounding by the whole collection
        rather than the filtered subset over-requests from Chroma.
        """
        cooking = _upload(
            client, "cooking.txt", "Sear the steak in a hot cast iron pan."
        ).json()["doc_id"]
        _upload(client, "astronomy.txt", "Jupiter is the largest planet in orbit.")

        res = client.post(
            "/query", json={"query": "tell me about planets", "doc_ids": [cooking]}
        )
        assert res.status_code == 200
        assert res.json()["sources"] == ["cooking.txt"]

    def test_semantic_retrieval_beats_keyword_overlap(self, client):
        """The retrieved chunk should be the semantically closest one.

        The pre-fix frontend scored chunks by shared-word count, which fails
        when the question shares no vocabulary with the answer.
        """
        _upload(
            client,
            "corpus.txt",
            "Photosynthesis lets plants convert sunlight into chemical energy. "
            + ("filler sentence about unrelated topics. " * 120)
            + "The capital city of France is Paris.",
        )

        res = client.post("/query", json={"query": "How do plants feed themselves?"})
        top = res.json()["retrieved_chunks"][0]["chunk"].lower()
        assert "photosynthesis" in top


class TestPersistence:
    def test_registry_rebuilds_from_the_chroma_store(self, client):
        """Documents must survive a process restart.

        The original code used an in-memory Chroma client plus an in-memory
        dict, so every restart silently emptied the index.
        """
        import main

        _upload(client, "persisted.txt", "content that should outlive a restart")

        # Simulate a fresh boot: drop the in-process registry and rebuild it
        # from what Chroma has on disk.
        main.doc_registry.clear()
        rebuilt = main._load_registry()

        assert [d["name"] for d in rebuilt.values()] == ["persisted.txt"]
        assert next(iter(rebuilt.values()))["chunk_count"] >= 1


class TestLLMFailures:
    def test_provider_errors_pass_their_status_through(self, client, monkeypatch):
        import llm
        import main

        _upload(client, "a.txt", "Solar panels convert sunlight into electricity.")

        def rate_limited(system, user):
            raise llm.LLMError(429, "usage limit reached")

        monkeypatch.setattr(main.llm, "generate", rate_limited)
        r = client.post("/query", json={"query": "What do solar panels do?"})

        assert r.status_code == 429
        assert r.json()["detail"] == "usage limit reached"
