"""Shared test setup.

`main` validates its config and builds the Chroma collection at import time, so
the environment has to be in place *before* the module is imported. Everything
here runs at collection time for that reason.
"""

import os
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("ANTHROPIC_API_KEY", "sk-ant-test-key-not-real")
os.environ["CHROMA_DIR"] = tempfile.mkdtemp(prefix="dociq-test-chroma-")


@pytest.fixture
def client(monkeypatch):
    """TestClient with the Claude call stubbed out.

    Retrieval runs for real against a temp Chroma store — that's the part worth
    testing. Only the paid API call is faked.
    """
    from fastapi.testclient import TestClient

    import main

    class _TextBlock:
        type = "text"
        text = "Stubbed grounded answer."

    class _Response:
        content = [_TextBlock()]

    monkeypatch.setattr(
        main.anthropic_client.messages,
        "create",
        lambda **kwargs: _Response(),
    )

    with TestClient(main.app) as c:
        yield c

    # Each test starts from an empty index.
    ids = main.collection.get()["ids"]
    if ids:
        main.collection.delete(ids=ids)
    main.doc_registry.clear()
