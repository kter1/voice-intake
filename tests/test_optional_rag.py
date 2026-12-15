"""RAG dependencies (chromadb, sentence-transformers/torch) are an optional
extra. The scripted demo must start without them; real RAG must fail at
startup with an actionable message instead of a bare ImportError."""
from __future__ import annotations

import sys

import pytest

from voice_intake.api.app import RAG_EXTRA_HINT, _open_chroma
from voice_intake.config import Settings


def test_mock_rag_starts_without_chromadb(monkeypatch):
    monkeypatch.setitem(sys.modules, "chromadb", None)  # import now raises ImportError

    assert _open_chroma(Settings(mock_rag=True, chroma_path=":memory:")) is None


def test_real_rag_without_chromadb_explains_how_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "chromadb", None)

    with pytest.raises(RuntimeError) as excinfo:
        _open_chroma(Settings(mock_rag=False, chroma_path=":memory:"))
    assert str(excinfo.value) == RAG_EXTRA_HINT
    assert "make install-rag" in RAG_EXTRA_HINT


def test_knowledge_upload_without_store_is_503(monkeypatch):
    monkeypatch.setitem(sys.modules, "chromadb", None)
    from fastapi.testclient import TestClient

    from voice_intake.api.app import create_app

    app = create_app(Settings(mock_rag=True, mock_llm=True, database_url="sqlite:///:memory:"))
    with TestClient(app) as client:
        assert app.state.chroma_client is None
        r = client.post(
            "/knowledge/upload",
            files={"file": ("policy.txt", b"Cancellation policy text", "text/plain")},
            data={"practice_id": "demo", "category": "policy"},
        )
    assert r.status_code == 503
