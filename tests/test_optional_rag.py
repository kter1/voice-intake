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

    # api_key="": a key in the developer's environment would answer 401 first.
    app = create_app(
        Settings(mock_rag=True, mock_llm=True, database_url="sqlite:///:memory:", api_key="")
    )
    with TestClient(app) as client:
        assert app.state.chroma_client is None
        r = client.post(
            "/knowledge/upload",
            files={"file": ("policy.txt", b"Cancellation policy text", "text/plain")},
            data={"practice_id": "demo", "category": "policy"},
        )
    assert r.status_code == 503


class _BrokenChroma:
    def get_or_create_collection(self, name):
        raise RuntimeError("index unavailable")


@pytest.mark.parametrize("chroma", [None, _BrokenChroma()], ids=["not installed", "failing"])
def test_source_stays_listed_when_its_text_cannot_be_removed(tmp_path, chroma):
    """Otherwise a "deleted" document could still be quoted later, unlisted."""
    from fastapi.testclient import TestClient

    from voice_intake.api.app import create_app
    from voice_intake.knowledge.orm import KnowledgeSourceORM
    from voice_intake.models import utc_now

    app = create_app(Settings(
        mock_rag=True, mock_llm=True, tts_enabled=False, api_key="",
        database_url=f"sqlite:///{tmp_path}/t.db",
    ))
    with TestClient(app) as client:
        app.state.chroma_client = chroma
        with app.state.session_factory() as db:
            db.add(KnowledgeSourceORM(
                source_id="s1", practice_id="demo", category="policy", filename="p.txt",
                chunk_count=1, created_at=utc_now(),
            ))
            db.commit()
        assert client.delete("/knowledge/source/s1").status_code == 503
        assert [s["source_id"] for s in client.get("/knowledge/sources").json()["sources"]] == ["s1"]
