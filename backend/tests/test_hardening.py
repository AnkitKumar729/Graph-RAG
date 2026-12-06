"""
Tests for the API safety rules and for removing a document completely. None of them needs an API key.
Run from the backend/ folder:  python -m pytest -q
"""
from types import SimpleNamespace
from unittest.mock import MagicMock
import pytest
from fastapi.testclient import TestClient
import app.api.documents as documents_api
from app.main import app
from app.graph.local_graph import LocalGraphStore
from app.schemas.graph import Entity, GraphExtraction
from app.services.ingestion import IngestionService
from tests.test_pipeline import make_chunk

client = TestClient(app)


def upload(name: str, content: bytes):
    return client.post("/api/v1/documents/upload", files={"file": (name, content)})


def test_other_websites_cannot_read_or_change_the_api():
    origin = {"Origin": "https://evil.example"}
    assert "access-control-allow-origin" not in client.get("/health", headers=origin).headers
    preflight = client.options("/api/v1/documents/some-id",
                               headers={**origin, "Access-Control-Request-Method": "DELETE"})
    assert "access-control-allow-origin" not in preflight.headers


@pytest.mark.parametrize("size, status", [(10, 200), (11, 413)])
def test_upload_limit_is_checked_before_ingesting(monkeypatch, size, status):
    service = MagicMock()
    service.ingest.return_value = {"skipped": False}
    monkeypatch.setattr(documents_api, "MAX_UPLOAD_BYTES", 10)
    monkeypatch.setattr(documents_api, "get_ingestion_service", lambda: service)

    assert upload("notes.txt", b"x" * size).status_code == status
    assert service.ingest.called == (status == 200)


@pytest.mark.parametrize("name", ["damaged.pdf", "damaged.docx"])
def test_a_damaged_file_is_the_callers_error_not_a_server_error(monkeypatch, name):
    service = IngestionService(MagicMock(), MagicMock(), MagicMock())
    monkeypatch.setattr(documents_api, "get_ingestion_service", lambda: service)

    response = upload(name, b"this is not a real file")
    assert response.status_code == 400
    assert name in response.json()["detail"]


def test_delete_forgets_only_the_entities_that_left_the_graph(tmp_path):
    store = LocalGraphStore(str(tmp_path / "kg.json"))
    priya, redis = Entity(name="Priya Mehta", type="Person"), Entity(name="Redis", type="Technology")
    store.add_extraction(make_chunk("c1", "kept"), GraphExtraction(entities=[priya]))
    store.add_extraction(make_chunk("c2", "deleted"), GraphExtraction(entities=[priya, redis]))
    vectors = MagicMock()

    IngestionService(None, vectors, SimpleNamespace(graph_store=store)).delete("deleted")

    assert set(store.entities()) == {"priya mehta"}
    vectors.delete_entities.assert_called_once_with({"redis"})   # Priya is still in the other document
