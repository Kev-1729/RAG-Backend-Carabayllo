from unittest.mock import AsyncMock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.domain.entities import CatalogDocument, Provenance
from src.interfaces.dependencies.security import enforce_request_limit
from src.interfaces.routers.documents import router


def test_catalog_paginates_and_serializes_public_provenance() -> None:
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[enforce_request_limit] = lambda: None
    catalog = AsyncMock()
    catalog.list_current.side_effect = [
        [
            CatalogDocument(
                "Arbitrios", Provenance(norm_number="519", original_sha256="private")
            ),
            CatalogDocument("TUPA", None),
        ],
        [CatalogDocument("TUPA", None)],
        [],
    ]
    app.state.document_catalog = catalog
    with TestClient(app) as client:
        first = client.get("/documents", params={"limit": 1, "q": "  MDC "})
        assert first.status_code == 200
        assert first.json()["next_offset"] == 1
        assert first.json()["items"][0]["provenance"]["norm_number"] == "519"
        assert "sha256" not in first.text
        catalog.list_current.assert_awaited_once_with(0, 2, "MDC")

        last = client.get("/documents?limit=1&offset=1")
        assert last.json() == {
            "items": [{"title": "TUPA", "provenance": None}],
            "next_offset": None,
        }
        assert client.get("/documents").json() == {"items": [], "next_offset": None}
        assert client.get("/documents?limit=101").status_code == 422
        assert client.get("/documents?offset=-1").status_code == 422
