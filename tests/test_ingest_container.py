from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from pydantic import SecretStr
from pytest import MonkeyPatch

from src.container import ingest


async def test_ingest_container_closes_llm_and_engine(
    monkeypatch: MonkeyPatch,
) -> None:
    settings = SimpleNamespace(
        database_url=SecretStr("postgresql+asyncpg://test:test@localhost/test"),
        anthropic_api_key=SecretStr("test-anthropic"),
        llm_model="test-llm",
        voyage_api_key=SecretStr("test-voyage"),
        embedding_model="test-embedding",
        chunk_size=1000,
    )
    engine = SimpleNamespace(dispose=AsyncMock())
    llm = SimpleNamespace(generate=AsyncMock(), aclose=AsyncMock())
    monkeypatch.setattr(ingest, "get_settings", lambda: settings)
    monkeypatch.setattr(ingest, "create_engine", Mock(return_value=engine))
    monkeypatch.setattr(ingest, "create_session_factory", Mock())
    monkeypatch.setattr(ingest, "AnthropicLLM", Mock(return_value=llm))
    monkeypatch.setattr(ingest, "VoyageEmbedder", Mock())
    monkeypatch.setattr(ingest, "SqlAlchemyDocumentRepository", Mock())

    async with ingest.ingest_documents():
        llm.aclose.assert_not_awaited()

    llm.aclose.assert_awaited_once()
    engine.dispose.assert_awaited_once()
