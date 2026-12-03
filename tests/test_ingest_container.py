from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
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


def _settings() -> SimpleNamespace:
    return SimpleNamespace(
        database_url=SecretStr("postgresql+asyncpg://test:test@localhost/test"),
        anthropic_api_key=SecretStr("test-anthropic"),
        llm_model="test-llm",
        voyage_api_key=SecretStr("test-voyage"),
        embedding_model="test-embedding",
        chunk_size=1000,
    )


async def test_embedding_chunker_reuses_voyage_and_skips_the_llm(
    monkeypatch: MonkeyPatch,
) -> None:
    engine = SimpleNamespace(dispose=AsyncMock())
    anthropic = Mock()
    embedder = object()
    monkeypatch.setattr(ingest, "get_settings", _settings)
    monkeypatch.setattr(ingest, "create_engine", Mock(return_value=engine))
    monkeypatch.setattr(ingest, "create_session_factory", Mock())
    monkeypatch.setattr(ingest, "AnthropicLLM", anthropic)
    monkeypatch.setattr(ingest, "VoyageEmbedder", Mock(return_value=embedder))
    monkeypatch.setattr(ingest, "SqlAlchemyDocumentRepository", Mock())

    async with ingest.ingest_documents(chunker="embeddings") as use_case:
        chunker = use_case._chunker
        assert isinstance(chunker, ingest.EmbeddingChunker)
        assert chunker._embedder is embedder
        assert use_case._embedder is embedder

    anthropic.assert_not_called()
    engine.dispose.assert_awaited_once()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"chunker": "embeddings", "checkpoint_dir": Path("checkpoints")},
        {"chunker": "otro"},
    ],
)
async def test_invalid_chunker_options_fail_before_opening_services(
    monkeypatch: MonkeyPatch, kwargs: dict[str, object]
) -> None:
    create_engine = Mock()
    monkeypatch.setattr(ingest, "create_engine", create_engine)

    with pytest.raises(ValueError):
        async with ingest.ingest_documents(**kwargs):  # type: ignore[arg-type]
            pass

    create_engine.assert_not_called()
