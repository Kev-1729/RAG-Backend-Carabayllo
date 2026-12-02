from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest
from pytest import MonkeyPatch
from voyageai import error as voyage_error

from src.domain.exceptions import EmbeddingUnavailableError
from src.domain.ports import Embedder
from src.infrastructure.embeddings import voyage_embedder


def make_embedder(
    monkeypatch: MonkeyPatch, sleep: AsyncMock | None = None
) -> tuple[Embedder, AsyncMock]:
    embed = AsyncMock()
    monkeypatch.setattr(
        voyage_embedder.voyageai,
        "AsyncClient",
        Mock(return_value=SimpleNamespace(embed=embed)),
    )
    embedder = voyage_embedder.VoyageEmbedder(
        "test", "voyage-4", 1024, sleep=sleep or AsyncMock()
    )
    return embedder, embed


async def test_query_uses_query_input_with_configured_model_and_dimension(
    monkeypatch: MonkeyPatch,
) -> None:
    embedder, embed = make_embedder(monkeypatch)
    vector = [0.5] * 1024
    embed.return_value = SimpleNamespace(embeddings=[vector])

    result = await embedder.embed_query("¿Qué requisitos necesito?")

    assert result == tuple(vector)
    embed.assert_awaited_once_with(
        ["¿Qué requisitos necesito?"],
        model="voyage-4",
        input_type="query",
        output_dimension=1024,
    )


async def test_documents_keep_batching_order_and_document_input(
    monkeypatch: MonkeyPatch,
) -> None:
    embedder, embed = make_embedder(monkeypatch)
    texts = [f"párrafo {index}" for index in range(129)]
    vectors = [[float(index)] * 1024 for index in range(129)]
    embed.side_effect = [
        SimpleNamespace(embeddings=vectors[:128]),
        SimpleNamespace(embeddings=vectors[128:]),
    ]

    result = await embedder.embed_documents(texts)

    assert result == [tuple(vector) for vector in vectors]
    assert embed.await_args_list == [
        call(
            texts[:128], model="voyage-4", input_type="document", output_dimension=1024
        ),
        call(
            texts[128:], model="voyage-4", input_type="document", output_dimension=1024
        ),
    ]


async def test_empty_documents_do_not_call_provider(monkeypatch: MonkeyPatch) -> None:
    embedder, embed = make_embedder(monkeypatch)

    assert await embedder.embed_documents([]) == []
    embed.assert_not_awaited()


@pytest.mark.parametrize("query", [True, False])
@pytest.mark.parametrize(
    "error_type",
    [
        voyage_error.RateLimitError,
        voyage_error.APIConnectionError,
        voyage_error.ServerError,
        voyage_error.ServiceUnavailableError,
        voyage_error.Timeout,
        voyage_error.AuthenticationError,
        voyage_error.InvalidRequestError,
        voyage_error.MalformedRequestError,
        voyage_error.APIError,
        voyage_error.TryAgain,
    ],
)
async def test_provider_unavailability_is_translated(
    monkeypatch: MonkeyPatch, error_type: type[Exception], query: bool
) -> None:
    embedder, embed = make_embedder(monkeypatch)
    error = error_type("unavailable")
    embed.side_effect = error

    with pytest.raises(EmbeddingUnavailableError) as raised:
        if query:
            await embedder.embed_query("pregunta")
        else:
            await embedder.embed_documents(["documento"])

    assert raised.value.__cause__ is error


@pytest.mark.parametrize("query", [True, False])
async def test_translated_errors_log_type_and_status_without_the_text(
    monkeypatch: MonkeyPatch, caplog: pytest.LogCaptureFixture, query: bool
) -> None:
    embedder, embed = make_embedder(monkeypatch)
    embed.side_effect = voyage_error.AuthenticationError("bad key", http_status=401)

    with (
        caplog.at_level("WARNING", logger=voyage_embedder.__name__),
        pytest.raises(EmbeddingUnavailableError),
    ):
        if query:
            await embedder.embed_query("pregunta privada")
        else:
            await embedder.embed_documents(["texto privado"])

    assert "AuthenticationError (HTTP 401)" in caplog.text
    assert "privad" not in caplog.text


async def test_unexpected_errors_are_not_masked(monkeypatch: MonkeyPatch) -> None:
    embedder, embed = make_embedder(monkeypatch)
    embed.side_effect = ValueError("invalid configuration")

    with pytest.raises(ValueError, match="invalid configuration"):
        await embedder.embed_query("pregunta")


async def test_documents_wait_and_retry_when_the_rate_limit_is_hit(
    monkeypatch: MonkeyPatch,
) -> None:
    sleep = AsyncMock()
    embedder, embed = make_embedder(monkeypatch, sleep)
    vector = [0.5] * 1024
    embed.side_effect = [
        voyage_error.RateLimitError("limit"),
        voyage_error.RateLimitError("limit"),
        SimpleNamespace(embeddings=[vector]),
    ]

    result = await embedder.embed_documents(["documento"])

    assert result == [tuple(vector)]
    assert embed.await_count == 3
    assert sleep.await_args_list == [
        call(voyage_embedder.RATE_LIMIT_WAIT_SECONDS),
        call(voyage_embedder.RATE_LIMIT_WAIT_SECONDS),
    ]


async def test_documents_give_up_after_the_last_rate_limited_attempt(
    monkeypatch: MonkeyPatch,
) -> None:
    sleep = AsyncMock()
    embedder, embed = make_embedder(monkeypatch, sleep)
    embed.side_effect = voyage_error.RateLimitError("limit")

    with pytest.raises(EmbeddingUnavailableError):
        await embedder.embed_documents(["documento"])

    assert embed.await_count == voyage_embedder.RATE_LIMIT_ATTEMPTS
    assert sleep.await_count == voyage_embedder.RATE_LIMIT_ATTEMPTS - 1


@pytest.mark.parametrize(
    "error_type",
    [
        voyage_error.APIConnectionError,
        voyage_error.ServerError,
        voyage_error.ServiceUnavailableError,
        voyage_error.Timeout,
        voyage_error.AuthenticationError,
        voyage_error.InvalidRequestError,
        voyage_error.MalformedRequestError,
        voyage_error.APIError,
    ],
)
async def test_other_provider_errors_are_not_retried_for_documents(
    monkeypatch: MonkeyPatch, error_type: type[Exception]
) -> None:
    sleep = AsyncMock()
    embedder, embed = make_embedder(monkeypatch, sleep)
    embed.side_effect = error_type("down")

    with pytest.raises(EmbeddingUnavailableError):
        await embedder.embed_documents(["documento"])

    assert embed.await_count == 1
    sleep.assert_not_awaited()


async def test_queries_never_wait_for_the_rate_limit(monkeypatch: MonkeyPatch) -> None:
    sleep = AsyncMock()
    embedder, embed = make_embedder(monkeypatch, sleep)
    embed.side_effect = voyage_error.RateLimitError("limit")

    with pytest.raises(EmbeddingUnavailableError):
        await embedder.embed_query("pregunta")

    assert embed.await_count == 1
    sleep.assert_not_awaited()


async def test_document_batches_are_limited_by_size_as_well_as_count(
    monkeypatch: MonkeyPatch,
) -> None:
    embedder, embed = make_embedder(monkeypatch)
    big = "x" * 10_000
    texts = [big, big, big, "corto"]
    embed.side_effect = [
        SimpleNamespace(embeddings=[[1.0], [2.0]]),
        SimpleNamespace(embeddings=[[3.0], [4.0]]),
    ]

    result = await embedder.embed_documents(texts)

    assert result == [(1.0,), (2.0,), (3.0,), (4.0,)]
    assert [len(c.args[0]) for c in embed.await_args_list] == [2, 2]


async def test_a_single_oversized_text_is_sent_alone(monkeypatch: MonkeyPatch) -> None:
    embedder, embed = make_embedder(monkeypatch)
    huge = "x" * (voyage_embedder.MAX_BATCH_CHARS + 1)
    embed.side_effect = [
        SimpleNamespace(embeddings=[[1.0]]),
        SimpleNamespace(embeddings=[[2.0]]),
    ]

    await embedder.embed_documents([huge, "otro"])

    assert [len(c.args[0]) for c in embed.await_args_list] == [1, 1]
