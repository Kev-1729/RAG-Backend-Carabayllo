import asyncio
import logging
from collections.abc import Awaitable, Callable, Iterator
from typing import Literal

import voyageai
from voyageai import error as voyage_error

from src.domain.exceptions import EmbeddingUnavailableError

logger = logging.getLogger(__name__)

BATCH_SIZE = 128
# Tope de caracteres por solicitud (unos 7 000 tokens): con el límite de 10 000
# tokens por minuto de una cuenta sin método de pago, un lote de 128 fragmentos no cabe.
MAX_BATCH_CHARS = 24_000
# Al ingerir, un límite de uso se espera y se reintenta: la ventana de Voyage es de un minuto.
RATE_LIMIT_WAIT_SECONDS = 62.0
RATE_LIMIT_ATTEMPTS = 5

Sleep = Callable[[float], Awaitable[None]]


def _unavailable(error: voyage_error.VoyageError) -> EmbeddingUnavailableError:
    # Tipo y estado HTTP distinguen clave inválida, petición rechazada, límite o caída.
    logger.warning(
        "Voyage no disponible: %s (HTTP %s)",
        type(error).__name__,
        error.http_status,
    )
    return EmbeddingUnavailableError()


def _batches(texts: list[str]) -> Iterator[list[str]]:
    batch: list[str] = []
    size = 0
    for text in texts:
        if batch and (len(batch) >= BATCH_SIZE or size + len(text) > MAX_BATCH_CHARS):
            yield batch
            batch, size = [], 0
        batch.append(text)
        size += len(text)
    if batch:
        yield batch


class VoyageEmbedder:
    def __init__(
        self, api_key: str, model: str, dimension: int, sleep: Sleep = asyncio.sleep
    ) -> None:
        self._client = voyageai.AsyncClient(api_key=api_key, max_retries=3)
        self._model = model
        self._dimension = dimension
        self._sleep = sleep

    async def embed_documents(self, texts: list[str]) -> list[tuple[float, ...]]:
        embeddings: list[tuple[float, ...]] = []
        for batch in _batches(texts):
            embeddings.extend(await self._embed_document_batch(batch))
        return embeddings

    async def embed_query(self, text: str) -> tuple[float, ...]:
        # Una consulta de usuario solo tiene los reintentos breves del SDK
        # (max_retries); no hace la espera de un minuto de la ingesta.
        try:
            embeddings = await self._request([text], "query")
        except voyage_error.VoyageError as error:
            raise _unavailable(error) from error
        return embeddings[0]

    async def _embed_document_batch(self, texts: list[str]) -> list[tuple[float, ...]]:
        for attempt in range(1, RATE_LIMIT_ATTEMPTS + 1):
            try:
                return await self._request(texts, "document")
            except voyage_error.RateLimitError as error:
                if attempt == RATE_LIMIT_ATTEMPTS:
                    raise _unavailable(error) from error
                logger.warning(
                    "Límite de uso de Voyage; se reintenta en %.0f s (intento %d de %d)",
                    RATE_LIMIT_WAIT_SECONDS,
                    attempt,
                    RATE_LIMIT_ATTEMPTS,
                )
                await self._sleep(RATE_LIMIT_WAIT_SECONDS)
            except voyage_error.VoyageError as error:
                # El resto (caída, clave o petición inválidas) no se espera aquí.
                raise _unavailable(error) from error
        raise AssertionError("unreachable")  # pragma: no cover

    async def _request(
        self, texts: list[str], input_type: Literal["document", "query"]
    ) -> list[tuple[float, ...]]:
        result = await self._client.embed(
            texts,
            model=self._model,
            input_type=input_type,
            output_dimension=self._dimension,
        )
        return [tuple(vector) for vector in result.embeddings]
