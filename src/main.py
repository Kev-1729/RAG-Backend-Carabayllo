import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.config import get_settings
from src.container.answer import answer_services
from src.domain.exceptions import (
    ConversationNotFoundError,
    ConversationUnavailableError,
    DocumentStoreUnavailableError,
    EmbeddingUnavailableError,
    InvalidRatingError,
    LLMUnavailableError,
    MessageNotFoundError,
    QualityUnavailableError,
    RatingAlreadyExistsError,
    RatingNotFoundError,
    RatingUnavailableError,
    RetrievalUnavailableError,
)
from src.interfaces.request_limits import RequestBodyLimit
from src.interfaces.routers import (
    conversations,
    documents,
    health,
    quality,
    query,
    ratings,
)

logger = logging.getLogger(__name__)


class _AsciiJSONResponse(JSONResponse):
    """JSON escapado en ASCII: un surrogate suelto del cliente no rompe la respuesta."""

    def render(self, content: Any) -> bytes:
        return json.dumps(
            content, ensure_ascii=True, allow_nan=False, separators=(",", ":")
        ).encode("ascii")


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    async with answer_services() as services:
        application.state.conversation_query = services.conversation_query
        application.state.submit_rating = services.submit_rating
        application.state.request_limiter = services.request_limiter
        application.state.document_catalog = services.document_catalog
        application.state.quality_summary = services.quality_summary
        try:
            yield
        finally:
            del application.state.conversation_query
            del application.state.submit_rating
            del application.state.request_limiter
            del application.state.document_catalog
            del application.state.quality_summary


def create_application() -> FastAPI:
    settings = get_settings()
    application = FastAPI(
        title="RAG Carabayllo",
        description="Sistema de RAG para la Municipalidad de Carabayllo",
        version="1.0.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        RequestBodyLimit,
        max_bytes=settings.api_max_body_bytes,
        timeout=settings.api_body_timeout_seconds,
    )
    application.state.api_requests_per_minute = settings.api_requests_per_minute
    application.state.api_queries_per_minute = settings.api_queries_per_minute
    application.state.quality_access_key = settings.quality_access_key
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.parsed_cors_origins,
        allow_methods=["GET", "POST", "PATCH"],
        allow_headers=["*"],
    )

    application.include_router(health.router)
    application.include_router(documents.router)
    application.include_router(query.router)
    application.include_router(conversations.router)
    application.include_router(ratings.router)
    application.include_router(quality.router)

    @application.exception_handler(RequestValidationError)
    async def invalid_request(
        _: Request, error: RequestValidationError
    ) -> JSONResponse:
        # Igual que el manejador de FastAPI, pero el eco de la entrada inválida puede
        # traer surrogates sueltos, que no se pueden codificar en UTF-8.
        return _AsciiJSONResponse(
            status_code=422, content={"detail": jsonable_encoder(error.errors())}
        )

    @application.exception_handler(MessageNotFoundError)
    async def message_not_found(_: Request, __: MessageNotFoundError) -> JSONResponse:
        return JSONResponse(
            status_code=404, content={"detail": "El mensaje no existe."}
        )

    @application.exception_handler(InvalidRatingError)
    async def invalid_rating(_: Request, __: InvalidRatingError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "detail": "Solo se califican respuestas del asistente con 1 a 5 estrellas."
            },
        )

    @application.exception_handler(RatingAlreadyExistsError)
    async def rating_exists(_: Request, __: RatingAlreadyExistsError) -> JSONResponse:
        return JSONResponse(
            status_code=409,
            content={"detail": "Esta respuesta ya tiene una calificación."},
        )

    @application.exception_handler(RatingNotFoundError)
    async def rating_not_found(_: Request, __: RatingNotFoundError) -> JSONResponse:
        return JSONResponse(
            status_code=404,
            content={"detail": "Primero califica la respuesta con estrellas."},
        )

    @application.exception_handler(ConversationNotFoundError)
    async def conversation_not_found(
        _: Request, __: ConversationNotFoundError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=404, content={"detail": "La conversación no existe."}
        )

    @application.exception_handler(LLMUnavailableError)
    @application.exception_handler(EmbeddingUnavailableError)
    @application.exception_handler(RetrievalUnavailableError)
    @application.exception_handler(ConversationUnavailableError)
    @application.exception_handler(RatingUnavailableError)
    @application.exception_handler(QualityUnavailableError)
    @application.exception_handler(DocumentStoreUnavailableError)
    async def service_unavailable(request: Request, error: Exception) -> JSONResponse:
        # Solo tipos: los mensajes de la causa pueden incluir SQL o datos del usuario.
        cause = error.__cause__
        logger.warning(
            "%s en %s %s (causa: %s)",
            type(error).__name__,
            request.method,
            request.url.path,
            type(cause).__name__ if cause is not None else "ninguna",
        )
        return JSONResponse(
            status_code=503,
            content={
                "detail": "El asistente no está disponible. Intenta en unos minutos."
            },
        )

    return application


app = create_application()
