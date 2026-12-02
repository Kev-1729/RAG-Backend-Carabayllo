from dataclasses import asdict
from uuid import UUID

from sqlalchemy import or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.domain.entities import CatalogDocument, Chunk, Document
from src.domain.exceptions import (
    DocumentReplacementError,
    DocumentStoreUnavailableError,
    DuplicateDocumentError,
)
from src.infrastructure.db.errors import DATABASE_UNAVAILABLE
from src.infrastructure.db.models import ChunkModel, DocumentModel
from src.infrastructure.db.provenance import PROVENANCE_COLUMNS, provenance_from_row

SHA256_CONSTRAINT = "uq_documents_sha256"


def _violates(error: IntegrityError, constraint: str) -> bool:
    # asyncpg expone el nombre en la causa del error del driver; si no, el mensaje.
    driver_error = getattr(error.orig, "__cause__", None)
    name = getattr(driver_error, "constraint_name", None)
    return name == constraint or (name is None and constraint in str(error.orig))


def _provenance_columns(document: Document) -> dict[str, object]:
    return asdict(document.provenance) if document.provenance is not None else {}


class SqlAlchemyDocumentRepository:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def list_current(
        self, offset: int, limit: int, search: str
    ) -> list[CatalogDocument]:
        document = DocumentModel
        statement = (
            select(document.title, *PROVENANCE_COLUMNS[:-1])
            .where(
                document.superseded_by_id.is_(None),
                or_(
                    document.validity_status.is_(None),
                    document.validity_status.not_in(("desplazada", "derogada")),
                ),
            )
            .order_by(document.title, document.id)
            .offset(offset)
            .limit(limit)
        )
        if search:
            statement = statement.where(
                or_(
                    document.title.icontains(search, autoescape=True),
                    document.issuing_entity.icontains(search, autoescape=True),
                    document.norm_type.icontains(search, autoescape=True),
                    document.norm_number.icontains(search, autoescape=True),
                )
            )
        try:
            async with self._session_factory() as session:
                result = await session.execute(statement)
                return [
                    CatalogDocument(row.title, provenance_from_row(row))
                    for row in result
                ]
        except DATABASE_UNAVAILABLE as error:
            raise DocumentStoreUnavailableError() from error

    async def exists(self, sha256: str) -> bool:
        try:
            async with self._session_factory() as session:
                found = await session.scalar(
                    select(DocumentModel.id).where(DocumentModel.sha256 == sha256)
                )
        except DATABASE_UNAVAILABLE as error:
            raise DocumentStoreUnavailableError() from error
        return found is not None

    async def can_supersede(self, document_id: UUID) -> bool:
        try:
            async with self._session_factory() as session:
                found = await session.scalar(
                    select(DocumentModel.id).where(
                        DocumentModel.id == document_id,
                        DocumentModel.superseded_by_id.is_(None),
                    )
                )
        except DATABASE_UNAVAILABLE as error:
            raise DocumentStoreUnavailableError() from error
        return found is not None

    async def save(
        self, document: Document, chunks: list[Chunk], *, supersedes: UUID | None = None
    ) -> None:
        try:
            await self._save(document, chunks, supersedes)
        except IntegrityError as error:
            if supersedes is not None:
                raise DocumentReplacementError(
                    "no se pudo guardar el reemplazo; se conservó la versión anterior"
                ) from error
            if _violates(error, SHA256_CONSTRAINT):
                raise DuplicateDocumentError() from error
            raise
        except DATABASE_UNAVAILABLE as error:
            raise DocumentStoreUnavailableError() from error

    async def _save(
        self, document: Document, chunks: list[Chunk], supersedes: UUID | None
    ) -> None:
        async with self._session_factory() as session, session.begin():
            previous = None
            if supersedes is not None:
                previous = await session.scalar(
                    select(DocumentModel)
                    .where(DocumentModel.id == supersedes)
                    .with_for_update()
                )
                if previous is None:
                    raise DocumentReplacementError(
                        "el documento a reemplazar no existe"
                    )
                if previous.superseded_by_id is not None:
                    raise DocumentReplacementError("el documento ya fue reemplazado")
            model = DocumentModel(
                title=document.title,
                file_name=document.file_name,
                sha256=document.sha256,
                page_count=document.page_count,
                **_provenance_columns(document),
            )
            session.add(model)
            await session.flush()
            if previous is not None:
                previous.superseded_by_id = model.id
            session.add_all(
                ChunkModel(
                    document_id=model.id,
                    page=chunk.page,
                    chunk_index=chunk.index,
                    content=chunk.content,
                    embedding=list(chunk.embedding),
                )
                for chunk in chunks
            )
