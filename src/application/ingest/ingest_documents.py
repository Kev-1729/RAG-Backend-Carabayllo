import hashlib
import logging
from dataclasses import dataclass, field
from typing import Protocol
from uuid import UUID

from src.application.ingest.checkpoints import ChunkingUsage
from src.domain.entities import Chunk, Document, Page, Provenance
from src.domain.exceptions import (
    DocumentReplacementError,
    DocumentStoreUnavailableError,
    DuplicateDocumentError,
    EmbeddingUnavailableError,
    InvalidChunkingError,
    InvalidDocumentError,
    LLMUnavailableError,
)
from src.domain.ports import DocumentRepository, Embedder, PdfLoader

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SourceFile:
    name: str
    content: bytes
    supersedes: UUID | None = None
    title: str | None = None
    provenance: Provenance | None = None


@dataclass(frozen=True)
class IngestedDocument:
    name: str
    pages: int
    chunks: int


@dataclass
class IngestionReport:
    ingested: list[IngestedDocument] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)
    usage: dict[str, ChunkingUsage] = field(default_factory=dict)
    without_provenance: list[str] = field(default_factory=list)


class ParagraphChunker(Protocol):
    async def split(
        self,
        pages: tuple[Page, ...],
        *,
        document_sha256: str = "",
        usage: ChunkingUsage | None = None,
    ) -> list[tuple[int, str]]: ...


def _embedding_input(title: str, text: str) -> str:
    """Texto que se envía a calcular el vector de un fragmento.

    Antepone el título del documento para que un fragmento como "el plazo es de
    30 días" conserve de qué trámite o norma habla. El fragmento guardado y el que
    recibe el modelo no cambian: solo el vector.
    """
    return f"{title}\n\n{text}"


def _title_from_name(name: str) -> str:
    stem = name.rsplit(".", 1)[0] if "." in name else name
    return stem.replace("_", " ")


class IngestDocuments:
    def __init__(
        self,
        loader: PdfLoader,
        embedder: Embedder,
        repository: DocumentRepository,
        chunker: ParagraphChunker,
    ) -> None:
        self._loader = loader
        self._embedder = embedder
        self._repository = repository
        self._chunker = chunker

    async def execute(self, files: list[SourceFile]) -> IngestionReport:
        report = IngestionReport()
        for source in files:
            # Un fallo en un documento no detiene el lote ni pierde el informe.
            try:
                await self._ingest(source, report)
            except DocumentStoreUnavailableError:
                report.failed.append(
                    (source.name, "la base de datos no está disponible")
                )
            except Exception as error:
                logger.exception("Error inesperado al ingerir %s", source.name)
                report.failed.append(
                    (source.name, f"error inesperado ({type(error).__name__})")
                )
        return report

    async def _settled_before_reading(
        self, source: SourceFile, sha256: str, report: IngestionReport
    ) -> bool:
        """Omite o rechaza el archivo sin gastar en troceado ni embeddings."""
        if await self._repository.exists(sha256):
            if source.supersedes is not None:
                report.failed.append(
                    (
                        source.name,
                        "el contenido ya existe; no se reemplazó ningún documento",
                    )
                )
            else:
                report.skipped.append(source.name)
            return True
        # Comprobación previa sin bloqueo; save la repite con FOR UPDATE.
        if source.supersedes is not None and not await self._repository.can_supersede(
            source.supersedes
        ):
            report.failed.append(
                (
                    source.name,
                    f"el documento a reemplazar ({source.supersedes}) no existe o "
                    "ya fue reemplazado",
                )
            )
            return True
        return False

    async def _ingest(self, source: SourceFile, report: IngestionReport) -> None:
        sha256 = hashlib.sha256(source.content).hexdigest()
        if await self._settled_before_reading(source, sha256, report):
            return

        try:
            pages = self._loader.load(source.content)
        except InvalidDocumentError as error:
            report.failed.append((source.name, str(error)))
            return

        document = Document(
            title=source.title or _title_from_name(source.name),
            file_name=source.name,
            sha256=sha256,
            pages=pages,
            provenance=source.provenance,
        )
        usage = report.usage.setdefault(source.name, ChunkingUsage())
        try:
            pieces = await self._chunker.split(
                document.pages, document_sha256=sha256, usage=usage
            )
        except InvalidChunkingError as error:
            report.failed.append((source.name, str(error)))
            return
        except (LLMUnavailableError, EmbeddingUnavailableError):
            # El troceado por embeddings también llama a Voyage.
            report.failed.append(
                (source.name, "el proveedor de troceado no está disponible")
            )
            return
        if not pieces:
            report.failed.append((document.file_name, "el PDF no tiene texto"))
            return

        try:
            embeddings = await self._embedder.embed_documents(
                [_embedding_input(document.title, text) for _, text in pieces]
            )
        except EmbeddingUnavailableError:
            report.failed.append(
                (source.name, "el servicio de embeddings no está disponible")
            )
            return
        chunks = [
            Chunk(page=page, index=index, content=text, embedding=embedding)
            for index, ((page, text), embedding) in enumerate(
                zip(pieces, embeddings, strict=True)
            )
        ]
        try:
            await self._repository.save(document, chunks, supersedes=source.supersedes)
        except DocumentReplacementError as error:
            report.failed.append((source.name, str(error)))
            return
        except DuplicateDocumentError:
            # Otro proceso lo guardó entre la comprobación inicial y este guardado.
            report.skipped.append(source.name)
            return
        report.ingested.append(
            IngestedDocument(
                name=document.file_name,
                pages=document.page_count,
                chunks=len(chunks),
            )
        )
