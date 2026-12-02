import hashlib
from dataclasses import dataclass, field
from typing import Protocol
from uuid import UUID

from src.application.ingest.checkpoints import ChunkingUsage
from src.domain.entities import Chunk, Document, Page, Provenance
from src.domain.exceptions import (
    DocumentReplacementError,
    EmbeddingUnavailableError,
    InvalidChunkingError,
    InvalidDocumentError,
    LLMUnavailableError,
)
from src.domain.ports import DocumentRepository, Embedder, PdfLoader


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
            sha256 = hashlib.sha256(source.content).hexdigest()
            if await self._repository.exists(sha256):
                if source.supersedes is not None:
                    report.failed.append(
                        (
                            source.name,
                            "el contenido ya existe; no se reemplazó ningún documento",
                        )
                    )
                    continue
                report.skipped.append(source.name)
                continue

            try:
                pages = self._loader.load(source.content)
            except InvalidDocumentError as error:
                report.failed.append((source.name, str(error)))
                continue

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
                continue
            except LLMUnavailableError:
                report.failed.append(
                    (source.name, "el proveedor de troceado no está disponible")
                )
                continue
            if not pieces:
                report.failed.append((document.file_name, "el PDF no tiene texto"))
                continue

            try:
                embeddings = await self._embedder.embed_documents(
                    [_embedding_input(document.title, text) for _, text in pieces]
                )
            except EmbeddingUnavailableError:
                report.failed.append(
                    (source.name, "el servicio de embeddings no está disponible")
                )
                continue
            chunks = [
                Chunk(page=page, index=index, content=text, embedding=embedding)
                for index, ((page, text), embedding) in enumerate(
                    zip(pieces, embeddings, strict=True)
                )
            ]
            try:
                await self._repository.save(
                    document, chunks, supersedes=source.supersedes
                )
            except DocumentReplacementError as error:
                report.failed.append((source.name, str(error)))
                continue
            report.ingested.append(
                IngestedDocument(
                    name=document.file_name,
                    pages=document.page_count,
                    chunks=len(chunks),
                )
            )
        return report
