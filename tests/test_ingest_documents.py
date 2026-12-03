import hashlib
from unittest.mock import AsyncMock, patch
from uuid import UUID

import pytest

from src.application.ingest.checkpoints import ChunkingUsage
from src.application.ingest.ingest_documents import IngestDocuments, SourceFile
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

DAMAGED = b"damaged"
EMPTY = b"empty-pdf"
TRIBUTOS = b"tributos-pdf"


def _sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


class FakeLoader:
    def __init__(self, pages: dict[bytes, tuple[Page, ...]]) -> None:
        self._pages = pages
        self.loaded: list[bytes] = []

    def load(self, content: bytes) -> tuple[Page, ...]:
        self.loaded.append(content)
        if content not in self._pages:
            raise InvalidDocumentError("PDF dañado")
        return self._pages[content]


class FakeEmbedder:
    async def embed_documents(self, texts: list[str]) -> list[tuple[float, ...]]:
        return [(float(len(text)),) for text in texts]

    async def embed_query(self, text: str) -> tuple[float, ...]:
        raise AssertionError("La ingesta no debe generar embeddings de consultas")


class FakeRepository:
    def __init__(self, existing: set[str] | None = None) -> None:
        self.existing = existing or set()
        self.saved: dict[str, list[Chunk]] = {}
        self.saved_titles: dict[str, str] = {}
        self.saved_provenance: dict[str, Provenance | None] = {}
        self.not_replaceable: set[UUID] = set()

    async def exists(self, sha256: str) -> bool:
        return sha256 in self.existing

    async def can_supersede(self, document_id: UUID) -> bool:
        return document_id not in self.not_replaceable

    async def save(
        self, document: Document, chunks: list[Chunk], *, supersedes: UUID | None = None
    ) -> None:
        self.existing.add(document.sha256)
        self.saved[document.file_name] = chunks
        self.saved_titles[document.file_name] = document.title
        self.saved_provenance[document.file_name] = document.provenance


class FakeChunker:
    async def split(
        self,
        pages: tuple[Page, ...],
        *,
        document_sha256: str = "",
        usage: ChunkingUsage | None = None,
    ) -> list[tuple[int, str]]:
        return [
            (page.number, paragraph) for page in pages for paragraph in page.paragraphs
        ]


class FailingChunker:
    async def split(
        self,
        pages: tuple[Page, ...],
        *,
        document_sha256: str = "",
        usage: ChunkingUsage | None = None,
    ) -> list[tuple[int, str]]:
        raise InvalidChunkingError("el modelo no devolvió grupos de párrafos válidos")


def make_use_case(
    loader: FakeLoader,
    repository: FakeRepository,
    chunker: FakeChunker | FailingChunker | None = None,
) -> IngestDocuments:
    return IngestDocuments(loader, FakeEmbedder(), repository, chunker or FakeChunker())


def tributos_loader() -> FakeLoader:
    return FakeLoader(
        {
            TRIBUTOS: (
                Page(number=1, paragraphs=("Requisitos para pagar.",)),
                Page(number=2, paragraphs=("Plazos de pago.",)),
            )
        }
    )


async def test_ingests_new_document_with_one_chunk_per_page() -> None:
    repository = FakeRepository()
    loader = tributos_loader()

    report = await make_use_case(loader, repository).execute(
        [SourceFile(name="tributos.pdf", content=TRIBUTOS)]
    )

    assert [(item.name, item.pages, item.chunks) for item in report.ingested] == [
        ("tributos.pdf", 2, 2)
    ]
    chunks = repository.saved["tributos.pdf"]
    assert [(c.page, c.index, c.content) for c in chunks] == [
        (1, 0, "Requisitos para pagar."),
        (2, 1, "Plazos de pago."),
    ]
    assert chunks[0].embedding == (float(len("tributos\n\nRequisitos para pagar.")),)
    assert repository.saved_titles["tributos.pdf"] == "tributos"
    assert loader.loaded == [TRIBUTOS]


class RecordingEmbedder(FakeEmbedder):
    def __init__(self) -> None:
        self.inputs: list[list[str]] = []

    async def embed_documents(self, texts: list[str]) -> list[tuple[float, ...]]:
        self.inputs.append(list(texts))
        return await super().embed_documents(texts)


async def test_embedding_input_carries_the_title_but_stored_chunks_do_not() -> None:
    repository = FakeRepository()
    embedder = RecordingEmbedder()
    use_case = IngestDocuments(tributos_loader(), embedder, repository, FakeChunker())

    await use_case.execute(
        [SourceFile(name="Ordenanza_519-MDC_Arbitrios.pdf", content=TRIBUTOS)]
    )

    assert embedder.inputs == [
        [
            "Ordenanza 519-MDC Arbitrios\n\nRequisitos para pagar.",
            "Ordenanza 519-MDC Arbitrios\n\nPlazos de pago.",
        ]
    ]
    stored = repository.saved["Ordenanza_519-MDC_Arbitrios.pdf"]
    assert [c.content for c in stored] == ["Requisitos para pagar.", "Plazos de pago."]


async def test_skips_document_already_ingested_before_reading_pdf() -> None:
    repository = FakeRepository(existing={_sha(TRIBUTOS)})
    loader = tributos_loader()

    report = await make_use_case(loader, repository).execute(
        [SourceFile(name="tributos.pdf", content=TRIBUTOS)]
    )

    assert report.skipped == ["tributos.pdf"]
    assert repository.saved == {}
    assert loader.loaded == []


async def test_damaged_pdf_does_not_stop_the_rest() -> None:
    repository = FakeRepository()
    loader = tributos_loader()

    report = await make_use_case(loader, repository).execute(
        [
            SourceFile(name="danado.pdf", content=DAMAGED),
            SourceFile(name="tributos.pdf", content=TRIBUTOS),
        ]
    )

    assert report.failed == [("danado.pdf", "PDF dañado")]
    assert [(item.name, item.pages, item.chunks) for item in report.ingested] == [
        ("tributos.pdf", 2, 2)
    ]


async def test_document_without_text_is_reported_as_failed() -> None:
    repository = FakeRepository()
    loader = FakeLoader({EMPTY: (Page(number=1, paragraphs=()),)})

    report = await make_use_case(loader, repository).execute(
        [SourceFile(name="escaneado.pdf", content=EMPTY)]
    )

    assert report.failed == [("escaneado.pdf", "el PDF no tiene texto")]
    assert repository.saved == {}


async def test_manifest_title_and_provenance_are_saved_with_the_document() -> None:
    repository = FakeRepository()
    provenance = Provenance(norm_number="519-MDC", validity_status="vigente")

    await make_use_case(tributos_loader(), repository).execute(
        [
            SourceFile(
                name="Ordenanza_519.pdf",
                content=TRIBUTOS,
                title="Arbitrios municipales para el ejercicio 2026",
                provenance=provenance,
            )
        ]
    )

    assert repository.saved_titles["Ordenanza_519.pdf"] == (
        "Arbitrios municipales para el ejercicio 2026"
    )
    assert repository.saved_provenance["Ordenanza_519.pdf"] == provenance


async def test_document_without_manifest_entry_has_no_provenance() -> None:
    repository = FakeRepository()

    await make_use_case(tributos_loader(), repository).execute(
        [SourceFile(name="tributos.pdf", content=TRIBUTOS)]
    )

    assert repository.saved_provenance["tributos.pdf"] is None


async def test_title_comes_from_file_name() -> None:
    repository = FakeRepository()
    loader = tributos_loader()

    await make_use_case(loader, repository).execute(
        [SourceFile(name="Licencia_Funcionamiento.pdf", content=TRIBUTOS)]
    )

    assert repository.saved_titles["Licencia_Funcionamiento.pdf"] == (
        "Licencia Funcionamiento"
    )


async def test_invalid_chunking_does_not_stop_the_rest() -> None:
    repository = FakeRepository()
    loader = tributos_loader()

    report = await make_use_case(loader, repository, FailingChunker()).execute(
        [SourceFile(name="tributos.pdf", content=TRIBUTOS)]
    )

    assert report.failed == [
        ("tributos.pdf", "el modelo no devolvió grupos de párrafos válidos")
    ]
    assert repository.saved == {}


async def test_replacement_passes_explicit_target_to_repository() -> None:
    repository = FakeRepository()
    with patch.object(repository, "save", new_callable=AsyncMock) as save_mock:
        report = await make_use_case(tributos_loader(), repository).execute(
            [SourceFile("nueva.pdf", TRIBUTOS, supersedes=UUID(int=1))]
        )
    assert len(report.ingested) == 1
    save_mock.assert_awaited_once()
    assert save_mock.await_args is not None
    assert save_mock.await_args.kwargs == {"supersedes": UUID(int=1)}


async def test_existing_content_cannot_silently_skip_replacement() -> None:
    repository = FakeRepository(existing={_sha(TRIBUTOS)})
    loader = tributos_loader()
    report = await make_use_case(loader, repository).execute(
        [SourceFile("nueva.pdf", TRIBUTOS, supersedes=UUID(int=1))]
    )
    assert len(report.failed) == 1
    assert report.skipped == []
    assert loader.loaded == []
    assert repository.saved == {}


async def test_rejected_replacement_is_reported_and_next_file_is_ingested() -> None:
    repository = FakeRepository()
    with patch.object(
        repository,
        "save",
        new_callable=AsyncMock,
        side_effect=[DocumentReplacementError("ya reemplazado"), None],
    ):
        report = await make_use_case(tributos_loader(), repository).execute(
            [
                SourceFile("nueva.pdf", TRIBUTOS, supersedes=UUID(int=1)),
                SourceFile("otra.pdf", TRIBUTOS),
            ]
        )
    assert report.failed == [("nueva.pdf", "ya reemplazado")]
    assert [d.name for d in report.ingested] == ["otra.pdf"]


class UnavailableOnceEmbedder(FakeEmbedder):
    def __init__(self) -> None:
        self.calls = 0

    async def embed_documents(self, texts: list[str]) -> list[tuple[float, ...]]:
        self.calls += 1
        if self.calls == 1:
            raise EmbeddingUnavailableError()
        return await super().embed_documents(texts)


async def test_embedding_outage_is_reported_and_next_file_is_ingested() -> None:
    repository = FakeRepository()
    use_case = IngestDocuments(
        tributos_loader(), UnavailableOnceEmbedder(), repository, FakeChunker()
    )

    report = await use_case.execute(
        [SourceFile("primera.pdf", TRIBUTOS), SourceFile("segunda.pdf", TRIBUTOS)]
    )

    assert report.failed == [
        ("primera.pdf", "el servicio de embeddings no está disponible")
    ]
    assert [item.name for item in report.ingested] == ["segunda.pdf"]
    assert set(repository.saved) == {"segunda.pdf"}


async def test_unavailable_chunking_provider_preserves_partial_usage() -> None:
    from src.application.ingest.semantic_chunker import SemanticChunker
    from src.domain.entities import Generation

    provider = AsyncMock()
    provider.generate.side_effect = [
        Generation("[[1,1]]", input_tokens=28, output_tokens=12),
        LLMUnavailableError(),
    ]
    repository = FakeRepository()
    use_case = IngestDocuments(
        tributos_loader(),
        FakeEmbedder(),
        repository,
        SemanticChunker(provider, 1000, window_chars=40),
    )
    report = await use_case.execute([SourceFile(name="tributos.pdf", content=TRIBUTOS)])
    assert report.usage["tributos.pdf"] == ChunkingUsage(28, 12)
    assert report.failed == [
        ("tributos.pdf", "el proveedor de troceado no está disponible")
    ]
    assert repository.saved == {}


class CountingChunker(FakeChunker):
    def __init__(self) -> None:
        self.calls = 0

    async def split(
        self,
        pages: tuple[Page, ...],
        *,
        document_sha256: str = "",
        usage: ChunkingUsage | None = None,
    ) -> list[tuple[int, str]]:
        self.calls += 1
        return await super().split(pages, document_sha256=document_sha256, usage=usage)


async def test_invalid_replacement_target_fails_before_chunking() -> None:
    repository = FakeRepository()
    repository.not_replaceable.add(UUID(int=1))
    loader = tributos_loader()
    chunker = CountingChunker()
    report = await IngestDocuments(loader, FakeEmbedder(), repository, chunker).execute(
        [SourceFile("nueva.pdf", TRIBUTOS, supersedes=UUID(int=1))]
    )
    assert report.failed == [
        (
            "nueva.pdf",
            f"el documento a reemplazar ({UUID(int=1)}) no existe o ya fue reemplazado",
        )
    ]
    assert loader.loaded == []
    assert chunker.calls == 0
    assert repository.saved == {}


async def test_duplicate_saved_by_another_process_is_skipped() -> None:
    repository = FakeRepository()
    with patch.object(
        repository,
        "save",
        new_callable=AsyncMock,
        side_effect=[DuplicateDocumentError(), None],
    ):
        report = await make_use_case(tributos_loader(), repository).execute(
            [SourceFile("primera.pdf", TRIBUTOS), SourceFile("segunda.pdf", TRIBUTOS)]
        )
    assert report.skipped == ["primera.pdf"]
    assert report.failed == []
    assert [d.name for d in report.ingested] == ["segunda.pdf"]


@pytest.mark.parametrize("stage", ["exists", "save"])
async def test_unavailable_database_is_reported_per_document(stage: str) -> None:
    repository = FakeRepository()
    with patch.object(
        repository,
        stage,
        new_callable=AsyncMock,
        side_effect=[
            DocumentStoreUnavailableError(),
            False if stage == "exists" else None,
        ],
    ):
        report = await make_use_case(tributos_loader(), repository).execute(
            [SourceFile("primera.pdf", TRIBUTOS), SourceFile("segunda.pdf", TRIBUTOS)]
        )
    assert report.failed == [("primera.pdf", "la base de datos no está disponible")]
    assert [d.name for d in report.ingested] == ["segunda.pdf"]


async def test_unexpected_error_is_reported_logged_and_next_file_is_ingested(
    caplog: pytest.LogCaptureFixture,
) -> None:
    repository = FakeRepository()
    with patch.object(
        repository,
        "save",
        new_callable=AsyncMock,
        side_effect=[RuntimeError("detalle interno"), None],
    ):
        report = await make_use_case(tributos_loader(), repository).execute(
            [SourceFile("primera.pdf", TRIBUTOS), SourceFile("segunda.pdf", TRIBUTOS)]
        )
    assert report.failed == [("primera.pdf", "error inesperado (RuntimeError)")]
    assert [d.name for d in report.ingested] == ["segunda.pdf"]
    assert "primera.pdf" in report.usage
    assert "Error inesperado al ingerir primera.pdf" in caplog.text
    assert caplog.records[0].exc_info is not None


async def test_embedding_outage_while_chunking_is_reported_as_chunking_failure() -> (
    None
):
    class UnavailableChunker(FakeChunker):
        async def split(
            self,
            pages: tuple[Page, ...],
            *,
            document_sha256: str = "",
            usage: ChunkingUsage | None = None,
        ) -> list[tuple[int, str]]:
            raise EmbeddingUnavailableError()

    repository = FakeRepository()
    report = await make_use_case(
        tributos_loader(), repository, UnavailableChunker()
    ).execute([SourceFile(name="tributos.pdf", content=TRIBUTOS)])

    assert report.failed == [
        ("tributos.pdf", "el proveedor de troceado no está disponible")
    ]
    assert repository.saved == {}
