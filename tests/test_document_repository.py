from datetime import date
from unittest.mock import AsyncMock, Mock
from uuid import UUID

import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import IntegrityError, OperationalError

from src.domain.entities import Chunk, Document, Page, Provenance
from src.domain.exceptions import (
    DocumentReplacementError,
    DocumentStoreUnavailableError,
    DuplicateDocumentError,
)
from src.infrastructure.db.document_repository import SqlAlchemyDocumentRepository
from src.infrastructure.db.models import DocumentModel


def repository() -> tuple[SqlAlchemyDocumentRepository, AsyncMock]:
    session = AsyncMock()
    session.__aenter__.return_value = session
    session.begin = Mock(return_value=AsyncMock())
    session.add = Mock()
    session.add_all = Mock()
    return SqlAlchemyDocumentRepository(Mock(return_value=session)), session


DOCUMENT = Document("Nueva", "nueva.pdf", "a" * 64, (Page(1, ("Texto",)),))
CHUNKS = [Chunk(1, 0, "Texto", (1.0,))]


async def test_replacement_locks_previous_and_saves_without_deleting_history() -> None:
    repo, session = repository()
    previous = DocumentModel(id=UUID(int=1), superseded_by_id=None)
    session.scalar.return_value = previous

    async def assign_id() -> None:
        session.add.call_args.args[0].id = UUID(int=2)

    session.flush.side_effect = assign_id
    await repo.save(DOCUMENT, CHUNKS, supersedes=previous.id)
    statement = session.scalar.await_args.args[0].compile(dialect=postgresql.dialect())
    assert "FOR UPDATE" in str(statement)
    assert previous.id in statement.params.values()
    assert previous.superseded_by_id == UUID(int=2)
    saved = session.add.call_args.args[0]
    assert saved.file_name == "nueva.pdf"
    chunks = list(session.add_all.call_args.args[0])
    assert chunks[0].document_id == UUID(int=2)
    session.delete.assert_not_awaited()
    session.begin.return_value.__aexit__.assert_awaited_once_with(None, None, None)


@pytest.mark.parametrize("missing", [True, False])
async def test_missing_or_superseded_target_rolls_back(missing: bool) -> None:
    repo, session = repository()
    session.scalar.return_value = (
        None if missing else DocumentModel(id=UUID(int=1), superseded_by_id=UUID(int=2))
    )
    with pytest.raises(DocumentReplacementError):
        await repo.save(DOCUMENT, CHUNKS, supersedes=UUID(int=1))
    session.add.assert_not_called()
    assert (
        session.begin.return_value.__aexit__.await_args.args[0]
        is DocumentReplacementError
    )


async def test_duplicate_replacement_rolls_back_transaction() -> None:
    repo, session = repository()
    session.scalar.return_value = DocumentModel(id=UUID(int=1), superseded_by_id=None)
    session.flush.side_effect = IntegrityError("insert", {}, Exception("duplicate"))
    with pytest.raises(DocumentReplacementError):
        await repo.save(DOCUMENT, CHUNKS, supersedes=UUID(int=1))
    assert session.begin.return_value.__aexit__.await_args.args[0] is IntegrityError
    session.add_all.assert_not_called()


async def test_normal_ingestion_does_not_lock_an_existing_document() -> None:
    repo, session = repository()
    await repo.save(DOCUMENT, CHUNKS)
    session.scalar.assert_not_awaited()


async def test_provenance_is_stored_with_the_document() -> None:
    repo, session = repository()
    provenance = Provenance(
        source_url="https://example.org/norma.pdf",
        issuing_entity="Municipalidad Distrital de Carabayllo",
        norm_type="Ordenanza municipal",
        norm_number="530-2026-MDC",
        published_at=date(2026, 4, 17),
        retrieved_at=date(2026, 11, 29),
        validity_status="vigente",
        treatment="OCR",
        original_sha256="b" * 64,
    )
    document = Document(
        "Nueva", "nueva.pdf", "a" * 64, (Page(1, ("Texto",)),), provenance
    )
    await repo.save(document, CHUNKS)
    stored = session.add.call_args_list[0].args[0]
    assert stored.source_url == "https://example.org/norma.pdf"
    assert stored.norm_number == "530-2026-MDC"
    assert stored.published_at == date(2026, 4, 17)
    assert stored.validity_status == "vigente"
    assert stored.original_sha256 == "b" * 64


async def test_document_without_provenance_leaves_the_columns_empty() -> None:
    repo, session = repository()
    await repo.save(DOCUMENT, CHUNKS)
    stored = session.add.call_args_list[0].args[0]
    assert stored.source_url is None
    assert stored.validity_status is None


class UniqueViolationError(Exception):
    def __init__(self, constraint_name: str) -> None:
        super().__init__("duplicate key value")
        self.constraint_name = constraint_name


def integrity_error(constraint: str, *, named: bool) -> IntegrityError:
    driver_error = Exception(
        f'duplicate key value violates unique constraint "{constraint}"'
    )
    if named:
        driver_error.__cause__ = UniqueViolationError(constraint)
    return IntegrityError("insert", {}, driver_error)


@pytest.mark.parametrize("named", [True, False])
async def test_duplicate_content_without_replacement_is_a_domain_error(
    named: bool,
) -> None:
    repo, session = repository()
    error = integrity_error("uq_documents_sha256", named=named)
    session.flush.side_effect = error
    with pytest.raises(DuplicateDocumentError) as raised:
        await repo.save(DOCUMENT, CHUNKS)
    assert raised.value.__cause__ is error


async def test_other_integrity_errors_are_not_masked_as_duplicates() -> None:
    repo, session = repository()
    session.flush.side_effect = integrity_error("fk_chunks_document_id", named=True)
    with pytest.raises(IntegrityError):
        await repo.save(DOCUMENT, CHUNKS)


@pytest.mark.parametrize("found", [True, False])
async def test_can_supersede_checks_current_version_without_locking(
    found: bool,
) -> None:
    repo, session = repository()
    session.scalar.return_value = UUID(int=1) if found else None
    assert await repo.can_supersede(UUID(int=1)) is found
    statement = session.scalar.await_args.args[0].compile(dialect=postgresql.dialect())
    sql = str(statement)
    assert "documents.superseded_by_id IS NULL" in sql
    assert "FOR UPDATE" not in sql
    assert UUID(int=1) in statement.params.values()
    session.begin.assert_not_called()


DOWN = OperationalError("select", {}, ConnectionRefusedError())


@pytest.mark.parametrize("error", [DOWN, ConnectionRefusedError(), TimeoutError()])
@pytest.mark.parametrize(
    "operation", ["list_current", "exists", "can_supersede", "save"]
)
async def test_database_outages_become_a_domain_error(
    error: Exception, operation: str
) -> None:
    repo, session = repository()
    session.execute.side_effect = error
    session.scalar.side_effect = error
    session.flush.side_effect = error
    calls = {
        "list_current": lambda: repo.list_current(0, 10, "q"),
        "exists": lambda: repo.exists("a" * 64),
        "can_supersede": lambda: repo.can_supersede(UUID(int=1)),
        "save": lambda: repo.save(DOCUMENT, CHUNKS),
    }
    with pytest.raises(DocumentStoreUnavailableError) as raised:
        await calls[operation]()
    assert raised.value.__cause__ is error
