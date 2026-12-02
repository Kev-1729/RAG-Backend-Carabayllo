import hashlib
from pathlib import Path
from unittest.mock import AsyncMock, Mock
from uuid import UUID

import pytest

from src.application.ingest.ingest_documents import IngestionReport, SourceFile
from src.application.ingest.provenance_manifest import ProvenanceManifest
from src.domain.entities import Provenance
from src.interfaces.cli import ingest as cli


@pytest.mark.parametrize("count", [0, 2])
async def test_replace_requires_exactly_one_pdf_before_opening_services(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, count: int
) -> None:
    for index in range(count):
        (tmp_path / f"{index}.pdf").write_bytes(b"pdf")
    factory = Mock()
    monkeypatch.setattr(cli, "ingest_documents", factory)
    report = await cli.ingest(tmp_path, UUID(int=1))
    assert len(report.failed) == 1
    factory.assert_not_called()


async def test_cli_passes_replacement_target_with_file_contents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "new.pdf").write_bytes(b"pdf")
    use_case = AsyncMock()
    use_case.execute.return_value = IngestionReport()
    context = AsyncMock()
    context.__aenter__.return_value = use_case
    monkeypatch.setattr(cli, "ingest_documents", Mock(return_value=context))
    await cli.ingest(tmp_path, UUID(int=1))
    use_case.execute.assert_awaited_once_with(
        [SourceFile("new.pdf", b"pdf", supersedes=UUID(int=1))]
    )


async def test_manifest_is_matched_by_hash_and_unmatched_files_are_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "con.pdf").write_bytes(b"con-procedencia")
    (tmp_path / "sin.pdf").write_bytes(b"sin-procedencia")
    sha256 = hashlib.sha256(b"con-procedencia").hexdigest()
    manifest = ProvenanceManifest.from_csv(
        f"titulo,numero,vigente,sha256_final\nArbitrios 2026,519-MDC,si,{sha256}\n"
    )
    use_case = AsyncMock()
    use_case.execute.return_value = IngestionReport()
    context = AsyncMock()
    context.__aenter__.return_value = use_case
    monkeypatch.setattr(cli, "ingest_documents", Mock(return_value=context))

    report = await cli.ingest(tmp_path, manifest=manifest)

    files = use_case.execute.await_args.args[0]
    by_name = {file.name: file for file in files}
    assert by_name["con.pdf"].title == "Arbitrios 2026"
    assert by_name["con.pdf"].provenance == Provenance(
        norm_number="519-MDC", validity_status="vigente"
    )
    assert by_name["sin.pdf"].provenance is None
    assert report.without_provenance == ["sin.pdf"]


async def test_without_a_manifest_nothing_is_reported_as_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "a.pdf").write_bytes(b"a")
    use_case = AsyncMock()
    use_case.execute.return_value = IngestionReport()
    context = AsyncMock()
    context.__aenter__.return_value = use_case
    monkeypatch.setattr(cli, "ingest_documents", Mock(return_value=context))

    report = await cli.ingest(tmp_path)

    assert report.without_provenance == []
