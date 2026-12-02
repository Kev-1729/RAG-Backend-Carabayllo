import argparse
import asyncio
import hashlib
from pathlib import Path
from uuid import UUID

from src.application.ingest.ingest_documents import IngestionReport, SourceFile
from src.application.ingest.provenance_manifest import ProvenanceManifest
from src.container.ingest import ingest_documents
from src.domain.exceptions import InvalidManifestError


async def ingest(
    folder: Path,
    supersedes: UUID | None = None,
    manifest: ProvenanceManifest | None = None,
) -> IngestionReport:
    files: list[SourceFile] = []
    unreadable: list[tuple[str, str]] = []
    without_provenance: list[str] = []
    paths = sorted(folder.glob("*.pdf"))
    if supersedes is not None and len(paths) != 1:
        return IngestionReport(
            failed=[
                (str(folder), "--replace requiere exactamente un PDF en la carpeta")
            ]
        )
    for path in paths:
        try:
            content = path.read_bytes()
        except OSError as error:
            unreadable.append((path.name, f"no se pudo leer el archivo: {error}"))
            continue
        entry = (
            manifest.lookup(hashlib.sha256(content).hexdigest())
            if manifest is not None
            else None
        )
        if manifest is not None and entry is None:
            without_provenance.append(path.name)
        files.append(
            SourceFile(
                name=path.name,
                content=content,
                supersedes=supersedes,
                title=entry.title if entry else None,
                provenance=entry.provenance if entry else None,
            )
        )
    async with ingest_documents() as use_case:
        report = await use_case.execute(files)
    report.failed.extend(unreadable)
    report.without_provenance.extend(without_provenance)
    return report


def print_report(report: IngestionReport) -> None:
    print(f"Ingeridos: {len(report.ingested)}")
    for item in report.ingested:
        print(f"  + {item.name} ({item.pages} páginas, {item.chunks} fragmentos)")
    print(f"Omitidos (ya existían): {len(report.skipped)}")
    for name in report.skipped:
        print(f"  = {name}")
    if report.without_provenance:
        print(f"Sin procedencia en el manifiesto: {len(report.without_provenance)}")
        for name in report.without_provenance:
            print(f"  ? {name}")
    print(f"Fallidos: {len(report.failed)}")
    for name, reason in report.failed:
        print(f"  ! {name}: {reason}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Ingiere los PDF de una carpeta en la base de datos."
    )
    parser.add_argument("folder", type=Path, help="carpeta con los PDF a ingerir")
    parser.add_argument(
        "--replace",
        type=UUID,
        metavar="DOCUMENT_ID",
        help="UUID de la versión vigente a reemplazar; requiere una carpeta con un solo PDF",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        metavar="CSV",
        help="manifiesto CSV con la procedencia; se cruza por el SHA-256 del archivo",
    )
    args = parser.parse_args()
    if not args.folder.is_dir():
        parser.error(f"no existe la carpeta: {args.folder}")

    manifest = None
    if args.manifest is not None:
        try:
            manifest = ProvenanceManifest.from_csv(
                args.manifest.read_text(encoding="utf-8")
            )
        except (OSError, InvalidManifestError) as error:
            parser.error(f"no se pudo leer el manifiesto: {error}")

    report = asyncio.run(ingest(args.folder, args.replace, manifest))
    print_report(report)
    return 1 if report.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
