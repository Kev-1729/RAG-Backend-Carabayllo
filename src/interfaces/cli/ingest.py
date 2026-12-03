import argparse
import asyncio
import hashlib
from pathlib import Path
from uuid import UUID

from src.application.ingest.ingest_documents import IngestionReport, SourceFile
from src.application.ingest.provenance_manifest import ProvenanceManifest
from src.container.ingest import CHUNKERS, ChunkerName, ingest_documents
from src.domain.exceptions import InvalidManifestError


async def ingest(
    folder: Path,
    supersedes: UUID | None = None,
    manifest: ProvenanceManifest | None = None,
    checkpoint_dir: Path | None = None,
    chunker: ChunkerName = "claude",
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
    context = ingest_documents(checkpoint_dir=checkpoint_dir, chunker=chunker)
    async with context as use_case:
        report = await use_case.execute(files)
    report.failed.extend(unreadable)
    report.without_provenance.extend(without_provenance)
    return report


def print_report(report: IngestionReport, *, show_usage: bool = True) -> None:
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

    if show_usage and report.usage:
        print("Tokens del troceado (entrada / salida):")
        for name, usage in report.usage.items():
            print(f"  {name}: {usage.input_tokens} / {usage.output_tokens}")
        input_total = sum(usage.input_tokens for usage in report.usage.values())
        output_total = sum(usage.output_tokens for usage in report.usage.values())
        print(f"  Total: {input_total} / {output_total}")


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
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        help="carpeta local para reanudar ventanas del troceado (solo con claude)",
    )
    parser.add_argument(
        "--chunker",
        choices=CHUNKERS,
        default="claude",
        help=(
            "cómo agrupar párrafos: claude (por defecto) pide los grupos al LLM; "
            "embeddings corta donde cambia el tema según Voyage, sin usar Claude"
        ),
    )
    args = parser.parse_args()
    if not args.folder.is_dir():
        parser.error(f"no existe la carpeta: {args.folder}")
    if args.chunker == "embeddings" and args.checkpoint_dir is not None:
        parser.error("--checkpoint-dir solo se usa con --chunker claude")

    manifest = None
    if args.manifest is not None:
        try:
            manifest = ProvenanceManifest.from_csv(
                args.manifest.read_text(encoding="utf-8")
            )
        except (OSError, InvalidManifestError) as error:
            parser.error(f"no se pudo leer el manifiesto: {error}")

    report = asyncio.run(
        ingest(
            args.folder,
            args.replace,
            manifest,
            checkpoint_dir=args.checkpoint_dir,
            chunker=args.chunker,
        )
    )
    # El troceado por embeddings no usa Claude: no hay tokens que informar.
    print_report(report, show_usage=args.chunker == "claude")
    return 1 if report.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
