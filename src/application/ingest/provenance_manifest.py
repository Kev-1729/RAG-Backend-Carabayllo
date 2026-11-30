import csv
import io
from dataclasses import dataclass
from datetime import date

from src.domain.entities import Provenance
from src.domain.exceptions import InvalidManifestError

REQUIRED_COLUMNS = ("sha256_final",)

# El manifiesto usa "si" para lo vigente; el resto de valores se acepta tal cual.
_VALIDITY = {
    "si": "vigente",
    "vigente": "vigente",
    "no_verificado": "no_verificado",
    "desplazada": "desplazada",
    "derogada": "derogada",
}


@dataclass(frozen=True)
class ManifestEntry:
    title: str | None
    provenance: Provenance


def _text(row: dict[str, str], column: str) -> str | None:
    value = (row.get(column) or "").strip()
    return value or None


def _date(row: dict[str, str], column: str) -> date | None:
    value = _text(row, column)
    if value is None:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        # Valores como "no_verificado" significan que la fecha no se conoce.
        return None


def _validity(row: dict[str, str], line: int) -> str | None:
    value = _text(row, "vigente")
    if value is None:
        return None
    try:
        return _VALIDITY[value.lower()]
    except KeyError:
        raise InvalidManifestError(
            f"línea {line}: la vigencia '{value}' no es válida"
        ) from None


class ProvenanceManifest:
    """Procedencia por documento, identificada por el SHA-256 del archivo final."""

    def __init__(self, entries: dict[str, ManifestEntry]) -> None:
        self._entries = entries

    def __len__(self) -> int:
        return len(self._entries)

    def lookup(self, sha256: str) -> ManifestEntry | None:
        return self._entries.get(sha256.lower())

    @classmethod
    def from_csv(cls, content: str) -> "ProvenanceManifest":
        reader = csv.DictReader(io.StringIO(content.lstrip("﻿")))
        columns = reader.fieldnames or []
        missing = [name for name in REQUIRED_COLUMNS if name not in columns]
        if missing:
            raise InvalidManifestError(f"faltan columnas: {', '.join(missing)}")
        entries: dict[str, ManifestEntry] = {}
        for line, row in enumerate(reader, start=2):
            sha256 = _text(row, "sha256_final")
            if sha256 is None:
                continue
            sha256 = sha256.lower()
            if len(sha256) != 64:
                raise InvalidManifestError(f"línea {line}: SHA-256 inválido")
            if sha256 in entries:
                raise InvalidManifestError(f"línea {line}: SHA-256 repetido")
            entries[sha256] = ManifestEntry(
                title=_text(row, "titulo"),
                provenance=Provenance(
                    source_url=_text(row, "url_origen"),
                    issuing_entity=_text(row, "entidad_emisora"),
                    norm_type=_text(row, "tipo_norma"),
                    norm_number=_text(row, "numero"),
                    published_at=_date(row, "fecha_publicacion"),
                    retrieved_at=_date(row, "fecha_consulta")
                    or _date(row, "fecha_descarga"),
                    validity_status=_validity(row, line),
                    treatment=_text(row, "tratamiento"),
                    original_sha256=_text(row, "sha256_original"),
                ),
            )
        return cls(entries)
