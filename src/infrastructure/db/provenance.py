from typing import Any

from src.domain.entities import Provenance
from src.infrastructure.db.models import DocumentModel

PROVENANCE_COLUMNS = (
    DocumentModel.source_url,
    DocumentModel.issuing_entity,
    DocumentModel.norm_type,
    DocumentModel.norm_number,
    DocumentModel.published_at,
    DocumentModel.retrieved_at,
    DocumentModel.validity_status,
    DocumentModel.treatment,
    DocumentModel.original_sha256,
)


def provenance_from_row(row: Any) -> Provenance | None:
    """Procedencia de una fila con PROVENANCE_COLUMNS; None si no hay ningún dato."""
    provenance = Provenance(
        source_url=row.source_url,
        issuing_entity=row.issuing_entity,
        norm_type=row.norm_type,
        norm_number=row.norm_number,
        published_at=row.published_at,
        retrieved_at=row.retrieved_at,
        validity_status=row.validity_status,
        treatment=row.treatment,
        original_sha256=getattr(row, "original_sha256", None),
    )
    return provenance if provenance != Provenance() else None
