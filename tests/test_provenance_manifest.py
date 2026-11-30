from datetime import date

import pytest

from src.application.ingest.provenance_manifest import ProvenanceManifest
from src.domain.exceptions import InvalidManifestError

SHA_A = "a" * 64
SHA_B = "b" * 64
HEADER = (
    "archivo,titulo,tipo_norma,numero,entidad_emisora,url_origen,"
    "fecha_publicacion,fecha_consulta,fecha_descarga,vigente,tratamiento,"
    "sha256_original,sha256_final\n"
)


def manifest(*rows: str) -> ProvenanceManifest:
    return ProvenanceManifest.from_csv(HEADER + "".join(rows))


def test_row_is_mapped_to_provenance_and_found_by_sha256() -> None:
    result = manifest(
        "a.pdf,Modificación del TUPA,Ordenanza municipal,530-2026-MDC,"
        "Municipalidad Distrital de Carabayllo,https://example.org/a.pdf,"
        f"2026-04-17,2026-11-29,2026-11-28,si,OCR,{SHA_B},{SHA_A}\n"
    )
    entry = result.lookup(SHA_A.upper())
    assert entry is not None
    assert entry.title == "Modificación del TUPA"
    provenance = entry.provenance
    assert provenance.source_url == "https://example.org/a.pdf"
    assert provenance.norm_number == "530-2026-MDC"
    assert provenance.published_at == date(2026, 4, 17)
    assert provenance.retrieved_at == date(2026, 11, 29)
    assert provenance.validity_status == "vigente"
    assert provenance.original_sha256 == SHA_B
    assert len(result) == 1
    assert result.lookup(SHA_B) is None


def test_unknown_dates_become_empty_and_download_date_is_the_fallback() -> None:
    result = manifest(
        f"a.pdf,T,,,,,no_verificado,,2026-11-28,no_verificado,,,{SHA_A}\n"
    )
    entry = result.lookup(SHA_A)
    assert entry is not None
    assert entry.provenance.published_at is None
    assert entry.provenance.retrieved_at == date(2026, 11, 28)
    assert entry.provenance.validity_status == "no_verificado"
    assert entry.provenance.source_url is None


def test_rows_without_a_final_hash_are_ignored() -> None:
    result = manifest("a.pdf,T,,,,,,,,si,,,\n")
    assert len(result) == 0


def test_byte_order_mark_is_accepted() -> None:
    result = ProvenanceManifest.from_csv(
        "\ufeff" + HEADER + f"a.pdf,T,,,,,,,,si,,,{SHA_A}\n"
    )
    assert len(result) == 1


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("archivo,titulo\na.pdf,T\n", "faltan columnas"),
        (HEADER + "a.pdf,T,,,,,,,,si,,,corto\n", "SHA-256 inválido"),
        (
            HEADER + f"a.pdf,T,,,,,,,,si,,,{SHA_A}\nb.pdf,T,,,,,,,,si,,,{SHA_A}\n",
            "repetido",
        ),
        (HEADER + f"a.pdf,T,,,,,,,,quizas,,,{SHA_A}\n", "vigencia"),
    ],
)
def test_invalid_manifest_is_rejected(content: str, message: str) -> None:
    with pytest.raises(InvalidManifestError, match=message):
        ProvenanceManifest.from_csv(content)


def test_empty_validity_is_left_unknown() -> None:
    result = manifest(f"a.pdf,T,,,,,,,,,,,{SHA_A}\n")
    entry = result.lookup(SHA_A)
    assert entry is not None
    assert entry.provenance.validity_status is None
