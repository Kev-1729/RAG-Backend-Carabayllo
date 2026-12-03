import pytest

from src.application.ingest.checkpoints import ChunkingUsage
from src.application.ingest.embedding_chunker import EmbeddingChunker, _percentile
from src.domain.entities import Page
from src.domain.exceptions import EmbeddingUnavailableError

# Párrafos largos (al menos 80 caracteres) para que ninguno se una al siguiente.
PAGO_1 = "El pago del impuesto predial se realiza en cuatro cuotas trimestrales durante el año."
PAGO_2 = "La primera cuota del impuesto predial vence el último día hábil del mes de febrero."
PAGO_3 = "Quien paga el impuesto predial completo al inicio del año recibe un descuento anual."
LICENCIA_1 = "La licencia de funcionamiento se solicita con el formato de declaración jurada firmado."
LICENCIA_2 = "Para la licencia de funcionamiento se requiere el certificado de defensa civil vigente."


class TopicEmbedder:
    """Vector fijo por tema: (1, 0) para el predial y (0, 1) para la licencia."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    async def embed_documents(self, texts: list[str]) -> list[tuple[float, ...]]:
        self.calls.append(texts)
        return [
            (0.0, 1.0) if "licencia" in text.lower() else (1.0, 0.0) for text in texts
        ]

    async def embed_query(self, text: str) -> tuple[float, ...]:
        raise AssertionError("El troceado no genera embeddings de consultas")


class UnavailableEmbedder(TopicEmbedder):
    async def embed_documents(self, texts: list[str]) -> list[tuple[float, ...]]:
        raise EmbeddingUnavailableError()


def pages(*groups: tuple[str, ...]) -> tuple[Page, ...]:
    return tuple(
        Page(number=number, paragraphs=paragraphs)
        for number, paragraphs in enumerate(groups, start=1)
    )


async def test_cuts_where_the_topic_changes() -> None:
    chunker = EmbeddingChunker(TopicEmbedder(), max_chars=10_000)

    pieces = await chunker.split(
        pages((PAGO_1, PAGO_2), (PAGO_3, LICENCIA_1), (LICENCIA_2,))
    )

    assert pieces == [
        (1, f"{PAGO_1}\n\n{PAGO_2}\n\n{PAGO_3}"),
        (2, f"{LICENCIA_1}\n\n{LICENCIA_2}"),
    ]


async def test_groups_are_packed_up_to_max_chars() -> None:
    chunker = EmbeddingChunker(TopicEmbedder(), max_chars=len(PAGO_1) + 10)

    pieces = await chunker.split(pages((PAGO_1, PAGO_2, LICENCIA_1)))

    assert pieces == [(1, PAGO_1), (1, PAGO_2), (1, LICENCIA_1)]


async def test_short_paragraph_stays_with_the_next_one() -> None:
    embedder = TopicEmbedder()
    chunker = EmbeddingChunker(embedder, max_chars=10_000)

    pieces = await chunker.split(
        pages((PAGO_1, PAGO_2), ("Licencias", LICENCIA_1, LICENCIA_2))
    )

    assert embedder.calls == [
        [PAGO_1, PAGO_2, f"Licencias\n\n{LICENCIA_1}", LICENCIA_2]
    ]
    assert pieces == [
        (1, f"{PAGO_1}\n\n{PAGO_2}"),
        (2, f"Licencias\n\n{LICENCIA_1}\n\n{LICENCIA_2}"),
    ]


async def test_trailing_short_paragraphs_join_the_last_unit() -> None:
    embedder = TopicEmbedder()
    chunker = EmbeddingChunker(embedder, max_chars=10_000)

    pieces = await chunker.split(pages((PAGO_1, PAGO_2, "Firma", "Sello")))

    assert embedder.calls == [[PAGO_1, f"{PAGO_2}\n\nFirma\n\nSello"]]
    assert pieces == [(1, f"{PAGO_1}\n\n{PAGO_2}\n\nFirma\n\nSello")]


async def test_single_unit_needs_no_embeddings() -> None:
    embedder = TopicEmbedder()
    chunker = EmbeddingChunker(embedder, max_chars=10_000)

    pieces = await chunker.split(pages(("Título", "Subtítulo")))

    assert embedder.calls == []
    assert pieces == [(1, "Título\n\nSubtítulo")]


async def test_document_without_paragraphs_returns_no_pieces() -> None:
    embedder = TopicEmbedder()

    assert await EmbeddingChunker(embedder, max_chars=1000).split(pages(())) == []
    assert embedder.calls == []


async def test_does_not_consume_llm_tokens() -> None:
    usage = ChunkingUsage()

    await EmbeddingChunker(TopicEmbedder(), max_chars=1000).split(
        pages((PAGO_1, LICENCIA_1)), document_sha256="abc", usage=usage
    )

    assert usage == ChunkingUsage()


async def test_embedding_outage_propagates() -> None:
    chunker = EmbeddingChunker(UnavailableEmbedder(), max_chars=1000)

    with pytest.raises(EmbeddingUnavailableError):
        await chunker.split(pages((PAGO_1, LICENCIA_1)))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_chars": 0},
        {"max_chars": 1000, "break_percentile": -1},
        {"max_chars": 1000, "break_percentile": 101},
        {"max_chars": 1000, "min_paragraph_chars": -1},
        {"max_chars": 1000, "heading_bonus": -0.1},
    ],
)
def test_rejects_invalid_settings(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        EmbeddingChunker(TopicEmbedder(), **kwargs)  # type: ignore[arg-type]


def test_percentile_interpolates_like_numpy() -> None:
    values = [0.4, 0.1, 0.3, 0.2]

    assert _percentile(values, 0) == 0.1
    assert _percentile(values, 100) == 0.4
    assert _percentile(values, 50) == pytest.approx(0.25)
    assert _percentile(values, 90) == pytest.approx(0.37)


async def test_oversized_group_is_split_at_its_sharpest_change() -> None:
    # Con el percentil 100 no hay cortes por tema: todo es un grupo demasiado grande.
    tail = f"Licencias\n\n{LICENCIA_1}\n\n{LICENCIA_2}"
    chunker = EmbeddingChunker(
        TopicEmbedder(), max_chars=len(tail), break_percentile=100
    )

    pieces = await chunker.split(pages((PAGO_1, "Licencias", LICENCIA_1, LICENCIA_2)))

    # Empaquetar párrafo por párrafo dejaría «Licencias» al final del primer fragmento.
    assert pieces == [(1, PAGO_1), (1, tail)]


async def test_parts_of_a_split_group_are_joined_when_they_fit() -> None:
    class SteppedEmbedder(TopicEmbedder):
        async def embed_documents(self, texts: list[str]) -> list[tuple[float, ...]]:
            # Saltos crecientes: el más marcado está entre el tercero y el cuarto.
            steps: list[tuple[float, ...]] = [
                (1.0, 0.0),
                (1.0, 0.1),
                (1.0, 0.3),
                (0.0, 1.0),
            ]
            return steps[: len(texts)]

    texts = (PAGO_1, PAGO_2, PAGO_3, LICENCIA_1)
    chunker = EmbeddingChunker(
        SteppedEmbedder(),
        max_chars=len(PAGO_1) + len(PAGO_2) + 2,
        break_percentile=100,
    )

    pieces = await chunker.split(pages(texts))

    assert pieces == [(1, f"{PAGO_1}\n\n{PAGO_2}"), (1, PAGO_3), (1, LICENCIA_1)]


ARTICULO = "Artículo 2.- Del fraccionamiento"


async def test_prefers_to_cut_before_a_heading() -> None:
    # Mismo tema en todo el texto: sin el bono no habría ningún corte.
    chunker = EmbeddingChunker(TopicEmbedder(), max_chars=10_000)

    pieces = await chunker.split(pages((PAGO_1, PAGO_2, ARTICULO, PAGO_3)))

    assert pieces == [
        (1, f"{PAGO_1}\n\n{PAGO_2}"),
        (1, f"{ARTICULO}\n\n{PAGO_3}"),
    ]


async def test_heading_bonus_can_be_turned_off() -> None:
    chunker = EmbeddingChunker(TopicEmbedder(), max_chars=10_000, heading_bonus=0)

    pieces = await chunker.split(pages((PAGO_1, PAGO_2, ARTICULO, PAGO_3)))

    assert pieces == [(1, f"{PAGO_1}\n\n{PAGO_2}\n\n{ARTICULO}\n\n{PAGO_3}")]


async def test_oversized_group_is_split_before_a_heading() -> None:
    # Sin cortes por tema (percentil 100) ni saltos de contenido: decide el bono.
    head = f"{PAGO_1}\n\n{PAGO_2}"
    chunker = EmbeddingChunker(
        TopicEmbedder(), max_chars=len(head) + 50, break_percentile=100
    )

    pieces = await chunker.split(pages((PAGO_1, PAGO_2, "PRIMERA.- Vigencia", PAGO_3)))

    assert pieces == [(1, head), (1, f"PRIMERA.- Vigencia\n\n{PAGO_3}")]
