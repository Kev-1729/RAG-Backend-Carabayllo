from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Literal, get_args
from uuid import UUID

# Cómo terminó una respuesta. Las abstenciones se guardan para detectar documentos
# que faltan en la base sin tener que comparar el texto de la respuesta.
AnswerOutcome = Literal["answered", "no_information", "out_of_scope", "conversational"]
ANSWER_OUTCOMES: tuple[AnswerOutcome, ...] = get_args(AnswerOutcome)

# Motivo que la persona indica al calificar con 1 o 2 estrellas («¿Qué faltó?»).
RatingReason = Literal[
    "incorrect", "outdated", "unanswered", "confusing", "missing_source"
]
RATING_REASONS: tuple[RatingReason, ...] = get_args(RatingReason)
MAX_RATING_COMMENT = 500


@dataclass(frozen=True)
class Query:
    text: str
    conversation_id: UUID | None = None


@dataclass(frozen=True)
class AnswerSource:
    document_id: UUID
    document: str
    page: int
    provenance: "Provenance | None" = None


@dataclass(frozen=True)
class AnswerReference:
    """Contexto de una respuesta sin abstención; no certifica citas utilizadas.

    Rank desde 1; score = 1 - distancia coseno, con rango [-1, 1].
    """

    chunk_id: UUID
    rank: int
    score: float


@dataclass(frozen=True)
class Answer:
    text: str
    sources: tuple[AnswerSource, ...] = ()
    conversation_id: UUID | None = None
    message_id: UUID | None = None
    model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: int | None = None
    references: tuple[AnswerReference, ...] = ()
    outcome: AnswerOutcome = "answered"


@dataclass(frozen=True)
class Generation:
    text: str
    model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    truncated: bool = False


@dataclass(frozen=True)
class ChatMessage:
    id: UUID
    role: str
    content: str
    created_at: datetime
    sources: tuple[AnswerSource, ...] = ()


@dataclass(frozen=True)
class Page:
    number: int
    paragraphs: tuple[str, ...]


@dataclass(frozen=True)
class Provenance:
    """Origen verificable de un documento; todo campo desconocido queda en None."""

    source_url: str | None = None
    issuing_entity: str | None = None
    norm_type: str | None = None
    norm_number: str | None = None
    published_at: date | None = None
    retrieved_at: date | None = None
    validity_status: str | None = None
    treatment: str | None = None
    original_sha256: str | None = None


@dataclass(frozen=True)
class CatalogDocument:
    title: str
    provenance: Provenance | None


@dataclass(frozen=True)
class Document:
    title: str
    file_name: str
    sha256: str
    pages: tuple[Page, ...]
    provenance: Provenance | None = None

    @property
    def page_count(self) -> int:
        return len(self.pages)


@dataclass(frozen=True)
class Chunk:
    page: int
    index: int
    content: str
    embedding: tuple[float, ...]


@dataclass(frozen=True)
class RetrievedChunk:
    """Fragmento recuperado; page es la página inicial y menor distance es mejor."""

    document_id: UUID
    title: str
    file_name: str
    page: int
    content: str
    distance: float
    chunk_id: UUID = field(kw_only=True)
    provenance: Provenance | None = field(default=None, kw_only=True)


@dataclass(frozen=True)
class StarCount:
    stars: int
    count: int


@dataclass(frozen=True)
class LowRatedAnswer:
    question: str
    stars: int
    reason: RatingReason | None
    comment: str | None
    rated_at: datetime


@dataclass(frozen=True)
class UnansweredQuestion:
    question: str
    count: int
    last_asked_at: datetime


@dataclass(frozen=True)
class QualitySummary:
    """Resumen de calidad de las respuestas desde una fecha."""

    days: int
    questions: int
    rated: int
    average_stars: float | None
    low_rated: int
    no_information: int
    out_of_scope: int
    distribution: tuple[StarCount, ...]
    worst: tuple[LowRatedAnswer, ...]
    unanswered: tuple[UnansweredQuestion, ...]
