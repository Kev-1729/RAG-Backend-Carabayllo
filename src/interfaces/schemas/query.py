from datetime import date, datetime
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

from src.domain.entities import AnswerSource, Provenance
from src.interfaces.schemas.text import ensure_storable_text


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    conversation_id: UUID | None = None

    @field_validator("question", mode="before")
    @classmethod
    def strip_question(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("question")
    @classmethod
    def reject_unstorable_characters(cls, value: str) -> str:
        return ensure_storable_text(value)


class ProvenanceResponse(BaseModel):
    source_url: str | None = None
    issuing_entity: str | None = None
    norm_type: str | None = None
    norm_number: str | None = None
    published_at: date | None = None
    retrieved_at: date | None = None
    validity_status: str | None = None
    treatment: str | None = None


class SourceResponse(BaseModel):
    document: str
    page: int
    provenance: ProvenanceResponse | None = None


def provenance_response(provenance: Provenance | None) -> ProvenanceResponse | None:
    if provenance is None:
        return None
    return ProvenanceResponse(
        source_url=provenance.source_url,
        issuing_entity=provenance.issuing_entity,
        norm_type=provenance.norm_type,
        norm_number=provenance.norm_number,
        published_at=provenance.published_at,
        retrieved_at=provenance.retrieved_at,
        validity_status=provenance.validity_status,
        treatment=provenance.treatment,
    )


def source_response(source: AnswerSource) -> SourceResponse:
    return SourceResponse(
        document=source.document,
        page=source.page,
        provenance=provenance_response(source.provenance),
    )


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceResponse]
    conversation_id: UUID
    message_id: UUID
    conversation_token: str


class MessageResponse(BaseModel):
    id: UUID
    role: str
    content: str
    created_at: datetime
    sources: list[SourceResponse] = []
