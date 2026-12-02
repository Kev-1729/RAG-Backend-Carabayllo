from uuid import UUID

from pydantic import BaseModel, Field, field_validator

from src.domain.entities import MAX_RATING_COMMENT, RatingReason
from src.interfaces.schemas.text import ensure_storable_text


class RatingRequest(BaseModel):
    stars: int = Field(ge=1, le=5, strict=True)


class RatingResponse(BaseModel):
    message_id: UUID
    stars: int


class RatingFeedbackRequest(BaseModel):
    """«¿Qué faltó?»: motivo de una calificación baja y comentario opcional."""

    reason: RatingReason
    comment: str | None = Field(default=None, max_length=MAX_RATING_COMMENT)

    @field_validator("comment")
    @classmethod
    def reject_unstorable_characters(cls, value: str | None) -> str | None:
        return None if value is None else ensure_storable_text(value)


class RatingFeedbackResponse(BaseModel):
    message_id: UUID
    reason: RatingReason
    comment: str | None
