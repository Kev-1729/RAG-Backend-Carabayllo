from uuid import UUID

from pydantic import BaseModel, Field

from src.domain.entities import MAX_RATING_COMMENT, RatingReason


class RatingRequest(BaseModel):
    stars: int = Field(ge=1, le=5, strict=True)


class RatingResponse(BaseModel):
    message_id: UUID
    stars: int


class RatingFeedbackRequest(BaseModel):
    """«¿Qué faltó?»: motivo de una calificación baja y comentario opcional."""

    reason: RatingReason
    comment: str | None = Field(default=None, max_length=MAX_RATING_COMMENT)


class RatingFeedbackResponse(BaseModel):
    message_id: UUID
    reason: RatingReason
    comment: str | None
