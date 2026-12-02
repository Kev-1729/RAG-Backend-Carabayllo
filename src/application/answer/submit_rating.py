from uuid import UUID

from src.domain.entities import MAX_RATING_COMMENT, RATING_REASONS, RatingReason
from src.domain.exceptions import (
    InvalidRatingError,
    MessageNotFoundError,
    RatingNotFoundError,
)
from src.domain.ports import RatingRepository


class SubmitRating:
    def __init__(self, repository: RatingRepository) -> None:
        self._repository = repository

    async def execute(
        self, message_id: UUID, stars: int, *, conversation_id: UUID | None = None
    ) -> None:
        if isinstance(stars, bool) or not isinstance(stars, int) or not 1 <= stars <= 5:
            raise InvalidRatingError()
        await self._ensure_answer(message_id, conversation_id)
        await self._repository.save(message_id, stars)

    async def add_feedback(
        self,
        message_id: UUID,
        reason: RatingReason,
        comment: str | None = None,
        *,
        conversation_id: UUID | None = None,
    ) -> str | None:
        """Guarda «¿Qué faltó?» en una calificación existente; devuelve el comentario.

        Un segundo envío reemplaza el anterior: la persona puede corregir el motivo.
        """
        if reason not in RATING_REASONS:
            raise InvalidRatingError()
        text = (comment or "").strip() or None
        if text is not None and len(text) > MAX_RATING_COMMENT:
            raise InvalidRatingError()
        await self._ensure_answer(message_id, conversation_id)
        if not await self._repository.save_feedback(message_id, reason, text):
            raise RatingNotFoundError()
        return text

    async def _ensure_answer(
        self, message_id: UUID, conversation_id: UUID | None
    ) -> None:
        role = (
            await self._repository.message_role(
                message_id, conversation_id=conversation_id
            )
            if conversation_id is not None
            else await self._repository.message_role(message_id)
        )
        if role is None:
            raise MessageNotFoundError()
        if role != "assistant":
            raise InvalidRatingError()
