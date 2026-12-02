import re
import unicodedata
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta, timezone
from typing import cast

from sqlalchemy import ScalarSelect, func, select
from sqlalchemy.exc import (
    InterfaceError,
    OperationalError,
    TimeoutError as SqlAlchemyTimeoutError,
)
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import aliased

from src.domain.entities import (
    RATING_REASONS,
    LowRatedAnswer,
    QualitySummary,
    RatingReason,
    StarCount,
    UnansweredQuestion,
)
from src.domain.exceptions import QualityUnavailableError
from src.infrastructure.db.models import MessageModel, RatingModel

_UNAVAILABLE = (
    OperationalError,
    InterfaceError,
    SqlAlchemyTimeoutError,
    OSError,
    TimeoutError,
)
LOW_RATING = 2
WORST_LIMIT = 10
UNANSWERED_LIMIT = 20
# Abstenciones que se leen para agrupar; suficiente para un periodo de 90 días.
UNANSWERED_SCAN_LIMIT = 500
_EDGE_PUNCTUATION = " ¿?¡!.,;:"

_answer = aliased(MessageModel, name="answer")
_asked = aliased(MessageModel, name="asked")


def _question() -> ScalarSelect[str]:
    """Pregunta que originó la respuesta: el mensaje anterior de la persona."""
    return (
        select(_asked.content)
        .where(
            _asked.conversation_id == _answer.conversation_id,
            _asked.role == "user",
            _asked.created_at < _answer.created_at,
        )
        .order_by(_asked.created_at.desc())
        .limit(1)
        .scalar_subquery()
    )


def normalize_question(text: str) -> str:
    """Agrupa variantes triviales: mayúsculas, tildes, espacios y signos en los bordes."""
    plain = unicodedata.normalize("NFD", text.casefold())
    plain = "".join(char for char in plain if unicodedata.category(char) != "Mn")
    return re.sub(r"\s+", " ", plain).strip(_EDGE_PUNCTUATION)


def group_questions(
    rows: Sequence[tuple[str | None, datetime]], limit: int = UNANSWERED_LIMIT
) -> tuple[UnansweredQuestion, ...]:
    """Cuenta preguntas equivalentes; muestra la redacción más reciente de cada grupo."""
    groups: dict[str, tuple[str, int, datetime]] = {}
    for question, asked_at in rows:
        key = normalize_question(question or "")
        if not key:
            continue
        shown, count, last = groups.get(
            key, (" ".join((question or "").split()), 0, asked_at)
        )
        groups[key] = (shown, count + 1, max(last, asked_at))
    ranked = sorted(groups.values(), key=lambda item: (-item[1], -item[2].timestamp()))
    return tuple(
        UnansweredQuestion(question=shown, count=count, last_asked_at=last)
        for shown, count, last in ranked[:limit]
    )


def _reason(value: str | None) -> RatingReason | None:
    return cast(RatingReason, value) if value in RATING_REASONS else None


class SqlAlchemyQualityReport:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        self._session_factory = session_factory
        self._now = now

    async def summary(self, days: int) -> QualitySummary:
        since = self._now() - timedelta(days=days)
        rated_since = RatingModel.created_at >= since
        try:
            async with self._session_factory() as session:
                questions = await session.scalar(
                    select(func.count())
                    .select_from(MessageModel)
                    .where(
                        MessageModel.role == "user", MessageModel.created_at >= since
                    )
                )
                rated, average, low = (
                    await session.execute(
                        select(
                            func.count(),
                            func.avg(RatingModel.stars),
                            func.count().filter(RatingModel.stars <= LOW_RATING),
                        ).where(rated_since)
                    )
                ).one()
                star_rows = (
                    await session.execute(
                        select(RatingModel.stars, func.count())
                        .where(rated_since)
                        .group_by(RatingModel.stars)
                    )
                ).all()
                outcome_rows = (
                    await session.execute(
                        select(MessageModel.outcome, func.count())
                        .where(
                            MessageModel.role == "assistant",
                            MessageModel.created_at >= since,
                            MessageModel.outcome.in_(
                                ("no_information", "out_of_scope")
                            ),
                        )
                        .group_by(MessageModel.outcome)
                    )
                ).all()
                worst = (
                    await session.execute(
                        select(
                            _question(),
                            RatingModel.stars,
                            RatingModel.reason,
                            RatingModel.comment,
                            RatingModel.created_at,
                        )
                        .join(_answer, _answer.id == RatingModel.message_id)
                        .where(rated_since, RatingModel.stars <= LOW_RATING)
                        .order_by(RatingModel.stars, RatingModel.created_at.desc())
                        .limit(WORST_LIMIT)
                    )
                ).all()
                unanswered = (
                    await session.execute(
                        select(_question(), _answer.created_at)
                        .where(
                            _answer.role == "assistant",
                            _answer.outcome == "no_information",
                            _answer.created_at >= since,
                        )
                        .order_by(_answer.created_at.desc())
                        .limit(UNANSWERED_SCAN_LIMIT)
                    )
                ).all()
        except _UNAVAILABLE as error:
            raise QualityUnavailableError() from error

        stars = {int(value): int(count) for value, count in star_rows}
        outcomes = {str(value): int(count) for value, count in outcome_rows}
        return QualitySummary(
            days=days,
            questions=int(questions or 0),
            rated=int(rated or 0),
            average_stars=round(float(average), 2) if average is not None else None,
            low_rated=int(low or 0),
            no_information=outcomes.get("no_information", 0),
            out_of_scope=outcomes.get("out_of_scope", 0),
            distribution=tuple(
                StarCount(stars=value, count=stars.get(value, 0))
                for value in range(1, 6)
            ),
            worst=tuple(
                LowRatedAnswer(
                    question=question or "(pregunta no disponible)",
                    stars=int(value),
                    reason=_reason(reason),
                    comment=comment,
                    rated_at=rated_at,
                )
                for question, value, reason, comment, rated_at in worst
            ),
            unanswered=group_questions([(row[0], row[1]) for row in unanswered]),
        )
