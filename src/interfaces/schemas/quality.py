from datetime import datetime

from pydantic import BaseModel

from src.domain.entities import QualitySummary, RatingReason


class StarCountResponse(BaseModel):
    stars: int
    count: int


class LowRatedAnswerResponse(BaseModel):
    question: str
    stars: int
    reason: RatingReason | None
    comment: str | None
    rated_at: datetime


class UnansweredQuestionResponse(BaseModel):
    question: str
    count: int
    last_asked_at: datetime


class QualitySummaryResponse(BaseModel):
    days: int
    questions: int
    rated: int
    average_stars: float | None
    low_rated: int
    no_information: int
    out_of_scope: int
    distribution: list[StarCountResponse]
    worst: list[LowRatedAnswerResponse]
    unanswered: list[UnansweredQuestionResponse]

    @classmethod
    def from_entity(cls, summary: QualitySummary) -> "QualitySummaryResponse":
        return cls(
            days=summary.days,
            questions=summary.questions,
            rated=summary.rated,
            average_stars=summary.average_stars,
            low_rated=summary.low_rated,
            no_information=summary.no_information,
            out_of_scope=summary.out_of_scope,
            distribution=[
                StarCountResponse(stars=item.stars, count=item.count)
                for item in summary.distribution
            ],
            worst=[
                LowRatedAnswerResponse(
                    question=item.question,
                    stars=item.stars,
                    reason=item.reason,
                    comment=item.comment,
                    rated_at=item.rated_at,
                )
                for item in summary.worst
            ],
            unanswered=[
                UnansweredQuestionResponse(
                    question=item.question,
                    count=item.count,
                    last_asked_at=item.last_asked_at,
                )
                for item in summary.unanswered
            ],
        )
