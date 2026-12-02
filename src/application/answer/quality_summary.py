from src.domain.entities import QualitySummary
from src.domain.ports import QualityReport

MAX_SUMMARY_DAYS = 90


class GetQualitySummary:
    """Resumen de calidad de los últimos días para el panel interno del equipo."""

    def __init__(self, report: QualityReport) -> None:
        self._report = report

    async def execute(self, days: int) -> QualitySummary:
        if isinstance(days, bool) or not 1 <= days <= MAX_SUMMARY_DAYS:
            raise ValueError(f"days must be between 1 and {MAX_SUMMARY_DAYS}")
        return await self._report.summary(days)
