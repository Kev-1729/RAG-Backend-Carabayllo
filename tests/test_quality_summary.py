from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from pytest import MonkeyPatch
from sqlalchemy.dialects import postgresql

from src import config
from src.application.answer.quality_summary import GetQualitySummary
from src.application.answer.submit_rating import SubmitRating
from src.container import security
from src.container.answer import AnswerServices
from src.domain.entities import (
    LowRatedAnswer,
    QualitySummary,
    StarCount,
    UnansweredQuestion,
)
from src.domain.exceptions import QualityUnavailableError
from src.domain.ports import QualityReport, RatingRepository, RequestLimiter
from src.infrastructure.db.quality_report import (
    SqlAlchemyQualityReport,
    group_questions,
    normalize_question,
)
from tests.test_query_endpoint import TEST_ACCESS_SECRET, _rag

NOW = datetime(2026, 12, 2, 12, tzinfo=timezone.utc)
KEY = "clave-de-prueba-16+"
SUMMARY = QualitySummary(
    days=7,
    questions=412,
    rated=163,
    average_stars=4.1,
    low_rated=20,
    no_information=31,
    out_of_scope=4,
    distribution=tuple(StarCount(value, value * 10) for value in range(1, 6)),
    worst=(LowRatedAnswer("¿Costo del mototaxi?", 1, "outdated", None, NOW),),
    unanswered=(UnansweredQuestion("Bolsa de trabajo", 7, NOW),),
)


async def test_use_case_validates_the_period() -> None:
    report = AsyncMock(spec=QualityReport)
    report.summary.return_value = SUMMARY
    use_case = GetQualitySummary(report)
    assert await use_case.execute(7) is SUMMARY
    for days in (0, 91, True):
        with pytest.raises(ValueError):
            await use_case.execute(days)
    report.summary.assert_awaited_once_with(7)


def test_questions_are_grouped_ignoring_case_accents_and_punctuation() -> None:
    older, newer = NOW - timedelta(days=1), NOW
    grouped = group_questions(
        [
            ("¿Bolsa de  trabajo?", newer),
            ("bolsa de trabajo", older),
            ("Recojo de maleza", older),
            (None, newer),
            ("¿?", newer),
        ]
    )
    assert grouped == (
        UnansweredQuestion("¿Bolsa de trabajo?", 2, newer),
        UnansweredQuestion("Recojo de maleza", 1, older),
    )
    assert normalize_question(" ¿Qué  TRÁMITE? ") == "que tramite"


def test_grouping_keeps_the_most_frequent_first_and_respects_the_limit() -> None:
    rows = [("a", NOW), ("b", NOW), ("b", NOW), ("c", NOW - timedelta(hours=1))]
    assert [item.question for item in group_questions(rows, limit=2)] == ["b", "a"]


def report_with(results: list[object]) -> tuple[SqlAlchemyQualityReport, AsyncMock]:
    session = AsyncMock()
    session.__aenter__.return_value = session
    session.scalar.return_value = 12
    session.execute.side_effect = results
    return SqlAlchemyQualityReport(Mock(return_value=session), now=lambda: NOW), session


def result(one: object = None, rows: list[tuple[object, ...]] | None = None) -> Mock:
    value = Mock()
    value.one.return_value = one
    value.all.return_value = rows or []
    return value


async def test_repository_builds_the_summary() -> None:
    report, session = report_with(
        [
            result(one=(5, 3.3333, 2)),
            result(rows=[(1, 1), (2, 1), (5, 3)]),
            result(rows=[("no_information", 4), ("out_of_scope", 1)]),
            result(
                rows=[
                    (None, 1, "otro", None, NOW),
                    ("¿Costo?", 2, "outdated", "x", NOW),
                ]
            ),
            result(rows=[("Bolsa de trabajo", NOW), ("bolsa de trabajo", NOW)]),
        ]
    )
    summary = await report.summary(7)

    assert (summary.questions, summary.rated, summary.low_rated) == (12, 5, 2)
    assert summary.average_stars == 3.33
    assert (summary.no_information, summary.out_of_scope) == (4, 1)
    assert [item.count for item in summary.distribution] == [1, 1, 0, 0, 3]
    assert summary.worst[0] == LowRatedAnswer(
        "(pregunta no disponible)", 1, None, None, NOW
    )
    assert summary.worst[1].reason == "outdated"
    assert summary.unanswered == (UnansweredQuestion("Bolsa de trabajo", 2, NOW),)

    since = NOW - timedelta(days=7)
    count = session.scalar.await_args.args[0].compile(dialect=postgresql.dialect())
    assert since in count.params.values()
    worst = str(
        session.execute.await_args_list[3].args[0].compile(dialect=postgresql.dialect())
    )
    assert "ratings.stars <=" in worst
    assert "asked.role =" in worst and "asked.created_at < answer.created_at" in worst


async def test_repository_without_ratings_reports_no_average() -> None:
    report, _ = report_with(
        [result(one=(0, None, 0)), result(), result(), result(), result()]
    )
    summary = await report.summary(30)
    assert (summary.days, summary.rated, summary.average_stars) == (30, 0, None)
    assert [item.count for item in summary.distribution] == [0] * 5


async def test_repository_translates_connection_errors() -> None:
    report, session = report_with([])
    session.scalar.side_effect = ConnectionRefusedError()
    with pytest.raises(QualityUnavailableError):
        await report.summary(7)


@contextmanager
def quality_client(
    monkeypatch: MonkeyPatch, key: str | None, report: AsyncMock | None = None
) -> Iterator[TestClient]:
    settings = config.Settings(
        api_access_secret=SecretStr(TEST_ACCESS_SECRET),
        _env_file=None,  # type: ignore[call-arg]
        anthropic_api_key=SecretStr("test"),
        llm_model="test-model",
        database_url=SecretStr("postgresql+asyncpg://test:test@localhost/test"),
        voyage_api_key=SecretStr("test"),
        quality_access_key=SecretStr(key) if key else None,
    )
    monkeypatch.setattr(config, "get_settings", lambda: settings)
    monkeypatch.setattr(security, "get_settings", lambda: settings)
    security.get_conversation_tokens.cache_clear()
    from src import main

    monkeypatch.setattr(main, "get_settings", lambda: settings)
    if report is None:
        report = AsyncMock(spec=QualityReport)
        report.summary.return_value = SUMMARY

    @asynccontextmanager
    async def fake_resources() -> AsyncIterator[AnswerServices]:
        limiter = AsyncMock(spec=RequestLimiter)
        limiter.allow.return_value = True
        yield AnswerServices(
            _rag()[0],
            SubmitRating(AsyncMock(spec=RatingRepository)),
            limiter,
            AsyncMock(),
            GetQualitySummary(report),
        )

    monkeypatch.setattr(main, "answer_services", fake_resources)
    with TestClient(main.create_application()) as client:
        yield client


def test_http_summary_requires_the_configured_key(monkeypatch: MonkeyPatch) -> None:
    with quality_client(monkeypatch, KEY) as client:
        missing = client.get("/quality/summary")
        wrong = client.get("/quality/summary", headers={"X-Quality-Key": "otra"})
        right = client.get("/quality/summary?days=7", headers={"X-Quality-Key": KEY})
    assert (missing.status_code, wrong.status_code) == (401, 401)
    assert right.status_code == 200
    body = right.json()
    assert body["average_stars"] == 4.1
    assert body["distribution"][0] == {"stars": 1, "count": 10}
    assert body["worst"][0]["reason"] == "outdated"
    assert body["unanswered"][0]["question"] == "Bolsa de trabajo"


def test_http_summary_is_hidden_without_a_configured_key(
    monkeypatch: MonkeyPatch,
) -> None:
    with quality_client(monkeypatch, None) as client:
        response = client.get("/quality/summary", headers={"X-Quality-Key": KEY})
    assert response.status_code == 404


@pytest.mark.parametrize("days", [0, 91, "x"])
def test_http_summary_validates_the_period(
    monkeypatch: MonkeyPatch, days: object
) -> None:
    report = AsyncMock(spec=QualityReport)
    with quality_client(monkeypatch, KEY, report) as client:
        response = client.get(
            f"/quality/summary?days={days}", headers={"X-Quality-Key": KEY}
        )
    assert response.status_code == 422
    report.summary.assert_not_awaited()


def test_http_summary_reports_storage_failures_as_503(monkeypatch: MonkeyPatch) -> None:
    report = AsyncMock(spec=QualityReport)
    report.summary.side_effect = QualityUnavailableError()
    with quality_client(monkeypatch, KEY, report) as client:
        response = client.get("/quality/summary", headers={"X-Quality-Key": KEY})
    assert response.status_code == 503


def test_short_access_keys_are_rejected_by_the_settings() -> None:
    with pytest.raises(ValueError):
        config.Settings(
            api_access_secret=SecretStr(TEST_ACCESS_SECRET),
            _env_file=None,  # type: ignore[call-arg]
            anthropic_api_key=SecretStr("test"),
            llm_model="test-model",
            database_url=SecretStr("postgresql+asyncpg://test:test@localhost/test"),
            voyage_api_key=SecretStr("test"),
            quality_access_key=SecretStr("corta"),
        )


@pytest.mark.parametrize("value", ["", "   "])
def test_blank_access_key_in_the_environment_turns_the_panel_off(
    monkeypatch: MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("QUALITY_ACCESS_KEY", value)
    settings = config.Settings(
        api_access_secret=SecretStr(TEST_ACCESS_SECRET),
        _env_file=None,  # type: ignore[call-arg]
        anthropic_api_key=SecretStr("test"),
        llm_model="test-model",
        database_url=SecretStr("postgresql+asyncpg://test:test@localhost/test"),
        voyage_api_key=SecretStr("test"),
    )
    assert settings.quality_access_key is None


def test_access_key_from_the_environment_is_kept(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setenv("QUALITY_ACCESS_KEY", KEY)
    settings = config.Settings(
        api_access_secret=SecretStr(TEST_ACCESS_SECRET),
        _env_file=None,  # type: ignore[call-arg]
        anthropic_api_key=SecretStr("test"),
        llm_model="test-model",
        database_url=SecretStr("postgresql+asyncpg://test:test@localhost/test"),
        voyage_api_key=SecretStr("test"),
    )
    assert settings.quality_access_key is not None
    assert settings.quality_access_key.get_secret_value() == KEY


def test_cors_allows_patch_for_the_rating_reason(monkeypatch: MonkeyPatch) -> None:
    from src import main

    with quality_client(monkeypatch, KEY):
        pass
    settings = main.get_settings()
    monkeypatch.setattr(
        settings, "cors_allow_origins", "https://carabayllo.example", raising=False
    )
    with TestClient(main.create_application()) as client:
        response = client.options(
            "/messages/00000000-0000-0000-0000-000000000001/rating",
            headers={
                "Origin": "https://carabayllo.example",
                "Access-Control-Request-Method": "PATCH",
            },
        )
    assert response.status_code == 200
    assert "PATCH" in response.headers["access-control-allow-methods"]
