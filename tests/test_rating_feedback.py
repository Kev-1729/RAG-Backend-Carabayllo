from typing import Any, cast
from unittest.mock import AsyncMock, Mock
from uuid import UUID

import pytest
from pytest import MonkeyPatch
from sqlalchemy.dialects import postgresql

from src.application.answer.submit_rating import SubmitRating
from src.domain.exceptions import (
    InvalidRatingError,
    MessageNotFoundError,
    RatingNotFoundError,
    RatingUnavailableError,
)
from src.domain.ports import RatingRepository
from src.infrastructure.db.rating_repository import SqlAlchemyRatingRepository
from tests.test_query_endpoint import _client, _rag

MESSAGE = UUID(int=7)
CONVERSATION = UUID(int=1)


def rating_repository(role: str | None = "assistant", saved: bool = True) -> AsyncMock:
    repository = AsyncMock(spec=RatingRepository)
    repository.message_role.return_value = role
    repository.save_feedback.return_value = saved
    return repository


async def test_feedback_is_saved_with_a_trimmed_comment() -> None:
    repository = rating_repository()
    comment = await SubmitRating(repository).add_feedback(
        MESSAGE, "outdated", "  El monto cambió  ", conversation_id=CONVERSATION
    )
    assert comment == "El monto cambió"
    repository.message_role.assert_awaited_once_with(
        MESSAGE, conversation_id=CONVERSATION
    )
    repository.save_feedback.assert_awaited_once_with(
        MESSAGE, "outdated", "El monto cambió"
    )


@pytest.mark.parametrize("comment", [None, "", "   "])
async def test_blank_comment_is_stored_as_null(comment: str | None) -> None:
    repository = rating_repository()
    assert (
        await SubmitRating(repository).add_feedback(MESSAGE, "confusing", comment)
        is None
    )
    repository.save_feedback.assert_awaited_once_with(MESSAGE, "confusing", None)


@pytest.mark.parametrize(
    ("reason", "comment"), [("otro", None), ("incorrect", "a" * 501)]
)
async def test_invalid_feedback_is_rejected_before_storage(
    reason: str, comment: str | None
) -> None:
    repository = rating_repository()
    with pytest.raises(InvalidRatingError):
        await SubmitRating(repository).add_feedback(MESSAGE, cast(Any, reason), comment)
    repository.message_role.assert_not_awaited()
    repository.save_feedback.assert_not_awaited()


@pytest.mark.parametrize(
    ("role", "saved", "error"),
    [
        (None, True, MessageNotFoundError),
        ("user", True, InvalidRatingError),
        ("assistant", False, RatingNotFoundError),
    ],
)
async def test_feedback_needs_a_rated_answer(
    role: str | None, saved: bool, error: type[Exception]
) -> None:
    with pytest.raises(error):
        await SubmitRating(rating_repository(role, saved)).add_feedback(
            MESSAGE, "unanswered"
        )


def sql_repository() -> tuple[SqlAlchemyRatingRepository, AsyncMock]:
    session = AsyncMock()
    session.__aenter__.return_value = session
    session.begin = Mock(return_value=AsyncMock())
    return SqlAlchemyRatingRepository(Mock(return_value=session)), session


@pytest.mark.parametrize(("returned", "saved"), [(MESSAGE, True), (None, False)])
async def test_repository_updates_only_the_existing_rating(
    returned: UUID | None, saved: bool
) -> None:
    repo, session = sql_repository()
    session.scalar.return_value = returned
    assert await repo.save_feedback(MESSAGE, "incorrect", "x") is saved
    statement = session.scalar.await_args.args[0].compile(dialect=postgresql.dialect())
    sql = str(statement)
    assert sql.startswith("UPDATE ratings SET")
    assert "WHERE ratings.message_id =" in sql
    assert "INSERT" not in sql
    assert {"reason": "incorrect", "comment": "x"}.items() <= statement.params.items()


async def test_repository_translates_connection_errors() -> None:
    repo, session = sql_repository()
    session.scalar.side_effect = ConnectionRefusedError()
    with pytest.raises(RatingUnavailableError):
        await repo.save_feedback(MESSAGE, "incorrect", None)


def test_http_patch_adds_the_reason_to_the_rating(monkeypatch: MonkeyPatch) -> None:
    conversation, _, _, _, _ = _rag()
    repository = rating_repository()
    with _client(monkeypatch, conversation, SubmitRating(repository)) as client:
        response = client.patch(
            f"/messages/{MESSAGE}/rating",
            json={"reason": "missing_source", "comment": " Sin fuente "},
        )
    assert response.status_code == 200
    assert response.json() == {
        "message_id": str(MESSAGE),
        "reason": "missing_source",
        "comment": "Sin fuente",
    }
    repository.message_role.assert_awaited_once_with(
        MESSAGE, conversation_id=CONVERSATION
    )


@pytest.mark.parametrize(
    "body",
    [
        {"reason": "otro"},
        {"reason": "confusing", "comment": "a" * 501},
        {"comment": "sin motivo"},
    ],
)
def test_http_patch_validates_the_body(
    monkeypatch: MonkeyPatch, body: dict[str, object]
) -> None:
    conversation, _, _, _, _ = _rag()
    repository = rating_repository()
    with _client(monkeypatch, conversation, SubmitRating(repository)) as client:
        assert client.patch(f"/messages/{MESSAGE}/rating", json=body).status_code == 422
    repository.save_feedback.assert_not_awaited()


@pytest.mark.parametrize(
    "escaped", [r"falta\u0000", r"falta\u001b[0m", r"falta \ud83d", r"falta \udc00"]
)
def test_http_patch_rejects_unstorable_characters_in_the_comment(
    monkeypatch: MonkeyPatch, escaped: str
) -> None:
    conversation, _, _, _, _ = _rag()
    repository = rating_repository()
    with _client(monkeypatch, conversation, SubmitRating(repository)) as client:
        response = client.patch(
            f"/messages/{MESSAGE}/rating",
            content=f'{{"reason": "missing_source", "comment": "{escaped}"}}'.encode(),
            headers={"Content-Type": "application/json"},
        )
    assert response.status_code == 422
    repository.message_role.assert_not_awaited()
    repository.save_feedback.assert_not_awaited()


def test_http_patch_keeps_line_breaks_in_the_comment(
    monkeypatch: MonkeyPatch,
) -> None:
    conversation, _, _, _, _ = _rag()
    repository = rating_repository()
    with _client(monkeypatch, conversation, SubmitRating(repository)) as client:
        response = client.patch(
            f"/messages/{MESSAGE}/rating",
            json={
                "reason": "missing_source",
                "comment": "Primera línea\nSegunda\tcolumna",
            },
        )
    assert response.status_code == 200
    assert response.json()["comment"] == "Primera línea\nSegunda\tcolumna"


def test_http_patch_without_rating_returns_404(monkeypatch: MonkeyPatch) -> None:
    conversation, _, _, _, _ = _rag()
    repository = rating_repository(saved=False)
    with _client(monkeypatch, conversation, SubmitRating(repository)) as client:
        response = client.patch(
            f"/messages/{MESSAGE}/rating", json={"reason": "confusing"}
        )
    assert response.status_code == 404
    assert response.json() == {"detail": "Primero califica la respuesta con estrellas."}


def test_http_patch_requires_the_conversation_token(monkeypatch: MonkeyPatch) -> None:
    conversation, _, _, _, _ = _rag()
    repository = rating_repository()
    with _client(monkeypatch, conversation, SubmitRating(repository)) as client:
        response = client.patch(
            f"/messages/{MESSAGE}/rating",
            json={"reason": "confusing"},
            headers={"X-Conversation-Token": "invalido"},
        )
    assert response.status_code == 403
    repository.save_feedback.assert_not_awaited()
