"""add rating reason, comment and answer outcome

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-02 09:00:00.000000

"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "0005"
down_revision: str | Sequence[str] | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

RATING_REASONS = ("incorrect", "outdated", "unanswered", "confusing", "missing_source")
ANSWER_OUTCOMES = ("answered", "no_information", "out_of_scope", "conversational")


def _values(values: tuple[str, ...]) -> str:
    return ", ".join(f"'{value}'" for value in values)


def upgrade() -> None:
    # Las calificaciones existentes quedan sin motivo y las respuestas anteriores
    # sin desenlace (NULL): no se infieren a partir del texto.
    op.add_column("ratings", sa.Column("reason", sa.Text(), nullable=True))
    op.add_column("ratings", sa.Column("comment", sa.Text(), nullable=True))
    op.add_column(
        "ratings",
        sa.Column("feedback_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_check_constraint(
        op.f("ck_ratings_reason_known"),
        "ratings",
        f"reason IS NULL OR reason IN ({_values(RATING_REASONS)})",
    )
    op.create_check_constraint(
        op.f("ck_ratings_comment_length"),
        "ratings",
        "comment IS NULL OR char_length(comment) BETWEEN 1 AND 500",
    )
    op.create_check_constraint(
        op.f("ck_ratings_comment_needs_reason"),
        "ratings",
        "comment IS NULL OR reason IS NOT NULL",
    )
    op.create_index("ix_ratings_created_at", "ratings", ["created_at"])

    op.add_column("messages", sa.Column("outcome", sa.Text(), nullable=True))
    op.create_check_constraint(
        op.f("ck_messages_outcome_known"),
        "messages",
        "outcome IS NULL OR (role = 'assistant' AND outcome IN "
        f"({_values(ANSWER_OUTCOMES)}))",
    )
    op.create_index("ix_messages_created_at", "messages", ["created_at"])


def downgrade() -> None:
    op.drop_index("ix_messages_created_at", table_name="messages")
    op.drop_constraint(op.f("ck_messages_outcome_known"), "messages", type_="check")
    op.drop_column("messages", "outcome")

    op.drop_index("ix_ratings_created_at", table_name="ratings")
    op.drop_constraint(
        op.f("ck_ratings_comment_needs_reason"), "ratings", type_="check"
    )
    op.drop_constraint(op.f("ck_ratings_comment_length"), "ratings", type_="check")
    op.drop_constraint(op.f("ck_ratings_reason_known"), "ratings", type_="check")
    op.drop_column("ratings", "feedback_at")
    op.drop_column("ratings", "comment")
    op.drop_column("ratings", "reason")
