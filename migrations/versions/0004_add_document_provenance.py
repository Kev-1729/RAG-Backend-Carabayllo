"""add provenance columns to documents

Revision ID: 0004
Revises: 0003
Create Date: 2026-11-30 09:00:00.000000

"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "0004"
down_revision: str | Sequence[str] | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

VALIDITY_STATUSES = ("vigente", "no_verificado", "desplazada", "derogada")


def upgrade() -> None:
    # Todas las columnas admiten NULL: los documentos ya ingeridos no tienen
    # procedencia registrada y la ingesta la completa desde un manifiesto.
    op.add_column("documents", sa.Column("source_url", sa.Text(), nullable=True))
    op.add_column("documents", sa.Column("issuing_entity", sa.Text(), nullable=True))
    op.add_column("documents", sa.Column("norm_type", sa.Text(), nullable=True))
    op.add_column("documents", sa.Column("norm_number", sa.Text(), nullable=True))
    op.add_column("documents", sa.Column("published_at", sa.Date(), nullable=True))
    op.add_column("documents", sa.Column("retrieved_at", sa.Date(), nullable=True))
    op.add_column(
        "documents", sa.Column("validity_status", sa.Text(), nullable=True)
    )
    op.add_column("documents", sa.Column("treatment", sa.Text(), nullable=True))
    op.add_column(
        "documents", sa.Column("original_sha256", sa.CHAR(length=64), nullable=True)
    )
    allowed = ", ".join(f"'{value}'" for value in VALIDITY_STATUSES)
    op.create_check_constraint(
        op.f("ck_documents_validity_status_known"),
        "documents",
        f"validity_status IN ({allowed})",
    )


def downgrade() -> None:
    op.drop_constraint(
        op.f("ck_documents_validity_status_known"), "documents", type_="check"
    )
    op.drop_column("documents", "original_sha256")
    op.drop_column("documents", "treatment")
    op.drop_column("documents", "validity_status")
    op.drop_column("documents", "retrieved_at")
    op.drop_column("documents", "published_at")
    op.drop_column("documents", "norm_number")
    op.drop_column("documents", "norm_type")
    op.drop_column("documents", "issuing_entity")
    op.drop_column("documents", "source_url")
