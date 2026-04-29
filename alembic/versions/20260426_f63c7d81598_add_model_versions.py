"""add model_versions table

Revision ID: f63c7d81598a
Revises: f63c7d81597f
Create Date: 2026-04-26 20:30:00.000000
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "f63c7d81598a"
down_revision = "f63c7d81597f"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "model_versions",
        sa.Column("version", sa.Text(), primary_key=True, nullable=False),
        sa.Column("trained_on_count", sa.Integer(), nullable=False),
        sa.Column("synthetic_ratio", sa.Numeric(3, 2), nullable=False),
        sa.Column("metrics", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("weights_path", sa.Text(), nullable=False),
        sa.Column(
            "is_active",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
        sa.Column(
            "trained_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
        ),
    )
    # Partial unique index: at most one active version at a time
    op.create_index(
        "uq_model_versions_active",
        "model_versions",
        ["is_active"],
        unique=True,
        postgresql_where=sa.text("is_active = true"),
    )


def downgrade():
    op.drop_index("uq_model_versions_active", table_name="model_versions")
    op.drop_table("model_versions")
