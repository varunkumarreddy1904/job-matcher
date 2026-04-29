"""Initial tables: candidates, feedback, parse_jobs.

Revision ID: 8f3a2d1c9e47
Revises:
Create Date: 2026-04-26

NOTE: FK constraints from feedback and parse_jobs to candidates/jobs are
intentionally omitted here. They are added in later phase migrations when
the referenced tables exist.
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "8f3a2d1c9e47"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "candidates",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("full_name", sa.Text(), nullable=False),
        sa.Column("email", sa.Text(), unique=True, nullable=True),
        sa.Column("raw_text", sa.Text(), nullable=True),
        sa.Column("skills", postgresql.ARRAY(sa.Text()), nullable=True),
        sa.Column("total_experience", sa.Numeric(4, 1), nullable=True),
        sa.Column("seniority_level", sa.SmallInteger(), nullable=True),
        sa.Column("education_level", sa.SmallInteger(), nullable=True),
        sa.Column("education_field", sa.Text(), nullable=True),
        sa.Column("embedding_id", sa.BigInteger(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )

    op.create_table(
        "feedback",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("candidate_id", sa.BigInteger(), nullable=False),
        sa.Column("job_id", sa.BigInteger(), nullable=False),
        sa.Column("recruiter_id", sa.BigInteger(), nullable=False),
        sa.Column("label", sa.SmallInteger(), nullable=False),
        sa.Column("features_snapshot", postgresql.JSONB(), nullable=True),
        sa.Column("model_version", sa.Text(), nullable=True),
        sa.Column(
            "source",
            sa.String(16),
            nullable=False,
            server_default="recruiter",
        ),
        sa.Column(
            "consumed_in_train",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )
    op.create_unique_constraint(
        "uq_feedback_candidate_job_recruiter",
        "feedback",
        ["candidate_id", "job_id", "recruiter_id"],
    )
    op.create_index(
        "ix_feedback_consumed_created",
        "feedback",
        ["consumed_in_train", "created_at"],
    )

    op.create_table(
        "parse_jobs",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            primary_key=True,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column(
            "status",
            sa.String(16),
            nullable=False,
            server_default="pending",
        ),
        sa.Column("candidate_id", sa.BigInteger(), nullable=True),
        sa.Column("error_detail", postgresql.JSONB(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )


def downgrade() -> None:
    op.drop_table("parse_jobs")
    op.drop_index("ix_feedback_consumed_created", table_name="feedback")
    op.drop_constraint("uq_feedback_candidate_job_recruiter", "feedback")
    op.drop_table("feedback")
    op.drop_table("candidates")
