"""Feedback repository: DB operations for the feedback table."""

from typing import Any

from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Feedback


async def bulk_insert_feedback(db: AsyncSession, rows: list[dict[str, Any]]) -> int:
    """Bulk-insert feedback rows; returns count inserted. Skips duplicates silently."""
    if not rows:
        return 0
    stmt = pg_insert(Feedback).on_conflict_do_nothing()
    await db.execute(stmt, rows)
    await db.commit()
    return len(rows)


async def insert_feedback(db: AsyncSession, feedback_data: dict[str, Any]) -> int:
    """Insert a single feedback row; return its generated id."""
    row = Feedback(**feedback_data)
    db.add(row)
    await db.commit()
    await db.refresh(row)
    return row.id


async def get_all_feedback_for_training(db: AsyncSession) -> list[dict[str, Any]]:
    """Return all feedback rows as dicts for training."""
    result = await db.execute(select(Feedback))
    rows = result.scalars().all()
    return [
        {
            "id": r.id,
            "candidate_id": r.candidate_id,
            "job_id": r.job_id,
            "label": r.label,
            "features_snapshot": r.features_snapshot,
            "source": r.source,
            "consumed_in_train": r.consumed_in_train,
        }
        for r in rows
    ]


async def count_unconsumed_recruiter(db: AsyncSession) -> int:
    """COUNT rows WHERE consumed_in_train=FALSE AND source='recruiter'."""
    result = await db.execute(
        select(Feedback).where(
            Feedback.consumed_in_train == False,  # noqa: E712
            Feedback.source == "recruiter",
        )
    )
    return len(result.scalars().all())


async def mark_consumed(db: AsyncSession, feedback_ids: list[int]) -> None:
    """Set consumed_in_train=TRUE for the given ids."""
    if not feedback_ids:
        return
    await db.execute(
        update(Feedback)
        .where(Feedback.id.in_(feedback_ids))
        .values(consumed_in_train=True)
    )
    await db.commit()
