"""ORM models.

Phase 1a:  candidates, feedback, parse_jobs
Phase 3:   jobs
Phase 4:   model_versions
"""

import uuid
from datetime import datetime
from typing import Any, Optional

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.sql import func

from app.db.session import Base


class Candidate(Base):
    __tablename__ = "candidates"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    full_name: Mapped[str] = mapped_column(Text, nullable=False)
    email: Mapped[Optional[str]] = mapped_column(Text, unique=True, nullable=True)
    raw_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    skills: Mapped[Optional[list[str]]] = mapped_column(ARRAY(Text), nullable=True)
    total_experience: Mapped[Optional[float]] = mapped_column(Numeric(4, 1), nullable=True)
    seniority_level: Mapped[Optional[int]] = mapped_column(SmallInteger, nullable=True)
    education_level: Mapped[Optional[int]] = mapped_column(SmallInteger, nullable=True)
    education_field: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    source_category: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    embedding_id: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class Feedback(Base):
    __tablename__ = "feedback"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    candidate_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    job_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    recruiter_id: Mapped[int] = mapped_column(BigInteger, nullable=False)
    label: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    features_snapshot: Mapped[Optional[dict[str, Any]]] = mapped_column(JSONB, nullable=True)
    model_version: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    source: Mapped[str] = mapped_column(String(16), nullable=False, default="recruiter")
    consumed_in_train: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    __table_args__ = (
        UniqueConstraint(
            "candidate_id", "job_id", "recruiter_id",
            name="uq_feedback_candidate_job_recruiter",
        ),
        Index("ix_feedback_consumed_created", "consumed_in_train", "created_at"),
    )


class ParseJob(Base):
    __tablename__ = "parse_jobs"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="pending")
    candidate_id: Mapped[Optional[int]] = mapped_column(
        BigInteger, ForeignKey("candidates.id"), nullable=True
    )
    error_detail: Mapped[Optional[dict[str, Any]]] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    title: Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    required_skills: Mapped[Optional[list[str]]] = mapped_column(ARRAY(Text), nullable=True)
    preferred_skills: Mapped[Optional[list[str]]] = mapped_column(ARRAY(Text), nullable=True)
    min_experience: Mapped[Optional[float]] = mapped_column(Numeric(4, 1), nullable=True)
    seniority_level: Mapped[Optional[int]] = mapped_column(SmallInteger, nullable=True)
    education_required: Mapped[Optional[int]] = mapped_column(SmallInteger, nullable=True)
    jd_hash: Mapped[Optional[str]] = mapped_column(String(64), unique=True, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


class ModelVersion(Base):
    """Matches ARCHITECTURE.md section D — version is the natural primary key."""

    __tablename__ = "model_versions"

    version: Mapped[str] = mapped_column(Text, primary_key=True)
    trained_on_count: Mapped[int] = mapped_column(Integer, nullable=False)
    synthetic_ratio: Mapped[float] = mapped_column(Numeric(3, 2), nullable=False)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    weights_path: Mapped[str] = mapped_column(Text, nullable=False)
    is_active: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default="false"
    )
    trained_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    def __repr__(self) -> str:
        return f"<ModelVersion {self.version} active={self.is_active}>"


class JobCache(Base):
    __tablename__ = "job_cache"

    jd_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    top10_result: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    model_version: Mapped[str] = mapped_column(Text, nullable=False)
    cached_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
