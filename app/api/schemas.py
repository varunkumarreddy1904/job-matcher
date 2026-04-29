from typing import Any, Optional
import re
import uuid
from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field, field_validator


# --- Health ---

class HealthResponse(BaseModel):
    status: str = Field(..., example="ok")


class ReadyResponse(BaseModel):
    status: str = Field(..., example="ready")
    checks: dict[str, bool] = Field(
        ...,
        example={
            "database": True,
            "faiss": True,
            "embedding_model": True,
            "xgboost_model": True,
        },
    )


# --- Errors ---

class ErrorResponse(BaseModel):
    error_code: str = Field(..., example="parse_error")
    message: str = Field(..., example="Failed to extract text from the uploaded file.")
    request_id: str = Field(..., example="3fa85f64-5717-4562-b3fc-2c963f66afa6")
    details: dict[str, Any] = Field(default={}, example={"filename": "resume.pdf"})


# --- Parse Jobs (Phase 6) ---

class ParseJobResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    id: uuid.UUID = Field(..., example="3fa85f64-5717-4562-b3fc-2c963f66afa6")
    status: str = Field(..., example="done")
    candidate_id: Optional[int] = Field(default=None, example=42)
    error_detail: Optional[dict[str, Any]] = None
    created_at: datetime
    status_url: Optional[str] = Field(
        default=None,
        example="http://127.0.0.1:8000/candidates/jobs/3fa85f64-5717-4562-b3fc-2c963f66afa6",
    )


# --- Feedback ---

class FeedbackCreate(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    candidate_id: int = Field(..., example=42)
    job_id: int = Field(..., example=7)
    recruiter_id: int = Field(..., example=1)
    label: int = Field(..., example=1, description="1 = strong match, 0 = reject")
    features_snapshot: Optional[dict[str, Any]] = None
    model_version: Optional[str] = Field(default=None, example="v1_20260427_111046")
    source: str = Field(default="recruiter", example="recruiter")


class FeedbackResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    id: int = Field(..., example=101)
    candidate_id: int = Field(..., example=42)
    job_id: int = Field(..., example=7)
    recruiter_id: int = Field(..., example=1)
    label: int = Field(..., example=1)
    source: str = Field(..., example="recruiter")
    current_model_version: Optional[str] = Field(default=None, example="v1_20260427_111046")
    unconsumed_recruiter_count: int = Field(default=0, example=23)


# --- Matching ---

class MatchRequest(BaseModel):
    description: str = Field(
        ...,
        min_length=1,
        max_length=50000,
        example=(
            "We are hiring a Senior Python Engineer with 5+ years of experience in "
            "FastAPI, PostgreSQL, and machine learning pipelines. "
            "The ideal candidate holds a BS in Computer Science and has hands-on "
            "experience with FAISS, XGBoost, and cloud-native architectures. "
            "Remote-friendly. Competitive salary."
        ),
    )


class ParsedJob(BaseModel):
    title: str = Field(..., example="Senior Python Engineer")
    required_skills: list[str] = Field(default=[], example=["python", "fastapi", "postgresql"])
    preferred_skills: list[str] = Field(default=[], example=["faiss", "xgboost", "docker"])
    min_experience: Optional[float] = Field(default=None, example=5.0)
    seniority_level: Optional[int] = Field(default=None, example=4)
    education_required: Optional[int] = Field(default=None, example=3)


class CandidateMatch(BaseModel):
    """A single scored candidate returned by the matching pipeline."""

    candidate_id: int = Field(..., example=42)
    full_name: Optional[str] = Field(default=None, example="Jane Smith")
    score: float = Field(..., ge=0.0, le=1.0, example=0.82)
    features: dict[str, float] = Field(
        ...,
        example={
            "skill_overlap": 0.857,
            "experience_gap": 0.0,
            "seniority_alignment": 1.0,
            "education_level_diff": 0.0,
            "education_field_match": 1.0,
            "semantic_similarity": 0.91,
        },
    )
    reason: Optional[str] = Field(default=None, example="below_confidence_threshold")


class MatchResponse(BaseModel):
    """
    Two-list match response (Pivot 2: per-model confidence thresholding).

    BREAKING CHANGE: old single results list replaced by high_confidence_matches
    (score >= threshold) and low_confidence_matches (best-of-rejected, score < threshold).
    """

    model_config = ConfigDict(protected_namespaces=())

    high_confidence_matches: list[CandidateMatch] = []
    low_confidence_matches: list[CandidateMatch] = []
    model_version: Optional[str] = Field(default=None, example="v1_20260427_111046")
    threshold_used: float = Field(default=0.5, example=0.62)
    total_candidates_evaluated: int = Field(default=0, example=47)
    cached: bool = Field(default=False, example=False)


# --- Candidates (Phase 2) ---

class ParsedResume(BaseModel):
    full_text: str
    skills: list[str] = Field(default=[], example=["python", "fastapi", "postgresql", "xgboost"])
    total_experience_years: float = Field(ge=0.0, example=5.5)
    education_level: int = Field(ge=0, le=4, example=3)
    education_field: Optional[str] = Field(default=None, example="Computer Science")
    full_name: str = Field(..., example="Jane Smith")
    email: Optional[str] = Field(default=None, example="jane.smith@example.com")

    @field_validator("email")
    @classmethod
    def validate_email(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and not re.match(r"[^@]+@[^@]+\.[^@]+", v):
            raise ValueError("Invalid email format")
        return v


class CandidateCreate(BaseModel):
    full_name: str = Field(..., example="Jane Smith")
    email: Optional[str] = Field(default=None, example="jane.smith@example.com")
    skills: list[str] = Field(default=[], example=["python", "fastapi", "sql"])
    total_experience: Optional[float] = Field(default=None, example=5.5)
    education_level: Optional[int] = Field(default=None, example=3)
    education_field: Optional[str] = Field(default=None, example="Computer Science")
    raw_text: Optional[str] = None
    source_category: Optional[str] = Field(default=None, example="INFORMATION-TECHNOLOGY")


class CandidateResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int = Field(..., example=42)
    full_name: str = Field(..., example="Jane Smith")
    email: Optional[str] = Field(default=None, example="jane.smith@example.com")
    skills: Optional[list[str]] = Field(default=None, example=["python", "fastapi", "postgresql"])
    total_experience: Optional[float] = Field(default=None, example=5.5)
    seniority_level: Optional[int] = Field(default=None, example=4)
    education_level: Optional[int] = Field(default=None, example=3)
    education_field: Optional[str] = Field(default=None, example="Computer Science")
    source_category: Optional[str] = Field(default=None, example="INFORMATION-TECHNOLOGY")
