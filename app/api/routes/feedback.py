import logging
import numpy as np

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_db
from app.api.schemas import FeedbackCreate, FeedbackResponse
from app.db.models import Feedback, Candidate, Job
from app.db.repositories.feedback import count_unconsumed_recruiter, insert_feedback
from app.db.repositories.candidates import CandidatesRepository
from app.db.repositories.jobs import JobsRepository
from app.engine.features import build_feature_vector, FEATURE_NAMES
from app.ml.registry import ModelRegistry
from app.config import settings
from app.engine.embeddings import EmbeddingService

router = APIRouter(prefix="/feedback", tags=["feedback"])
logger = logging.getLogger(__name__)


@router.post(
    "",
    status_code=201,
    response_model=FeedbackResponse,
    summary="Submit recruiter feedback",
    description=(
        "Records a recruiter's binary label (`1` = strong match, `0` = reject) for a "
        "candidate/job pair. If `features_snapshot` is omitted, features are computed "
        "automatically from the stored candidate and job data. "
        "Once `RETRAIN_THRESHOLD_N` unconsumed recruiter labels accumulate, the "
        "background worker triggers an automatic model retrain — the response includes "
        "`unconsumed_recruiter_count` so callers can track progress toward that threshold."
    ),
    responses={
        404: {"description": "Candidate or job ID not found"},
        422: {"description": "label must be 0 or 1"},
    },
)
async def create_feedback(
    payload: FeedbackCreate,
    db: AsyncSession = Depends(get_db),
) -> FeedbackResponse:
    if payload.label not in (0, 1):
        raise HTTPException(status_code=422, detail="label must be 0 or 1")

    # 1. Validate candidate and job exist
    cand_repo = CandidatesRepository(db)
    job_repo = JobsRepository(db)

    candidate = await cand_repo.get_by_id(payload.candidate_id)
    if not candidate:
        raise HTTPException(status_code=404, detail=f"Candidate {payload.candidate_id} not found")

    job = await job_repo.get_by_id(payload.job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {payload.job_id} not found")

    # 2. Get active model version
    registry = ModelRegistry(settings.model_registry_path)
    try:
        active_version = registry.get_active_version()
    except FileNotFoundError:
        active_version = "v1-stub"

    # 3. Compute features if missing
    features = payload.features_snapshot
    if not features:
        logger.info("Computing features for feedback (snapshot missing)")
        # Compute semantic similarity as well
        emb_service = EmbeddingService()
        cand_emb = emb_service.embed(candidate.raw_text or "")
        job_emb = emb_service.embed(job.description)
        semantic_sim = float(np.dot(cand_emb, job_emb))

        # Convert candidate/job models to dicts for build_feature_vector
        c_dict = {
            "skills": candidate.skills,
            "total_experience": candidate.total_experience,
            "seniority_level": candidate.seniority_level,
            "education_level": candidate.education_level,
        }
        j_dict = {
            "required_skills": job.required_skills,
            "preferred_skills": job.preferred_skills,
            "min_experience": job.min_experience,
            "seniority_level": job.seniority_level,
            "education_required": job.education_required,
        }
        vec = build_feature_vector(c_dict, j_dict, semantic_sim)
        features = dict(zip(FEATURE_NAMES, vec.tolist()))

    # 4. Insert feedback
    feedback_data = {
        "candidate_id": payload.candidate_id,
        "job_id": payload.job_id,
        "recruiter_id": payload.recruiter_id,
        "label": payload.label,
        "features_snapshot": features,
        "model_version": payload.model_version or active_version,
        "source": payload.source,
        "consumed_in_train": False,
    }

    feedback_id = await insert_feedback(db, feedback_data)
    unconsumed_count = await count_unconsumed_recruiter(db)

    return FeedbackResponse(
        id=feedback_id,
        candidate_id=payload.candidate_id,
        job_id=payload.job_id,
        recruiter_id=payload.recruiter_id,
        label=payload.label,
        source=payload.source,
        current_model_version=active_version,
        unconsumed_recruiter_count=unconsumed_count
    )
