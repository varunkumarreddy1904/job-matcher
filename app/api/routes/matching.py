from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_db
from app.api.schemas import MatchRequest, MatchResponse
from app.db.models import Job
from app.db.repositories.jobs import JobsRepository
from app.engine.parser import parse_job_description
from app.engine.pipeline import MatchingPipeline
from app.utils.hashing import hash_job_description

router = APIRouter(tags=["matching"])

_MATCH_DESCRIPTION = """
Match a job description against the candidate corpus.

**Response shape (Pivot 2 — breaking change from Phase 3):**

The old single `results` list has been replaced by two ranked lists:

- `high_confidence_matches` — candidates whose XGBoost probability is **≥ the
  per-model confidence threshold** tuned at training time.  Up to 10 entries,
  sorted by score descending.
- `low_confidence_matches` — candidates that scored below the threshold but are
  the **best of the rejected** pool (up to 10).  Each entry has
  `reason="below_confidence_threshold"`.

`threshold_used` reflects the per-model-version value stored in
`model_versions.metrics.confidence_threshold` (falls back to
`settings.match_confidence_threshold` for legacy models).

`total_candidates_evaluated` is always ≤ 50 (the FAISS recall pool size).

Repeated calls with the same job description are served from cache (`cached: true`).
Cache TTL is controlled by `CACHE_TTL_SECONDS` (default 3600 s).
"""


@router.post(
    "/match",
    response_model=MatchResponse,
    summary="Match a JD against the candidate corpus",
    description=_MATCH_DESCRIPTION,
    responses={
        422: {"description": "Description exceeds 50 KB or fails validation"},
        503: {"description": "XGBoost model or FAISS index not yet loaded — run bootstrap first"},
    },
)
async def match(request: MatchRequest, db: AsyncSession = Depends(get_db)) -> MatchResponse:
    if len(request.description.encode("utf-8")) > 50_000:
        raise HTTPException(status_code=422, detail="Description exceeds 50 KB limit")

    jd_hash = hash_job_description(request.description)
    jobs_repo = JobsRepository(db)

    existing_job = await jobs_repo.get_by_jd_hash(jd_hash)
    if not existing_job:
        parsed_job = parse_job_description(request.description)
        new_job = Job(
            title=parsed_job.title,
            description=request.description,
            required_skills=parsed_job.required_skills,
            preferred_skills=parsed_job.preferred_skills,
            min_experience=parsed_job.min_experience,
            seniority_level=parsed_job.seniority_level,
            education_required=parsed_job.education_required,
            jd_hash=jd_hash,
        )
        await jobs_repo.create(new_job)

    pipeline = MatchingPipeline(db)
    return await pipeline.match(request.description, top_k=10)
