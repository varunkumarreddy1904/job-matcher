from fastapi import APIRouter, UploadFile, File, Depends, HTTPException, BackgroundTasks, Request
from sqlalchemy.ext.asyncio import AsyncSession
import uuid
import logging

from app.api.dependencies import get_db
from app.api.schemas import CandidateResponse, ParseJobResponse, ErrorResponse
from app.db.repositories.candidates import CandidatesRepository
from app.db.repositories.parse_jobs import ParseJobsRepository
from app.engine.ingestion import process_resume_upload
from app.core.logging import request_id_var

router = APIRouter(prefix="/candidates", tags=["candidates"])
logger = logging.getLogger(__name__)

ALLOWED_MIMES = {
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
}
MAX_FILE_SIZE = 10 * 1024 * 1024 # 10MB

@router.post(
    "/upload",
    status_code=202,
    response_model=ParseJobResponse,
    summary="Upload a resume (PDF or DOCX)",
    description=(
        "Accepts a single PDF or DOCX file (max 10 MB). "
        "Creates a parse job and returns `202` with `{id, status_url}` immediately, "
        "then processes the file asynchronously in the background. "
        "Poll `GET /candidates/jobs/{parse_job_id}` until `status` is `done` or a failure code."
    ),
    responses={
        413: {"description": "File exceeds the 10 MB size limit"},
        415: {"description": "Unsupported file type — only PDF and DOCX are accepted"},
    },
)
async def upload_candidate(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db)
):
    if file.content_type not in ALLOWED_MIMES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type. Allowed: {', '.join(ALLOWED_MIMES)}"
        )

    file_bytes = await file.read()
    if len(file_bytes) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="File too large (max 10MB)")

    # 1. Create parse_job entry
    repo = ParseJobsRepository(db)
    job = await repo.create()
    await db.commit() # Commit to ensure ID is visible to background worker

    # 2. Get current request_id to pass into background task
    request_id = request_id_var.get()

    # 3. Dispatch background task
    background_tasks.add_task(
        process_resume_upload,
        job.id,
        file_bytes,
        file.content_type,
        request_id,
        request.app.state.ingestion_semaphore
    )

    status_url = str(request.url_for("get_parse_job", job_id=job.id))

    return ParseJobResponse(
        id=job.id,
        status=job.status,
        created_at=job.created_at,
        status_url=status_url
    )

@router.post(
    "/upload-bulk",
    status_code=202,
    response_model=list[ParseJobResponse],
    summary="Bulk upload up to 10 resumes",
    description=(
        "Accepts up to 10 PDF or DOCX files in a single request. "
        "Each file is processed independently in the background — the server-side "
        "concurrency throttle (`MAX_CONCURRENT_INGESTIONS`) limits simultaneous parse jobs. "
        "Returns a list of parse job objects; poll each `status_url` individually."
    ),
    responses={
        400: {"description": "More than 10 files submitted in one request"},
        413: {"description": "One or more files exceed the 10 MB limit"},
        415: {"description": "One or more files have an unsupported MIME type"},
    },
)
async def upload_candidates_bulk(
    request: Request,
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(...),
    db: AsyncSession = Depends(get_db)
):
    """
    Upload multiple resumes at once. Each resume is processed asynchronously
    in the background. The server-side concurrency throttle (MAX_CONCURRENT_INGESTIONS)
    automatically ensures that only a limited number are processed at the same time.
    """
    if len(files) > 10:
        raise HTTPException(status_code=400, detail="Max 10 files allowed in bulk upload")

    responses = []
    repo = ParseJobsRepository(db)
    request_id = request_id_var.get()

    for file in files:
        if file.content_type not in ALLOWED_MIMES:
            # We skip invalid files in bulk but log it, or we could fail the whole batch
            # For robustness, let's just mark it as failed immediately in the response if we wanted,
            # but here we'll just fail the whole request for simplicity/consistency.
            raise HTTPException(
                status_code=415,
                detail=f"File {file.filename} has unsupported type. Allowed: {', '.join(ALLOWED_MIMES)}"
            )

        file_bytes = await file.read()
        if len(file_bytes) > MAX_FILE_SIZE:
            raise HTTPException(status_code=413, detail=f"File {file.filename} too large")

        # Create job entry
        job = await repo.create()
        await db.commit()

        # Dispatch task
        background_tasks.add_task(
            process_resume_upload,
            job.id,
            file_bytes,
            file.content_type,
            request_id,
            request.app.state.ingestion_semaphore
        )

        status_url = str(request.url_for("get_parse_job", job_id=job.id))
        responses.append(ParseJobResponse(
            id=job.id,
            status=job.status,
            created_at=job.created_at,
            status_url=status_url
        ))

    return responses

@router.get(
    "/jobs/{job_id}",
    response_model=ParseJobResponse,
    summary="Poll parse job status",
    description=(
        "Returns the current status of a resume parse job. "
        "Possible status values: `pending`, `done`, `parse_failed`, `validation_failed`. "
        "When `status` is `done`, `candidate_id` is populated. "
        "On failure, `error_detail` contains a structured error object with `error_code` and `message`."
    ),
    responses={404: {"description": "Parse job not found"}},
)
async def get_parse_job(
    job_id: uuid.UUID,
    request: Request,
    db: AsyncSession = Depends(get_db)
):
    repo = ParseJobsRepository(db)
    job = await repo.get_by_id(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Parse job not found")

    status_url = str(request.url_for("get_parse_job", job_id=job.id))

    return ParseJobResponse(
        id=job.id,
        status=job.status,
        candidate_id=job.candidate_id,
        error_detail=job.error_detail,
        created_at=job.created_at,
        status_url=status_url
    )

@router.get(
    "/{candidate_id}",
    response_model=CandidateResponse,
    summary="Get candidate profile",
    description=(
        "Returns the full parsed profile for a candidate, including extracted skills, "
        "total experience (years), seniority level, education level, and education field."
    ),
    responses={404: {"description": "Candidate not found"}},
)
async def get_candidate(candidate_id: int, db: AsyncSession = Depends(get_db)):
    repo = CandidatesRepository(db)
    candidate = await repo.get_by_id(candidate_id)
    if not candidate:
        raise HTTPException(status_code=404, detail="Candidate not found")
    return CandidateResponse.model_validate(candidate)
