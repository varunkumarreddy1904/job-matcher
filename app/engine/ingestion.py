import logging
import uuid
import asyncio
from typing import Optional
from pydantic import ValidationError as PydanticValidationError

from app.db.session import async_session_maker
from app.db.repositories.candidates import CandidatesRepository
from app.db.repositories.parse_jobs import ParseJobsRepository
from app.engine.parser import parse_pdf, parse_docx
from app.engine.embeddings import EmbeddingService
from app.engine.retrieval import faiss_manager
from app.api.schemas import CandidateCreate, ParsedResume
from app.core.exceptions import ParseError
from app.core.logging import request_id_var

logger = logging.getLogger(__name__)

async def process_resume_upload(
    job_id: uuid.UUID,
    file_bytes: bytes,
    content_type: str,
    request_id: str,
    semaphore: asyncio.Semaphore
) -> None:
    """
    Background task to parse, validate, embed, and persist a resume.
    
    Single global semaphore — every resume ingestion acquires this, regardless of 
    upload source. This is the system's batch-processing throttle.
    """
    # 1. Bind request_id to this task's context
    request_id_var.set(request_id)
    logger.info("Starting background resume processing for job_id=%s", job_id)

    async with semaphore:
        # Track in-flight counter manually for logs
        # Note: semaphore._value is available in asyncio.Semaphore but not officially documented for logic.
        # We use it only for logging as requested.
        in_flight = getattr(semaphore, "_value", "?")
        logger.debug("[%s] Semaphore acquired. Current available: %s", request_id, in_flight)

        async with async_session_maker() as db:
            repo = CandidatesRepository(db)
            parse_repo = ParseJobsRepository(db)
            
            try:
                # 2. Parse by MIME - offload to thread
                try:
                    if content_type == "application/pdf":
                        parsed_resume = await asyncio.to_thread(parse_pdf, file_bytes)
                    elif content_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
                        parsed_resume = await asyncio.to_thread(parse_docx, file_bytes)
                    else:
                        # Should be caught at boundary, but safety first
                        raise ParseError(f"Unsupported content type: {content_type}")
                except ParseError as pe:
                    logger.warning("Parse failed for job_id=%s: %s", job_id, pe.message)
                    await parse_repo.update_status(
                        job_id, 
                        "parse_failed", 
                        error_detail={"error_code": "parse_error", "message": pe.message, "details": pe.details or {}}
                    )
                    return
                except Exception as e:
                    logger.error("Unexpected error during parsing for job_id=%s", job_id, exc_info=True)
                    await parse_repo.update_status(
                        job_id, 
                        "parse_failed", 
                        error_detail={"error_code": "internal_error", "message": str(e), "request_id": request_id}
                    )
                    return

                # 4. Embed - offload to thread
                try:
                    embedding_service = EmbeddingService()
                    vector = await asyncio.to_thread(embedding_service.embed, parsed_resume.full_text)
                except Exception as e:
                    logger.error("Embedding failed for job_id=%s", job_id, exc_info=True)
                    await parse_repo.update_status(
                        job_id, 
                        "parse_failed", 
                        error_detail={"error_code": "embedding_error", "message": str(e)}
                    )
                    return

                # 5. Persist
                candidate_create = CandidateCreate(
                    full_name=parsed_resume.full_name,
                    email=parsed_resume.email,
                    skills=parsed_resume.skills,
                    total_experience=parsed_resume.total_experience_years,
                    education_level=parsed_resume.education_level,
                    education_field=parsed_resume.education_field,
                    raw_text=parsed_resume.full_text
                )
                
                candidate = await repo.create(candidate_create)
                await db.commit() # Repository create uses flush, so we commit here.
                await db.refresh(candidate)

                # 6. FAISS
                faiss_manager.add(candidate.id, vector)
                
                # 7. Success
                logger.info("Successfully processed resume for job_id=%s candidate_id=%s", job_id, candidate.id)
                await parse_repo.update_status(job_id, "done", candidate_id=candidate.id)

            except PydanticValidationError as ve:
                logger.warning("Validation failed for job_id=%s", job_id)
                await parse_repo.update_status(
                    job_id, 
                    "validation_failed", 
                    error_detail={"error_code": "validation_error", "details": ve.errors()}
                )
            except Exception as e:
                logger.error("Internal worker error for job_id=%s", job_id, exc_info=True)
                await parse_repo.update_status(
                    job_id, 
                    "parse_failed", 
                    error_detail={"error_code": "internal_error", "message": str(e), "request_id": request_id}
                )
        
        logger.debug("[%s] Semaphore released. Current available: %s", request_id, getattr(semaphore, "_value", "?"))
