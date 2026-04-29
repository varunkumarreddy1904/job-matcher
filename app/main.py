import asyncio
import logging
import uuid
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError

from app.config import settings
from app.core.error_handlers import (
    app_error_handler,
    generic_exception_handler,
    model_not_loaded_handler,
    parse_error_handler,
    validation_exception_handler,
)
from app.core.exceptions import AppError, ModelNotLoadedError, ParseError
from app.core.logging import configure_logging, request_id_var

# Configure logging before anything else runs.
configure_logging(settings.log_level, settings.app_env)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    logger.info("Starting job-matcher API env=%s", settings.app_env)
    
    # Check DB connectivity
    from app.db.session import engine
    from sqlalchemy import text
    async with engine.connect() as conn:
        await conn.execute(text("SELECT 1"))
    
    # Phase 2: load embedding model + FAISS index here.
    from app.engine.retrieval import faiss_manager
    faiss_manager.load()
    
    from app.engine.embeddings import EmbeddingService
    embedding_service = EmbeddingService()
    embedding_service.load_model(settings.embedding_model_name)
    embedding_service.embed("warmup")
    
    # Phase 5: start retrain trigger worker
    from app.workers.retrain_trigger import start_retrain_trigger
    retrain_task = asyncio.create_task(start_retrain_trigger())
    
    # Phase 7: start FAISS snapshot worker
    from app.workers.faiss_snapshot import start_snapshot_worker, stop_snapshot_worker
    snapshot_task = start_snapshot_worker()
    
    # Target: Add server-side concurrency throttling
    app.state.ingestion_semaphore = asyncio.Semaphore(settings.max_concurrent_ingestions)
    logger.info("ingestion concurrency limit: %d", settings.max_concurrent_ingestions)
    
    yield
    
    # Phase 5: cancel retrain trigger worker
    retrain_task.cancel()
    try:
        await retrain_task
    except asyncio.CancelledError:
        pass
        
    logger.info("Shutting down job-matcher API")
    
    # Phase 7: Stop FAISS snapshot worker (this does a final save)
    await stop_snapshot_worker(snapshot_task)


def create_app() -> FastAPI:
    app = FastAPI(
        title="Job Matcher API",
        version="1.0.0",
        description=(
            "Intelligent Job Matching and Ranking System. "
            "Parses resumes (PDF/DOCX), embeds them with `all-MiniLM-L6-v2`, indexes them in FAISS, "
            "and ranks candidates against a job description using XGBoost over six hand-engineered features. "
            "Recruiter feedback drives automatic model retraining without server restarts."
        ),
        contact={
            "name": "Varun Kumar",
            "email": "varunkumar369963@gmail.com",
        },
        openapi_tags=[
            {"name": "health", "description": "Liveness and readiness probes."},
            {
                "name": "candidates",
                "description": "Resume upload, parse-job polling, and candidate profile retrieval.",
            },
            {
                "name": "matching",
                "description": "Job description → ranked candidate list using FAISS + XGBoost.",
            },
            {
                "name": "feedback",
                "description": "Recruiter labels that drive automatic model retraining.",
            },
            {
                "name": "admin",
                "description": "Admin-only operations. Requires `X-Admin-Token` header.",
            },
        ],
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def _request_id_middleware(request: Request, call_next):
        rid = str(uuid.uuid4())
        token = request_id_var.set(rid)
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)
        response.headers["X-Request-ID"] = rid
        return response

    # Register exception handlers — order matters: most specific first.
    app.add_exception_handler(ParseError, parse_error_handler)  # type: ignore[arg-type]
    app.add_exception_handler(ModelNotLoadedError, model_not_loaded_handler)  # type: ignore[arg-type]
    app.add_exception_handler(AppError, app_error_handler)  # type: ignore[arg-type]
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(Exception, generic_exception_handler)

    from app.api.routes import candidates, feedback, health, matching, admin

    app.include_router(health.router)
    app.include_router(candidates.router)
    app.include_router(matching.router)
    app.include_router(feedback.router)
    app.include_router(admin.router)

    return app


app = create_app()
