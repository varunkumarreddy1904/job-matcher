import logging

from fastapi import APIRouter, Depends
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_db
from app.api.schemas import HealthResponse, ReadyResponse

router = APIRouter(tags=["health"])
logger = logging.getLogger(__name__)


@router.get(
    "/health",
    summary="Liveness check",
    description="Returns 200 if the server process is running. No dependency checks are performed.",
    response_model=HealthResponse,
)
async def health() -> dict:
    return {"status": "ok"}


@router.get(
    "/ready",
    summary="Readiness check",
    description=(
        "Returns 200 only when all four subsystems are available: "
        "the PostgreSQL database, the FAISS vector index, the sentence-transformer "
        "embedding model, and the XGBoost ranking model. "
        "Returns 503 with a per-check breakdown if any subsystem is unavailable."
    ),
    response_model=ReadyResponse,
    responses={503: {"description": "One or more subsystems are not ready"}},
)
async def ready(db: AsyncSession = Depends(get_db)) -> JSONResponse:
    checks: dict[str, bool] = {}

    try:
        await db.execute(text("SELECT 1"))
        checks["database"] = True
    except Exception as exc:
        logger.error("DB readiness check failed: %s", exc)
        checks["database"] = False

    try:
        from app.engine.retrieval import faiss_manager
        faiss_size = faiss_manager.size()
        checks["faiss"] = True
    except Exception as exc:
        logger.error("FAISS readiness check failed: %s", exc)
        checks["faiss"] = False

    try:
        from app.engine.embeddings import EmbeddingService
        embedding_service = EmbeddingService()
        if embedding_service._model is not None:
            checks["embedding_model"] = True
        else:
            checks["embedding_model"] = False
    except Exception as exc:
        logger.error("Embedding model readiness check failed: %s", exc)
        checks["embedding_model"] = False

    try:
        from app.engine.ranker import ranker
        checks["xgboost_model"] = ranker.is_loaded
    except Exception as exc:
        logger.error("XGBoost model readiness check failed: %s", exc)
        checks["xgboost_model"] = False

    all_ready = all(checks.values())
    return JSONResponse(
        status_code=200 if all_ready else 503,
        content={"status": "ready" if all_ready else "not_ready", "checks": checks},
    )
