from fastapi import APIRouter, Depends, HTTPException, Header
import logging

from app.config import settings
from app.engine.retrieval import faiss_manager

router = APIRouter(prefix="/admin", tags=["admin"])
logger = logging.getLogger(__name__)

async def verify_admin_token(x_admin_token: str = Header(..., description="Admin token")):
    if x_admin_token != settings.admin_token:
        raise HTTPException(status_code=401, detail="Unauthorized")
    return x_admin_token

@router.post(
    "/reload-faiss",
    status_code=200,
    summary="Hot-reload FAISS index from disk",
    description=(
        "Reloads the FAISS vector index from `FAISS_INDEX_PATH` without downtime. "
        "The old index continues serving requests until the new one is fully loaded, "
        "then the reference is atomically swapped. "
        "Use after running `scripts/rebuild_faiss.py` to bring the live index in sync "
        "with the Postgres candidate table. Requires the `X-Admin-Token` header."
    ),
    responses={
        401: {"description": "Missing or invalid X-Admin-Token header"},
        500: {"description": "FAISS reload failed — check server logs for details"},
    },
)
async def reload_faiss(token: str = Depends(verify_admin_token)):
    """Reload FAISS index from disk without downtime."""
    try:
        faiss_manager.reload_from_path(settings.faiss_index_path)
        return {"status": "ok", "message": "FAISS index reloaded successfully"}
    except Exception as e:
        logger.error(f"Failed to reload FAISS index: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to reload FAISS index: {str(e)}")
