import asyncio
import os
import argparse
import logging
import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.config import settings
from app.db.session import engine
from app.db.models import Candidate
from app.engine.embeddings import EmbeddingService
from app.engine.retrieval import FaissIndexManager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

async def rebuild_faiss(api_host: str, api_port: int, admin_token: str):
    logger.info("Starting full FAISS rebuild...")
    
    # 1. Initialize fresh FAISS index
    embedding_service = EmbeddingService()
    embedding_service.load_model(settings.embedding_model_name)
    dimension = embedding_service.model.get_sentence_embedding_dimension()
    
    new_faiss_manager = FaissIndexManager(dimension=dimension)
    # Don't overwrite the active one immediately, set a new path
    new_path = settings.faiss_index_path + ".new"
    new_faiss_manager.index_path = new_path
    
    # 2. Query all candidates
    async_session = async_sessionmaker(engine, expire_on_commit=False)
    
    async with async_session() as session:
        result = await session.execute(select(Candidate.id, Candidate.raw_text))
        candidates = result.fetchall()
        
    if not candidates:
        logger.info("No candidates found in DB. Skipping rebuild.")
        return

    logger.info(f"Found {len(candidates)} candidates. Generating embeddings...")
    
    # 3. Embed and add to new index
    # Note: For production with millions of rows, batching is required.
    # For this scope, processing sequentially or simple batches is sufficient.
    for idx, (cand_id, text) in enumerate(candidates):
        if text:
            vector = embedding_service.embed(text)
            new_faiss_manager.add(cand_id, vector)
            if (idx + 1) % 100 == 0:
                logger.info(f"Embedded {idx + 1}/{len(candidates)} candidates")
                
    # Force mark dirty to ensure save
    new_faiss_manager.dirty = True
    
    # 4. Write to disk (.new)
    logger.info(f"Saving new index to {new_path}")
    new_faiss_manager.save()
    
    # 5. Atomic rename
    old_path = settings.faiss_index_path
    logger.info(f"Swapping {new_path} -> {old_path}")
    os.replace(new_path, old_path)
    
    # 6. Trigger hot-reload via API
    url = f"http://{api_host}:{api_port}/admin/reload-faiss"
    logger.info(f"Triggering hot-reload at {url}")
    
    async with httpx.AsyncClient() as client:
        try:
            resp = await client.post(
                url,
                headers={"X-Admin-Token": admin_token},
                timeout=10.0
            )
            resp.raise_for_status()
            logger.info("Hot-reload triggered successfully.")
        except Exception as e:
            logger.error(f"Failed to trigger hot-reload: {e}")
            raise

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-host", default=settings.api_host)
    parser.add_argument("--api-port", type=int, default=settings.api_port)
    parser.add_argument("--admin-token", default=settings.admin_token)
    args = parser.parse_args()
    
    asyncio.run(rebuild_faiss(args.api_host, args.api_port, args.admin_token))
