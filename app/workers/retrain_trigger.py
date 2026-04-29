import asyncio
import logging
from app.config import settings
from app.db.session import async_session_maker
from app.db.repositories.feedback import count_unconsumed_recruiter
from app.ml.training import run_training

logger = logging.getLogger(__name__)

async def start_retrain_trigger() -> None:
    """Start the background polling loop. Run inside FastAPI lifespan."""
    logger.info("Retrain trigger worker started, polling every 60s")
    while True:
        try:
            async with async_session_maker() as db:
                count = await count_unconsumed_recruiter(db)
            
            if count >= settings.retrain_threshold_n:
                logger.info(f"Retrain threshold met (count={count} >= {settings.retrain_threshold_n}). Triggering training...")
                # Run blocking training in a thread pool to avoid blocking the event loop
                result = await run_training()
                logger.info(f"Training completed: {result}")
            else:
                logger.debug(f"Retrain check: {count} unconsumed recruiter labels. Threshold: {settings.retrain_threshold_n}")
                
        except Exception as e:
            logger.error(f"Error in retrain trigger worker: {e}", exc_info=True)
            
        await asyncio.sleep(60)
