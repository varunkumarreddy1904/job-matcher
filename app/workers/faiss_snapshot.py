import asyncio
import logging
import time
from app.config import settings
from app.engine.retrieval import faiss_manager

logger = logging.getLogger(__name__)

_shutdown_event = asyncio.Event()

async def faiss_snapshot_worker():
    """Periodic worker to snapshot FAISS index."""
    interval = settings.faiss_snapshot_interval_sec
    logger.info(f"Started FAISS snapshot worker, interval={interval}s")
    
    while not _shutdown_event.is_set():
        try:
            await asyncio.wait_for(_shutdown_event.wait(), timeout=interval)
            # If we exit wait_for without TimeoutError, shutdown was requested
            break
        except asyncio.TimeoutError:
            pass
            
        await _do_snapshot()

async def _do_snapshot():
    if getattr(faiss_manager, 'dirty', False):
        size_before = faiss_manager.size()
        start_time = time.time()
        
        # CPU/disk-bound, run in thread
        await asyncio.to_thread(faiss_manager.save)
        
        elapsed = time.time() - start_time
        logger.info(f"FAISS snapshot completed: {size_before} vectors, elapsed {elapsed:.3f}s")

def start_snapshot_worker() -> asyncio.Task:
    _shutdown_event.clear()
    return asyncio.create_task(faiss_snapshot_worker())

async def stop_snapshot_worker(task: asyncio.Task):
    logger.info("Stopping FAISS snapshot worker...")
    _shutdown_event.set()
    await task
    # Force a final snapshot on shutdown
    logger.info("Forcing final FAISS snapshot on shutdown...")
    await _do_snapshot()
