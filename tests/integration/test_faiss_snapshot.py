import pytest
import asyncio
import os
import faiss
import time
from app.config import settings
from app.engine.retrieval import faiss_manager
from app.workers.faiss_snapshot import start_snapshot_worker, stop_snapshot_worker

@pytest.mark.asyncio
async def test_snapshot_written_after_interval():
    # Set a short interval for testing
    original_interval = settings.faiss_snapshot_interval_sec
    settings.faiss_snapshot_interval_sec = 1
    
    # 1. Mark dirty
    faiss_manager.dirty = True
    
    # Remove existing index to detect new write
    if os.path.exists(settings.faiss_index_path):
        os.remove(settings.faiss_index_path)
    
    # 2. Start worker
    task = start_snapshot_worker()
    
    # 3. Wait slightly more than interval
    await asyncio.sleep(1.5)
    
    # 4. Assert saved and dirty reset
    assert os.path.exists(settings.faiss_index_path)
    assert faiss_manager.dirty is False
    
    # Cleanup
    await stop_snapshot_worker(task)
    settings.faiss_snapshot_interval_sec = original_interval

@pytest.mark.asyncio
async def test_snapshot_skipped_when_index_clean():
    original_interval = settings.faiss_snapshot_interval_sec
    settings.faiss_snapshot_interval_sec = 1
    
    # 1. Start clean
    faiss_manager.dirty = False
    
    if os.path.exists(settings.faiss_index_path):
        os.remove(settings.faiss_index_path)
        
    task = start_snapshot_worker()
    
    await asyncio.sleep(1.5)
    
    # 2. Assert not saved
    assert not os.path.exists(settings.faiss_index_path)
    
    await stop_snapshot_worker(task)
    settings.faiss_snapshot_interval_sec = original_interval

@pytest.mark.asyncio
async def test_shutdown_forces_final_snapshot():
    faiss_manager.dirty = True
    
    if os.path.exists(settings.faiss_index_path):
        os.remove(settings.faiss_index_path)
        
    task = start_snapshot_worker()
    
    # Stop immediately, before interval
    await stop_snapshot_worker(task)
    
    # Should have saved
    assert os.path.exists(settings.faiss_index_path)
    assert faiss_manager.dirty is False
