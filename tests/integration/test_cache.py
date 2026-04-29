import pytest
from httpx import AsyncClient
import time
import hashlib
import faiss
from sqlalchemy import text
from app.core.cache import lru_cache
import pytest_asyncio
from app.db.session import engine
from sqlalchemy.ext.asyncio import async_sessionmaker

@pytest_asyncio.fixture
async def db_session():
    async_session = async_sessionmaker(engine, expire_on_commit=False)
    async with async_session() as session:
        yield session

# A simple valid JD payload
SAMPLE_JD = "We need a Senior Python Developer with React experience."

@pytest_asyncio.fixture(autouse=True)
async def setup_candidate(db_session):
    from app.db.models import Candidate
    from app.engine.retrieval import faiss_manager
    import numpy as np
    
    # Insert candidate
    cand = Candidate(full_name="Alice", raw_text="Python React Developer", skills=["Python", "React"])
    db_session.add(cand)
    await db_session.commit()
    await db_session.refresh(cand)
    
    # Add to FAISS
    vector = np.random.rand(1, faiss_manager.dimension).astype('float32')
    # normalize it
    faiss.normalize_L2(vector)
    faiss_manager.add(cand.id, vector)
    
    yield

@pytest.mark.asyncio
async def test_repeated_jd_returns_cached_result(client: AsyncClient, db_session):
    # First match
    resp1 = await client.post("/match", json={"description": SAMPLE_JD})
    assert resp1.status_code == 200
    data1 = resp1.json()
    assert data1["cached"] is False
    
    # Second match
    resp2 = await client.post("/match", json={"description": SAMPLE_JD})
    assert resp2.status_code == 200
    data2 = resp2.json()
    assert data2["cached"] is True
    assert data1["high_confidence_matches"] == data2["high_confidence_matches"]
    assert data1["low_confidence_matches"] == data2["low_confidence_matches"]

@pytest.mark.asyncio
async def test_cache_invalidated_on_model_activation(client: AsyncClient, db_session):
    # 1. Warm cache
    resp1 = await client.post("/match", json={"description": "Cache invalidate test"})
    assert resp1.status_code == 200
    assert resp1.json()["cached"] is False
    
    # 2. Check LRU and DB have it
    jd_hash = hashlib.sha256(b"Cache invalidate test").hexdigest()
    from app.engine.ranker import ranker
    lru_key = f"{jd_hash}:{ranker.model_version}"
    assert lru_cache.get(lru_key) is not None
    
    # 3. Trigger retrain and activate (mimicking the registry flip)
    from app.ml.registry import ModelRegistry
    from app.config import settings
    import app.ml.training as training_mod
    
    from app.ml.synthetic_data import generate_synthetic_dataset
    rows = generate_synthetic_dataset(count=200, seed=42)
    result = await training_mod.run_training_from_rows(rows)
    assert result["activated"] is True
    
    # Check hot-reload
    from app.engine.ranker import ranker
    ranker._check_hot_reload()
    
    # 4. LRU should be cleared by ranker's reload
    assert lru_cache.get(lru_key) is None
    
    # 5. The DB cache for this version should be clear or treated as miss
    resp2 = await client.post("/match", json={"description": "Cache invalidate test"})
    assert resp2.status_code == 200
    # Because version changed, it will be a miss
    assert resp2.json()["cached"] is False

@pytest.mark.asyncio
async def test_expired_cache_row_treated_as_miss(client: AsyncClient, db_session):
    text_content = "Expired JD Test"
    
    # Clear LRU first
    lru_cache.clear()
    
    # 1. Warm cache
    resp1 = await client.post("/match", json={"description": text_content})
    assert resp1.status_code == 200
    
    jd_hash = hashlib.sha256(text_content.encode('utf-8')).hexdigest()
    
    # 2. Expire DB row manually
    await db_session.execute(
        text("UPDATE job_cache SET expires_at = NOW() - INTERVAL '1 hour' WHERE jd_hash = :h"),
        {"h": jd_hash}
    )
    await db_session.commit()
    
    # 3. Clear LRU again to force DB hit
    lru_cache.clear()
    
    # 4. Next match should be a miss
    resp2 = await client.post("/match", json={"description": text_content})
    assert resp2.status_code == 200
    assert resp2.json()["cached"] is False

@pytest.mark.asyncio
async def test_lru_in_memory_layer_avoids_db_query(client: AsyncClient, db_session):
    text_content = "LRU JD Test"
    
    # 1. Warm cache
    resp1 = await client.post("/match", json={"description": text_content})
    assert resp1.status_code == 200
    
    jd_hash = hashlib.sha256(text_content.encode('utf-8')).hexdigest()
    
    # 2. Delete DB row manually
    await db_session.execute(
        text("DELETE FROM job_cache WHERE jd_hash = :h"),
        {"h": jd_hash}
    )
    await db_session.commit()
    
    # 3. LRU still has it, so should return cached=True despite DB missing it
    resp2 = await client.post("/match", json={"description": text_content})
    assert resp2.status_code == 200
    assert resp2.json()["cached"] is True
