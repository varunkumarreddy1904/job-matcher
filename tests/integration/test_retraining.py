import asyncio
import os
import pytest
import numpy as np
from pathlib import Path
from httpx import AsyncClient
from app.config import settings
from app.db.session import async_session_maker
from app.db.models import ModelVersion, Feedback
from app.ml.registry import ModelRegistry
from app.workers.retrain_trigger import count_unconsumed_recruiter
from app.ml.training import run_training

@pytest.mark.asyncio
async def test_feedback_accumulation_triggers_retrain(client: AsyncClient, tmp_path):
    # Set low threshold for test
    settings.retrain_threshold_n = 5
    
    # Isolate registry
    original_path = settings.model_registry_path
    settings.model_registry_path = str(tmp_path)
    
    try:
        # 1. Seed candidates and jobs
        async with async_session_maker() as db:
            for i in range(settings.retrain_threshold_n + 20): # Need 20+ for training
                label = 1 if i % 2 == 0 else 0
                fb = Feedback(
                    candidate_id=1,
                    job_id=1,
                    recruiter_id=i + 100, # Avoid duplicate PK
                    label=label,
                    source="recruiter",
                    consumed_in_train=False,
                    features_snapshot={
                        "skill_overlap": 0.9 if label == 1 else 0.1,
                        "experience_gap": 0.0 if label == 1 else 2.0,
                        "semantic_similarity": 0.9 if label == 1 else 0.1
                    }
                )
                db.add(fb)
            await db.commit()
        
        # 2. Verify count
        async with async_session_maker() as db:
            count = await count_unconsumed_recruiter(db)
            assert count >= settings.retrain_threshold_n
            
        # 3. Manually trigger training
        result = await run_training()
        assert result["activated"] is True
        version = result["version"]
        
        # 4. Verify model_versions table
        async with async_session_maker() as db:
            from sqlalchemy import select
            res = await db.execute(select(ModelVersion).where(ModelVersion.version == version))
            row = res.scalars().first()
            assert row is not None
            assert row.is_active is True
            
            # Verify feedback consumed
            unconsumed = await count_unconsumed_recruiter(db)
            assert unconsumed == 0
    finally:
        settings.model_registry_path = original_path

@pytest.mark.asyncio
async def test_hot_reload_picks_up_new_model(client: AsyncClient):
    # 1. Ensure we have a model
    from app.engine.ranker import ranker
    if not ranker.is_loaded:
        from app.ml.synthetic_data import generate_synthetic_dataset
        from app.ml.training import run_training_from_rows
        rows = generate_synthetic_dataset(count=50, seed=42)
        await run_training_from_rows(rows)
        ranker.reload()
        
    assert ranker.is_loaded
    initial_version = ranker.model_version
    
    # 2. Manually "fake" a new version
    registry = ModelRegistry(settings.model_registry_path)
    active_version = registry.get_active_version()
    
    import json
    import shutil
    import time
    
    hot_version = f"v_hot_{int(time.time())}" # Unique version
    meta_path = Path(settings.model_registry_path) / f"{active_version}.json"
    hot_meta_path = Path(settings.model_registry_path) / f"{hot_version}.json"
    
    meta = json.loads(meta_path.read_text())
    meta["version"] = hot_version
    hot_meta_path.write_text(json.dumps(meta))
    
    shutil.copy(meta["weights_path"], Path(settings.model_registry_path) / f"{hot_version}.pkl")
    
    # Activate it
    await registry.activate(hot_version)
    
    # 3. Call predict - should trigger hot-reload
    time.sleep(1.1) # Ensure mtime definitely changes
    
    ranker.predict(np.zeros((1, 6), dtype=np.float32))
    
    assert ranker.model_version == hot_version
    assert ranker.model_version != initial_version

@pytest.mark.asyncio
async def test_regression_guard_rolls_back():
    # 1. Set up active model
    registry = ModelRegistry(settings.model_registry_path)
    try:
        active_version = registry.get_active_version()
    except FileNotFoundError:
        from app.ml.synthetic_data import generate_synthetic_dataset
        from app.ml.training import run_training_from_rows
        rows = generate_synthetic_dataset(count=50, seed=42)
        res = await run_training_from_rows(rows)
        active_version = res["version"]
        
    # 2. Mock training to produce bad metrics
    from unittest.mock import patch
    with patch("app.ml.training._ndcg_at_k", return_value=0.01):
        # We need 20+ feedback to train on
        async with async_session_maker() as db:
            for i in range(30):
                fb = Feedback(
                    candidate_id=1, job_id=1, recruiter_id=i + 500, 
                    label=1 if i % 2 == 0 else 0, # Mix labels
                    source="recruiter", consumed_in_train=False,
                    features_snapshot={"skill_overlap": 0.9}
                )
                db.add(fb)
            await db.commit()
            
        result = await run_training()
        assert result["activated"] is False
        assert "regressed" in result["metrics"].get("tags", [])
        
        # Verify active version didn't change
        assert registry.get_active_version() == active_version
