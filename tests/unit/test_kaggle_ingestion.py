import pytest
from pathlib import Path
import json
import pandas as pd
from unittest.mock import AsyncMock, patch, MagicMock
from scripts.ingest_kaggle_resumes import ingest_kaggle_resumes
from app.db.models import Candidate, Feedback
from sqlalchemy import select, func

@pytest.mark.asyncio
async def test_kaggle_ingestion_basic(db_session, tmp_path):
    # 1. Create a dummy CSV
    csv_path = tmp_path / "test_resumes.csv"
    df = pd.DataFrame({
        "ID": [1, 2],
        "Resume_str": ["I am an HR manager with 5 years experience.", "Engineering lead with 10 years experience."],
        "Resume_html": ["<html>...</html>", "<html>...</html>"],
        "Category": ["HR", "ENGINEERING"]
    })
    df.to_csv(csv_path, index=False)

    # 2. Mock state file path in the script
    with patch("scripts.ingest_kaggle_resumes.STATE_FILE", tmp_path / "state.json"):
        # 3. Run ingestion
        await ingest_kaggle_resumes(str(csv_path))

        # 4. Verify DB
        result = await db_session.execute(select(Candidate).where(Candidate.source_category.isnot(None)))
        candidates = result.scalars().all()
        assert len(candidates) == 2
        assert candidates[0].full_name == "Candidate 1"
        assert candidates[0].source_category == "HR"
        assert candidates[1].source_category == "ENGINEERING"
        
        # Verify no feedback rows
        result_f = await db_session.execute(select(func.count()).select_from(Feedback))
        assert result_f.scalar() == 0

@pytest.mark.asyncio
async def test_kaggle_ingestion_idempotency(db_session, tmp_path):
    csv_path = tmp_path / "test_resumes_idemp.csv"
    df = pd.DataFrame({
        "ID": [1001],
        "Resume_str": ["HR content"],
        "Resume_html": ["html"],
        "Category": ["HR"]
    })
    df.to_csv(csv_path, index=False)

    state_path = tmp_path / "state_idemp.json"
    # Patch the STATE_FILE in the module
    with patch("scripts.ingest_kaggle_resumes.STATE_FILE", state_path):
        # First run
        await ingest_kaggle_resumes(str(csv_path))
        
        result = await db_session.execute(select(func.count()).select_from(Candidate).where(Candidate.email == "candidate_1001@kaggle.local"))
        assert result.scalar() == 1

        # Second run (should skip)
        await ingest_kaggle_resumes(str(csv_path))
        result = await db_session.execute(select(func.count()).select_from(Candidate).where(Candidate.email == "candidate_1001@kaggle.local"))
        assert result.scalar() == 1

@pytest.mark.asyncio
async def test_kaggle_ingestion_dry_run(db_session, tmp_path):
    csv_path = tmp_path / "test_resumes_dry.csv"
    df = pd.DataFrame({
        "ID": [2001],
        "Resume_str": ["Dry run content"],
        "Resume_html": ["html"],
        "Category": ["HR"]
    })
    df.to_csv(csv_path, index=False)

    # Count before
    result_before = await db_session.execute(select(func.count()).select_from(Candidate))
    count_before = result_before.scalar()

    # Run dry run
    await ingest_kaggle_resumes(str(csv_path), dry_run=True)

    # Count after
    result_after = await db_session.execute(select(func.count()).select_from(Candidate))
    assert result_after.scalar() == count_before
