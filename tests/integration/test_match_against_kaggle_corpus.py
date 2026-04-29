import pytest
import pandas as pd
from pathlib import Path
from scripts.ingest_kaggle_resumes import ingest_kaggle_resumes
from app.api.schemas import MatchRequest, MatchResponse
from httpx import AsyncClient

@pytest.mark.asyncio
async def test_match_hr_jd_ranks_hr_category_higher(client: AsyncClient, tmp_path, db_session):
    # 1. Prepare a small mixed CSV
    csv_path = tmp_path / "mixed_resumes.csv"
    hr_resumes = [
        f"HR Manager {i} with recruitment experience and HRIS knowledge."
        for i in range(10)
    ]
    eng_resumes = [
        f"Software Engineer {i} with Java, Python and AWS experience."
        for i in range(10)
    ]
    
    ids = list(range(100, 120))
    df = pd.DataFrame({
        "ID": ids,
        "Resume_str": hr_resumes + eng_resumes,
        "Resume_html": [""] * 20,
        "Category": ["HR"] * 10 + ["ENGINEERING"] * 10
    })
    df.to_csv(csv_path, index=False)

    # 2. Ingest
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("scripts.ingest_kaggle_resumes.STATE_FILE", tmp_path / "state.json")
        await ingest_kaggle_resumes(str(csv_path))

    # 3. Match with HR JD
    jd = "HR Manager with recruitment experience, knowledge of HRIS systems and employee relations"
    response = await client.post("/match", json={"description": jd})
    assert response.status_code == 200
    
    data = response.json()
    # Check high_confidence_matches
    # Since we have a real model (v1) from Phase 4/5, it should work.
    matches = data.get("high_confidence_matches", []) + data.get("low_confidence_matches", [])
    
    # Get top 10
    top_10 = matches[:10]
    
    # Verify categories in DB for these IDs
    from app.db.models import Candidate
    from sqlalchemy import select
    
    hr_count = 0
    eng_count = 0
    
    for match in top_10:
        c_id = match["candidate_id"]
        result = await db_session.execute(select(Candidate).where(Candidate.id == c_id))
        candidate = result.scalars().first()
        if candidate.source_category == "HR":
            hr_count += 1
        elif candidate.source_category == "ENGINEERING":
            eng_count += 1
            
    # We expect more HR than Engineering for an HR JD
    assert hr_count > eng_count, f"Expected more HR matches than Engineering. Got HR: {hr_count}, ENG: {eng_count}"
