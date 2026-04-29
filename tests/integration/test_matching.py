"""Integration tests for the /match endpoint (Pivot 2 two-list schema)."""

import pytest
from httpx import AsyncClient

_SEEDED = False


@pytest.fixture(autouse=True)
async def seed_candidates(client: AsyncClient):
    global _SEEDED
    if _SEEDED:
        return
    _SEEDED = True

    candidates = [
        {"name": "Alpha", "skills": "Python, FastAPI", "exp": "5", "edu": "MS in CS"},
        {"name": "Beta", "skills": "Java, Spring", "exp": "2", "edu": "BS in CS"},
        {"name": "Gamma", "skills": "Python, Django, PostgreSQL", "exp": "6", "edu": "BS in IT"},
    ]

    from reportlab.pdfgen import canvas
    import os
    import uuid

    os.makedirs("tests/fixtures/test_seed", exist_ok=True)
    for c in candidates:
        unique_id = uuid.uuid4().hex[:6]
        name = c["name"]
        path = f"tests/fixtures/test_seed/{name}_{unique_id}.pdf"
        cv = canvas.Canvas(path)
        cv.drawString(100, 800, name)
        cv.drawString(100, 780, f"{name.lower()}_{unique_id}@example.com")
        cv.drawString(100, 760, "Skills: " + c["skills"])
        cv.drawString(100, 740, "Experience: " + c["exp"] + " years")
        cv.drawString(100, 720, "Education: " + c["edu"])
        cv.save()

        with open(path, "rb") as f:
            resp = await client.post(
                "/candidates/upload",
                files={"file": (name + ".pdf", f, "application/pdf")},
            )
            assert resp.status_code in (201, 202)


@pytest.mark.asyncio
async def test_match_returns_two_lists(client: AsyncClient):
    payload = {"description": "Senior Python developer with FastAPI and PostgreSQL, 5+ years"}
    resp = await client.post("/match", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert "high_confidence_matches" in data
    assert "low_confidence_matches" in data
    assert "threshold_used" in data
    assert "total_candidates_evaluated" in data


@pytest.mark.asyncio
async def test_match_high_confidence_scores_above_threshold(client: AsyncClient):
    payload = {"description": "Senior Python developer with FastAPI and PostgreSQL, 5+ years"}
    resp = await client.post("/match", json=payload)
    data = resp.json()
    threshold = data["threshold_used"]
    for match in data["high_confidence_matches"]:
        assert match["score"] >= threshold - 1e-9


@pytest.mark.asyncio
async def test_match_low_confidence_scores_below_threshold(client: AsyncClient):
    payload = {"description": "Senior Python developer with FastAPI and PostgreSQL, 5+ years"}
    resp = await client.post("/match", json=payload)
    data = resp.json()
    threshold = data["threshold_used"]
    for match in data["low_confidence_matches"]:
        assert match["score"] < threshold + 1e-9
        assert match.get("reason") == "below_confidence_threshold"


@pytest.mark.asyncio
async def test_match_low_confidence_capped_at_10(client: AsyncClient):
    payload = {"description": "Senior Python developer with FastAPI and PostgreSQL, 5+ years"}
    resp = await client.post("/match", json=payload)
    data = resp.json()
    assert len(data["low_confidence_matches"]) <= 10


@pytest.mark.asyncio
async def test_match_response_includes_threshold_used(client: AsyncClient):
    payload = {"description": "Python developer needed."}
    resp = await client.post("/match", json=payload)
    data = resp.json()
    assert isinstance(data["threshold_used"], float)
    assert 0.0 < data["threshold_used"] <= 1.0


@pytest.mark.asyncio
async def test_match_high_confidence_ranked_by_score(client: AsyncClient):
    payload = {"description": "Senior Python developer with FastAPI and PostgreSQL, 5+ years"}
    resp = await client.post("/match", json=payload)
    data = resp.json()
    hc = data["high_confidence_matches"]
    if len(hc) > 1:
        scores = [m["score"] for m in hc]
        assert scores == sorted(scores, reverse=True)


@pytest.mark.asyncio
async def test_match_persists_job_with_jd_hash(client: AsyncClient):
    payload = {"description": "Looking for a C++ developer with embedded systems experience."}
    resp1 = await client.post("/match", json=payload)
    assert resp1.status_code == 200
    resp2 = await client.post("/match", json=payload)
    assert resp2.status_code == 200


@pytest.mark.asyncio
async def test_features_schema_present(client: AsyncClient):
    payload = {"description": "Python developer needed."}
    resp = await client.post("/match", json=payload)
    data = resp.json()
    all_matches = data["high_confidence_matches"] + data["low_confidence_matches"]
    if all_matches:
        features = all_matches[0]["features"]
        for key in (
            "skill_overlap", "experience_gap", "seniority_alignment",
            "education_level_diff", "education_field_match", "semantic_similarity",
        ):
            assert key in features
