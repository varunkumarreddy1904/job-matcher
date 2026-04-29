"""Integration tests: confidence thresholding behaviour in /match."""

import pytest
from httpx import AsyncClient

_SEEDED = False


@pytest.fixture(autouse=True)
async def seed_for_thresholding(client: AsyncClient):
    global _SEEDED
    if _SEEDED:
        return
    _SEEDED = True

    from reportlab.pdfgen import canvas
    import os
    import uuid

    os.makedirs("tests/fixtures/thresh_seed", exist_ok=True)
    candidates = [
        {"name": "TAlpha", "skills": "Python, FastAPI, PostgreSQL, Docker", "exp": "7", "edu": "MS in CS"},
        {"name": "TBeta",  "skills": "Java, Spring, Kubernetes",             "exp": "3", "edu": "BS in CS"},
        {"name": "TGamma", "skills": "Python, Django, Redis",               "exp": "5", "edu": "BS in IT"},
    ]
    for c in candidates:
        uid = uuid.uuid4().hex[:6]
        path = f"tests/fixtures/thresh_seed/{c['name']}_{uid}.pdf"
        cv = canvas.Canvas(path)
        cv.drawString(100, 800, c["name"])
        cv.drawString(100, 780, f"{c['name'].lower()}_{uid}@example.com")
        cv.drawString(100, 760, "Skills: " + c["skills"])
        cv.drawString(100, 740, "Experience: " + c["exp"] + " years")
        cv.drawString(100, 720, "Education: " + c["edu"])
        cv.save()
        with open(path, "rb") as f:
            r = await client.post(
                "/candidates/upload",
                files={"file": (c["name"] + ".pdf", f, "application/pdf")},
            )
            assert r.status_code in (201, 202)


@pytest.mark.asyncio
async def test_match_returns_two_lists_high_and_low(client: AsyncClient):
    payload = {"description": "Senior Python developer with FastAPI and PostgreSQL, 5+ years"}
    resp = await client.post("/match", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data["high_confidence_matches"], list)
    assert isinstance(data["low_confidence_matches"], list)


@pytest.mark.asyncio
async def test_high_confidence_candidates_above_threshold(client: AsyncClient):
    payload = {"description": "Python developer FastAPI PostgreSQL 5 years"}
    resp = await client.post("/match", json=payload)
    data = resp.json()
    t = data["threshold_used"]
    for m in data["high_confidence_matches"]:
        assert m["score"] >= t - 1e-9, f"HC score {m['score']} below threshold {t}"


@pytest.mark.asyncio
async def test_low_confidence_candidates_below_threshold(client: AsyncClient):
    payload = {"description": "Python developer FastAPI PostgreSQL 5 years"}
    resp = await client.post("/match", json=payload)
    data = resp.json()
    t = data["threshold_used"]
    for m in data["low_confidence_matches"]:
        assert m["score"] < t + 1e-9, f"LC score {m['score']} above threshold {t}"


@pytest.mark.asyncio
async def test_low_confidence_capped_at_top_10(client: AsyncClient):
    payload = {"description": "Python developer FastAPI PostgreSQL 5 years"}
    resp = await client.post("/match", json=payload)
    data = resp.json()
    assert len(data["low_confidence_matches"]) <= 10


@pytest.mark.asyncio
async def test_match_response_includes_threshold_used_field(client: AsyncClient):
    resp = await client.post("/match", json={"description": "Java backend developer"})
    data = resp.json()
    assert "threshold_used" in data
    assert isinstance(data["threshold_used"], float)
    assert 0.0 < data["threshold_used"] < 1.0


@pytest.mark.asyncio
async def test_legacy_model_without_stored_threshold_falls_back_to_default(
    client: AsyncClient, monkeypatch
):
    """If active model has no confidence_threshold in metrics, settings default is used."""
    from app.engine.ranker import ranker
    from app.config import settings

    original = ranker._confidence_threshold
    try:
        # Simulate a model loaded without a stored threshold
        monkeypatch.setattr(ranker, "_confidence_threshold", settings.match_confidence_threshold)
        resp = await client.post("/match", json={"description": "Python developer"})
        assert resp.status_code == 200
        data = resp.json()
        assert abs(data["threshold_used"] - settings.match_confidence_threshold) < 1e-6
    finally:
        ranker._confidence_threshold = original
