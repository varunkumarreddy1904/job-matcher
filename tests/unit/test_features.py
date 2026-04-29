import pytest
from app.engine.features import (
    compute_skill_overlap,
    compute_experience_gap,
    compute_seniority_alignment,
    compute_education_match,
    build_feature_vector,
    FEATURE_NAMES
)

def test_compute_skill_overlap():
    cand_skills = ["python", "react", "sql"]
    req_skills = ["Python", "FastAPI"]
    pref_skills = ["React"]
    
    # required weight = 1.0, preferred weight = 0.5
    # total weight = 1.0 (python) + 1.0 (fastapi) + 0.5 (react) = 2.5
    # score = 1.0 (python match) + 0.5 (react match) = 1.5
    # result = 1.5 / 2.5 = 0.6
    
    overlap = compute_skill_overlap(cand_skills, req_skills, pref_skills)
    assert abs(overlap - 0.6) < 1e-5

def test_compute_skill_overlap_no_requirements():
    overlap = compute_skill_overlap(["python"], [], [])
    assert overlap == 0.0

def test_compute_experience_gap():
    assert compute_experience_gap(5.0, 3.0) == 2.0
    assert compute_experience_gap(2.0, 5.0) == -3.0

def test_compute_seniority_alignment():
    # intern=0, junior=1, mid=2, senior=3, staff=4, principal=5
    assert compute_seniority_alignment(3, 3) == 0.0
    assert compute_seniority_alignment(1, 3) == 2.0
    assert compute_seniority_alignment(5, 2) == 3.0

def test_compute_education_match():
    # Simplistic implementation returns level diff and 1.0 field match
    level_diff, field_match = compute_education_match(3, 2)
    assert level_diff == 1.0
    assert field_match == 1.0

def test_build_feature_vector():
    candidate = {
        "skills": ["python", "fastapi"],
        "total_experience": 4.0,
        "seniority_level": 2,
        "education_level": 2
    }
    job = {
        "required_skills": ["python"],
        "preferred_skills": ["fastapi", "docker"],
        "min_experience": 3.0,
        "seniority_level": 3,
        "education_required": 2
    }
    semantic_score = 0.85
    
    vec = build_feature_vector(candidate, job, semantic_score)
    
    assert len(vec) == 6
    assert FEATURE_NAMES == [
        "skill_overlap",
        "experience_gap",
        "seniority_alignment",
        "education_level_diff",
        "education_field_match",
        "semantic_similarity"
    ]
    
    # Overlap: Req (python: 1.0) + Pref (fastapi: 0.5, docker: 0.5) -> total=2.0. Match = 1.5. Score = 1.5/2.0 = 0.75
    assert abs(vec[0] - 0.75) < 1e-5
    # Exp gap: 4.0 - 3.0 = 1.0
    assert vec[1] == 1.0
    # Seniority align: abs(2 - 3) = 1.0
    assert vec[2] == 1.0
    # Edu level diff: 2 - 2 = 0.0
    assert vec[3] == 0.0
    # Edu field match: 1.0
    assert vec[4] == 1.0
    # Semantic score: 0.85
    assert abs(vec[5] - 0.85) < 1e-5
