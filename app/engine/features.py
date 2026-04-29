import numpy as np
from typing import Any
from app.utils.normalize import normalize_skills

FEATURE_NAMES = [
    "skill_overlap",
    "experience_gap",
    "seniority_alignment",
    "education_level_diff",
    "education_field_match",
    "semantic_similarity"
]

def compute_skill_overlap(candidate_skills: list[str], required: list[str], preferred: list[str]) -> float:
    cand_norm = set(normalize_skills(candidate_skills))
    req_norm = set(normalize_skills(required))
    pref_norm = set(normalize_skills(preferred))

    score = 0.0
    total_weight = 0.0

    for req in req_norm:
        total_weight += 1.0
        if req in cand_norm:
            score += 1.0

    for pref in pref_norm:
        total_weight += 0.5
        if pref in cand_norm:
            score += 0.5

    if total_weight == 0.0:
        return 0.0
    return score / total_weight

def compute_experience_gap(candidate_years: float, required_years: float) -> float:
    return float(candidate_years - required_years)

def compute_seniority_alignment(candidate_level: int, job_level: int) -> float:
    return float(abs(candidate_level - job_level))

def compute_education_match(candidate_level: int, required_level: int) -> tuple[float, float]:
    level_diff = float(candidate_level - required_level)
    # Binary field match: simplistic stub since jobs table lacks education_field
    field_match = 1.0
    return level_diff, field_match

def build_feature_vector(candidate: dict[str, Any], job: dict[str, Any], semantic_score: float) -> np.ndarray:
    skill_overlap = compute_skill_overlap(
        candidate.get("skills") or [], 
        job.get("required_skills") or [], 
        job.get("preferred_skills") or []
    )
    exp_gap = compute_experience_gap(
        float(candidate.get("total_experience") or 0.0), 
        float(job.get("min_experience") or 0.0)
    )
    seniority_align = compute_seniority_alignment(
        candidate.get("seniority_level") or 0, 
        job.get("seniority_level") or 0
    )
    edu_level_diff, edu_field_match = compute_education_match(
        candidate.get("education_level") or 0, 
        job.get("education_required") or 0
    )

    return np.array([
        skill_overlap,
        exp_gap,
        seniority_align,
        edu_level_diff,
        edu_field_match,
        float(semantic_score)
    ], dtype=np.float32)
