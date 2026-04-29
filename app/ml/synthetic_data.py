"""Cold-start synthetic feedback generator.

Generates (candidate, job, label) triples using deterministic rules:
- Strong-positive: >=80% skill overlap, experience within +-1yr, seniority match, education met.
- Strong-negative: <20% skill overlap, gap >5yr, or seniority mismatch >=2 levels.
- ~5% label noise to prevent the model from hard-coding the rules.
All rows written to feedback table with source='synthetic'.
"""

from __future__ import annotations

import random
from typing import Any

import numpy as np

from app.engine.features import FEATURE_NAMES, build_feature_vector
from app.utils.skill_taxonomy import COMMON_SKILLS

_SENIORITY_LEVELS = [1, 2, 3, 4, 5]
_EDUCATION_LEVELS = [0, 1, 2, 3, 4]  # none, hs, assoc, bs, ms/phd
_NOISE_RATE = 0.05


def _sample_skills(rng: random.Random, n: int) -> list[str]:
    return rng.sample(COMMON_SKILLS, min(n, len(COMMON_SKILLS)))


def _make_positive_pair(rng: random.Random) -> tuple[dict[str, Any], dict[str, Any], float]:
    """Strong-positive: >=80% overlap, exp within +-1yr, matching seniority, edu met."""
    job_required = _sample_skills(rng, rng.randint(3, 7))
    job_preferred = _sample_skills(rng, rng.randint(1, 4))
    # Give candidate >80% of required + some extras
    overlap_count = max(1, int(len(job_required) * 0.85))
    cand_skills = job_required[:overlap_count] + _sample_skills(rng, rng.randint(0, 3))

    job_exp = rng.uniform(1.0, 8.0)
    cand_exp = job_exp + rng.uniform(-1.0, 1.0)
    seniority = rng.choice(_SENIORITY_LEVELS)
    edu = rng.choice(_EDUCATION_LEVELS[1:])
    semantic = rng.uniform(0.75, 0.99)

    candidate = {
        "skills": list(set(cand_skills)),
        "total_experience": max(0.0, cand_exp),
        "seniority_level": seniority,
        "education_level": edu,
        "education_field": "cs",
    }
    job = {
        "required_skills": job_required,
        "preferred_skills": job_preferred,
        "min_experience": job_exp,
        "seniority_level": seniority,
        "education_required": edu,
    }
    return candidate, job, semantic


def _make_negative_pair(rng: random.Random) -> tuple[dict[str, Any], dict[str, Any], float]:
    """Strong-negative: <20% overlap OR exp gap >5yr OR seniority mismatch >=2."""
    job_required = _sample_skills(rng, rng.randint(4, 8))
    job_preferred = _sample_skills(rng, rng.randint(1, 3))

    neg_type = rng.choice(["skill", "exp", "seniority"])
    if neg_type == "skill":
        # Candidate has <20% of required skills
        overlap_count = max(0, int(len(job_required) * 0.15))
        cand_skills = job_required[:overlap_count] + _sample_skills(rng, rng.randint(0, 2))
        job_exp = rng.uniform(2.0, 8.0)
        cand_exp = job_exp + rng.uniform(-1.0, 1.0)
        seniority = rng.choice(_SENIORITY_LEVELS)
        semantic = rng.uniform(0.1, 0.4)
    elif neg_type == "exp":
        # Large experience gap (candidate under-experienced by >5yr)
        overlap_count = max(1, int(len(job_required) * 0.5))
        cand_skills = job_required[:overlap_count]
        job_exp = rng.uniform(6.0, 12.0)
        cand_exp = job_exp - rng.uniform(5.5, 9.0)
        seniority = rng.choice(_SENIORITY_LEVELS)
        semantic = rng.uniform(0.2, 0.5)
    else:
        # Seniority mismatch >=2 levels
        overlap_count = max(1, int(len(job_required) * 0.6))
        cand_skills = job_required[:overlap_count]
        job_exp = rng.uniform(1.0, 8.0)
        cand_exp = job_exp + rng.uniform(-0.5, 0.5)
        job_seniority = rng.choice([3, 4, 5])
        seniority = max(1, job_seniority - rng.randint(2, 3))
        semantic = rng.uniform(0.2, 0.55)

    job_seniority_val = seniority if neg_type != "seniority" else job_seniority  # type: ignore[possibly-undefined]
    edu = rng.choice(_EDUCATION_LEVELS)

    candidate = {
        "skills": list(set(cand_skills)),
        "total_experience": max(0.0, cand_exp),
        "seniority_level": seniority,
        "education_level": edu,
        "education_field": "cs",
    }
    job = {
        "required_skills": job_required,
        "preferred_skills": job_preferred,
        "min_experience": job_exp,
        "seniority_level": job_seniority_val,
        "education_required": edu,
    }
    return candidate, job, semantic


def generate_synthetic_dataset(count: int = 10_000, seed: int = 42) -> list[dict[str, Any]]:
    """Generate `count` labeled rows using build_feature_vector for train/serve parity.

    Returns list of dicts with keys: features_snapshot (dict), label (int), source='synthetic'.
    """
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    rows: list[dict[str, Any]] = []
    half = count // 2
    pos_count = half
    neg_count = count - half

    # Use negative IDs so synthetic rows never clash with real candidates/jobs
    row_idx = 0

    for _ in range(pos_count):
        candidate, job, semantic = _make_positive_pair(rng)
        label = 1
        if np_rng.random() < _NOISE_RATE:
            label = 0
        f_vec = build_feature_vector(candidate, job, semantic)
        rows.append({
            "label": label,
            "features_snapshot": {n: float(v) for n, v in zip(FEATURE_NAMES, f_vec)},
            "source": "synthetic",
            "consumed_in_train": False,
            "candidate_id": -(row_idx + 1),
            "job_id": -(row_idx + 1),
            "recruiter_id": 0,
        })
        row_idx += 1

    for _ in range(neg_count):
        candidate, job, semantic = _make_negative_pair(rng)
        label = 0
        if np_rng.random() < _NOISE_RATE:
            label = 1
        f_vec = build_feature_vector(candidate, job, semantic)
        rows.append({
            "label": label,
            "features_snapshot": {n: float(v) for n, v in zip(FEATURE_NAMES, f_vec)},
            "source": "synthetic",
            "consumed_in_train": False,
            "candidate_id": -(row_idx + 1),
            "job_id": -(row_idx + 1),
            "recruiter_id": 0,
        })
        row_idx += 1

    # Shuffle to avoid ordering bias
    rng.shuffle(rows)
    return rows
