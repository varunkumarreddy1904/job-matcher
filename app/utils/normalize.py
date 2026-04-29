"""Skill aliasing, title parsing, and ordinal-level mapping."""

SKILL_ALIASES: dict[str, str] = {
    "js": "javascript",
    "py": "python",
    "ts": "typescript",
    "k8s": "kubernetes",
    "ml": "machine learning",
}

SENIORITY_MAP: dict[str, int] = {
    "intern": 0,
    "junior": 1,
    "mid": 2,
    "senior": 3,
    "staff": 4,
    "principal": 5,
}


def normalize_skill(skill: str) -> str:
    """Lowercase, strip, and alias-resolve a single skill token."""
    s = skill.strip().lower()
    return SKILL_ALIASES.get(s, s)


def normalize_skills(skills: list[str]) -> list[str]:
    """Normalise a list of skill tokens."""
    return list({normalize_skill(s) for s in skills if s.strip()})


def title_to_seniority(title: str) -> int:
    """Map a job title string to an ordinal seniority level (0-5)."""
    t = title.lower()
    if "principal" in t:
        return 5
    if "staff" in t:
        return 4
    if "senior" in t or "snr" in t:
        return 3
    if "mid" in t or "intermediate" in t:
        return 2
    if "junior" in t or "jnr" in t:
        return 1
    if "intern" in t:
        return 0
    return 2  # Default to mid-level if unspecified
