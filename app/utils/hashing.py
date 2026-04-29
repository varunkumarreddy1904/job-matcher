"""JD canonicalisation and SHA-256 hashing for cache keys."""


import hashlib
import re

def canonicalize_jd(text: str) -> str:
    """Normalise whitespace and case so minor formatting differences hit the same cache key."""
    s = re.sub(r'\s+', ' ', text)
    return s.strip().lower()

def hash_job_description(text: str) -> str:
    """Return the 64-char hex SHA-256 of the canonicalised JD text."""
    canon = canonicalize_jd(text)
    return hashlib.sha256(canon.encode('utf-8')).hexdigest()
