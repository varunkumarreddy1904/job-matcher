from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.schemas import CandidateMatch, MatchResponse
from app.config import settings
from app.core.cache import lru_cache
from app.db.repositories.cache import CacheRepository
from app.db.repositories.candidates import CandidatesRepository
from app.engine.embeddings import EmbeddingService
from app.engine.features import FEATURE_NAMES, build_feature_vector
from app.engine.parser import parse_job_description
from app.engine.ranker import ModelNotLoadedError, ranker
from app.engine.retrieval import faiss_manager


def _build_entry(
    cid: int,
    full_name: str,
    score: float,
    f_vec: np.ndarray,
    reason: str | None = None,
) -> dict[str, Any]:
    return {
        "candidate_id": cid,
        "full_name": full_name,
        "score": round(float(score), 6),
        "features": {name: float(val) for name, val in zip(FEATURE_NAMES, f_vec)},
        "reason": reason,
    }


def _response_from_cache(payload: dict[str, Any], version: str | None) -> MatchResponse:
    return MatchResponse(
        high_confidence_matches=payload["high_confidence_matches"],
        low_confidence_matches=payload["low_confidence_matches"],
        model_version=version,
        threshold_used=payload["threshold_used"],
        total_candidates_evaluated=payload["total_candidates_evaluated"],
        cached=True,
    )


class MatchingPipeline:
    def __init__(self, db: AsyncSession):
        self.db = db
        self.candidates_repo = CandidatesRepository(db)
        self.cache_repo = CacheRepository(db)

    async def match(self, job_description_text: str, top_k: int = 10) -> MatchResponse:
        jd_hash = hashlib.sha256(job_description_text.encode("utf-8")).hexdigest()
        active_version = ranker.model_version
        threshold = ranker.confidence_threshold

        # --- LRU cache ---
        lru_key = f"{jd_hash}:{active_version}"
        lru_hit = lru_cache.get(lru_key)
        if lru_hit is not None:
            return _response_from_cache(lru_hit, active_version)

        # --- DB cache ---
        db_hit = await self.cache_repo.get_by_hash(jd_hash, active_version)
        if db_hit is not None:
            lru_cache.put(lru_key, db_hit)
            return _response_from_cache(db_hit, active_version)

        # --- Pipeline execution ---
        parsed_job = parse_job_description(job_description_text)

        if faiss_manager.size() == 0:
            return MatchResponse(
                model_version=active_version,
                threshold_used=threshold,
                total_candidates_evaluated=0,
            )

        embedding_service = EmbeddingService()
        job_emb = embedding_service.embed(job_description_text)

        search_results = faiss_manager.search(job_emb, k=min(50, faiss_manager.size()))
        candidate_ids = [res[0] for res in search_results]
        sim_scores = {res[0]: res[1] for res in search_results}

        if not candidate_ids:
            return MatchResponse(
                model_version=active_version,
                threshold_used=threshold,
                total_candidates_evaluated=0,
            )

        candidates = await self.candidates_repo.get_by_embedding_ids(candidate_ids)
        cand_dict = {c.id: c for c in candidates}
        job_dict = parsed_job.model_dump()

        # Build feature matrix for all retrieved candidates
        feature_vectors: dict[int, np.ndarray] = {}
        for cid in candidate_ids:
            if cid not in cand_dict:
                continue
            cand = cand_dict[cid]
            cand_data = {
                "skills": cand.skills,
                "total_experience": float(cand.total_experience) if cand.total_experience is not None else 0.0,
                "seniority_level": cand.seniority_level,
                "education_level": cand.education_level,
                "education_field": cand.education_field,
            }
            feature_vectors[cid] = build_feature_vector(cand_data, job_dict, sim_scores[cid])

        if not feature_vectors:
            return MatchResponse(
                model_version=active_version,
                threshold_used=threshold,
                total_candidates_evaluated=0,
            )

        valid_ids = list(feature_vectors.keys())
        feature_matrix = np.vstack([feature_vectors[cid] for cid in valid_ids])

        # Score all candidates
        scores = ranker.predict(feature_matrix)

        # Sort descending
        all_scored = sorted(
            zip(valid_ids, scores.tolist()),
            key=lambda x: x[1],
            reverse=True,
        )
        total_evaluated = len(all_scored)

        # Partition by confidence threshold
        high_conf: list[dict[str, Any]] = []
        low_conf: list[dict[str, Any]] = []
        for cid, score in all_scored:
            cand = cand_dict[cid]
            if score >= threshold:
                if len(high_conf) < top_k:
                    high_conf.append(_build_entry(cid, cand.full_name, score, feature_vectors[cid]))
            else:
                if len(low_conf) < top_k:
                    low_conf.append(
                        _build_entry(cid, cand.full_name, score, feature_vectors[cid],
                                     reason="below_confidence_threshold")
                    )

        # Cache the result
        cache_payload: dict[str, Any] = {
            "high_confidence_matches": high_conf,
            "low_confidence_matches": low_conf,
            "threshold_used": threshold,
            "total_candidates_evaluated": total_evaluated,
        }
        await self.cache_repo.upsert(
            jd_hash, cache_payload, active_version, settings.cache_ttl_seconds
        )
        lru_cache.put(lru_key, cache_payload)

        return MatchResponse(
            high_confidence_matches=high_conf,
            low_confidence_matches=low_conf,
            model_version=active_version,
            threshold_used=threshold,
            total_candidates_evaluated=total_evaluated,
            cached=False,
        )
