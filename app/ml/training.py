"""Retraining job logic.

Reads feedback rows, applies sample weights (real x10 over synthetic),
fits XGBClassifier, evaluates AUC + P@10 + NDCG@10 on a holdout slice,
writes new version to model registry, activates if metrics pass threshold.
"""

from __future__ import annotations

import datetime
import logging
import os
from pathlib import Path
from typing import Any, Optional
from sqlalchemy.ext.asyncio import AsyncSession

import joblib
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

from app.config import settings
from app.ml.registry import ModelRegistry

logger = logging.getLogger(__name__)

_FEATURE_NAMES = [
    "skill_overlap",
    "experience_gap",
    "seniority_alignment",
    "education_level_diff",
    "education_field_match",
    "semantic_similarity",
]
_REAL_WEIGHT = 10.0
_SYNTHETIC_WEIGHT = 1.0
_AUC_THRESHOLD = 0.70


def _precision_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int = 10) -> float:
    top_k = np.argsort(y_score)[::-1][:k]
    return float(y_true[top_k].mean())


def _ndcg_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int = 10) -> float:
    top_k = np.argsort(y_score)[::-1][:k]
    gains = y_true[top_k]
    discounts = np.log2(np.arange(2, len(top_k) + 2))
    dcg = float((gains / discounts).sum())
    ideal = np.sort(y_true)[::-1][:k]
    idcg = float((ideal / np.log2(np.arange(2, len(ideal) + 2))).sum())
    return dcg / idcg if idcg > 0 else 0.0


def _tune_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    target_p10: float,
) -> tuple[float, float]:
    """Sweep thresholds 0.30..0.90 ascending; pick the lowest meeting target P@10.

    Returns (chosen_threshold, achieved_p10_at_that_threshold).
    Falls back to the threshold that maximises P@10 when none meets the target.
    """
    thresholds = [round(float(t), 2) for t in np.arange(0.30, 0.95, 0.05)]
    best_fallback_t = 0.5
    best_fallback_p10 = 0.0

    for t in thresholds:
        mask = y_score >= t
        n = int(mask.sum())
        if n == 0:
            continue
        p10 = _precision_at_k(y_true[mask], y_score[mask], k=min(10, n))
        if p10 > best_fallback_p10:
            best_fallback_p10 = p10
            best_fallback_t = t
        if p10 >= target_p10:
            return t, p10  # lowest threshold that achieves target (ascending sweep)

    logger.warning(
        "No threshold in [0.30, 0.90] achieved target P@10=%.2f; "
        "using fallback threshold=%.2f (P@10=%.2f)",
        target_p10,
        best_fallback_t,
        best_fallback_p10,
    )
    return best_fallback_t, best_fallback_p10


def _build_matrices(
    rows: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract X, y, sample_weights from feedback rows."""
    X, y, w = [], [], []
    for row in rows:
        snap = row.get("features_snapshot") or {}
        if not snap:
            continue
        try:
            vec = [float(snap.get(f, 0.0)) for f in _FEATURE_NAMES]
        except (TypeError, ValueError):
            continue
        X.append(vec)
        y.append(int(row["label"]))
        w.append(_REAL_WEIGHT if row.get("source") == "recruiter" else _SYNTHETIC_WEIGHT)
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32), np.array(w, dtype=np.float32)


async def run_training_from_rows(rows: list[dict[str, Any]], db: Optional[AsyncSession] = None) -> dict[str, Any]:
    """Train XGBClassifier on *rows* and save to registry. Returns metrics dict."""
    import xgboost as xgb
    from sklearn.metrics import roc_auc_score
    import asyncio

    X, y, sample_weights = _build_matrices(rows)
    if len(X) < 20:
        raise ValueError(f"Not enough training rows: {len(X)}")

    # Stratified 80/20 split
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(sss.split(X, y))
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    w_train = sample_weights[train_idx]

    model = xgb.XGBClassifier(
        objective="binary:logistic",
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
    )
    # Run fit in a thread pool as it's CPU intensive
    await asyncio.to_thread(model.fit, X_train, y_train, sample_weight=w_train)

    y_prob = model.predict_proba(X_test)[:, 1]
    auc = float(roc_auc_score(y_test, y_prob)) if len(np.unique(y_test)) > 1 else 0.5
    p10 = _precision_at_k(y_test, y_prob, k=min(10, len(y_test)))
    ndcg10 = _ndcg_at_k(y_test, y_prob, k=min(10, len(y_test)))

    # Threshold tuning on holdout slice
    conf_threshold, threshold_p10 = _tune_threshold(
        y_test, y_prob, settings.target_precision_at_10
    )

    metrics = {
        "auc": round(auc, 4),
        "precision_at_10": round(p10, 4),
        "ndcg_at_10": round(ndcg10, 4),
        "confidence_threshold": round(conf_threshold, 4),
        "threshold_precision_at_10": round(threshold_p10, 4),
    }

    # Versioning
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
    version = f"v1_{ts}"
    registry_dir = Path(settings.model_registry_path)
    registry_dir.mkdir(parents=True, exist_ok=True)
    weights_path = str(registry_dir / f"{version}.pkl")
    joblib.dump(model, weights_path)

    registry = ModelRegistry(settings.model_registry_path)
    real_count = sum(1 for r in rows if r.get("source") == "recruiter")
    synth_count = len(rows) - real_count
    synthetic_ratio = round(synth_count / max(1, len(rows)), 2)
    
    await registry.save_version(
        version=version,
        weights_path=weights_path,
        metrics=metrics,
        trained_on_count=len(rows),
        synthetic_ratio=synthetic_ratio,
        db=db
    )

    # Regression guard
    activated = False
    try:
        active_version = registry.get_active_version()
        # Find active version metadata in list_versions
        versions = registry.list_versions()
        active_meta = next((v for v in versions if v["version"] == active_version), None)
        
        if active_meta:
            old_ndcg = active_meta["metrics"].get("ndcg_at_10", 0.0)
            if ndcg10 >= old_ndcg - settings.regression_tolerance:
                await registry.activate(version, db=db)
                activated = True
            else:
                metrics["tags"] = ["regressed"]
                # Update DB with tags if needed? save_version already inserted it.
                # We could update the row but for now just logging.
                logger.warning("Regression detected: ndcg=%.4f < prev=%.4f - tol=%.4f; new model NOT activated", ndcg10, old_ndcg, settings.regression_tolerance)
        else:
            # No active model yet (first time)
            if auc >= _AUC_THRESHOLD:
                await registry.activate(version, db=db)
                activated = True
    except FileNotFoundError:
        # No active model pointer yet
        if auc >= _AUC_THRESHOLD:
            await registry.activate(version, db=db)
            activated = True

    return {
        "version": version,
        "metrics": metrics,
        "activated": activated,
        "trained_on_count": len(rows),
        "synthetic_ratio": synthetic_ratio,
    }


async def run_training() -> dict[str, Any]:
    """Retraining entry point: pulls unconsumed feedback from DB and trains."""
    from app.db.session import async_session_maker
    from app.db.repositories.feedback import get_all_feedback_for_training, mark_consumed
    
    async with async_session_maker() as db:
        rows = await get_all_feedback_for_training(db)
        # Filters rows where consumed_in_train=False
        unconsumed = [r for r in rows if not r.get("consumed_in_train")]
        
        if not unconsumed:
            return {"status": "no_data"}
            
        result = await run_training_from_rows(unconsumed, db=db)
        
        if result["activated"]:
            await mark_consumed(db, [r["id"] for r in unconsumed])
            
        return result
