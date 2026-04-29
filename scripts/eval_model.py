import argparse
import asyncio
import sys
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings
from app.ml.registry import ModelRegistry
from app.db.session import async_session_maker
from app.db.repositories.feedback import get_all_feedback_for_training
from app.ml.training import _build_matrices, _precision_at_k, _ndcg_at_k, _tune_threshold
from sklearn.metrics import roc_auc_score


async def main(version: str, tune_threshold: bool) -> None:
    registry = ModelRegistry(settings.model_registry_path)

    if version == "active":
        try:
            version = registry.get_active_version()
            print("[eval] Using active version: " + version)
        except FileNotFoundError:
            print("[eval] ERROR: No active version found.")
            sys.exit(1)

    versions = registry.list_versions()
    meta = next((v for v in versions if v["version"] == version), None)
    if not meta:
        print("[eval] ERROR: Version " + version + " not found in registry.")
        sys.exit(1)

    weights_path = meta["weights_path"]
    print("[eval] Loading model from " + weights_path + "...")
    model = joblib.load(weights_path)

    print("[eval] Fetching feedback data from DB...")
    async with async_session_maker() as db:
        rows = await get_all_feedback_for_training(db)

    if not rows:
        print("[eval] ERROR: No feedback data found in DB.")
        sys.exit(1)

    X, y, _ = _build_matrices(rows)
    print("[eval] Evaluating on " + str(len(X)) + " rows...")

    y_prob = model.predict_proba(X)[:, 1]
    auc = float(roc_auc_score(y, y_prob)) if len(np.unique(y)) > 1 else 0.5
    p10 = _precision_at_k(y, y_prob, k=min(10, len(y)))
    ndcg10 = _ndcg_at_k(y, y_prob, k=min(10, len(y)))

    print("[eval] Results for " + version + ":")
    print("  AUC          : " + str(round(auc, 4)))
    print("  Precision@10 : " + str(round(p10, 4)))
    print("  NDCG@10      : " + str(round(ndcg10, 4)))
    stored_metrics = meta.get("metrics", {})
    print("  Stored Metrics: " + str(stored_metrics))

    if tune_threshold:
        print("[eval] Running threshold sweep (target P@10=" + str(settings.target_precision_at_10) + ")...")
        chosen_t, achieved_p10 = _tune_threshold(y, y_prob, settings.target_precision_at_10)
        print("  Chosen threshold      : " + str(round(chosen_t, 4)))
        print("  Achieved P@10 at that : " + str(round(achieved_p10, 4)))

        registry.update_version_metrics(version, {
            "confidence_threshold": round(chosen_t, 4),
            "threshold_precision_at_10": round(achieved_p10, 4),
        })
        print("[eval] Updated " + version + ".json with confidence_threshold=" + str(round(chosen_t, 4)))

        try:
            from sqlalchemy import update
            from app.db.models import ModelVersion
            async with async_session_maker() as db:
                new_metrics = dict(meta.get("metrics", {}))
                new_metrics["confidence_threshold"] = round(chosen_t, 4)
                new_metrics["threshold_precision_at_10"] = round(achieved_p10, 4)
                await db.execute(
                    update(ModelVersion)
                    .where(ModelVersion.version == version)
                    .values(metrics=new_metrics)
                )
                await db.commit()
            print("[eval] Updated model_versions DB row for " + version)
        except Exception as exc:
            print("[eval] WARNING: Could not update DB row: " + str(exc))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a model version offline.")
    parser.add_argument(
        "--version", type=str, default="active",
        help="Model version (e.g. v1_20260426_204821) or active"
    )
    parser.add_argument(
        "--tune-threshold", action="store_true",
        help="Run threshold sweep and write confidence_threshold back to version metadata"
    )
    args = parser.parse_args()
    asyncio.run(main(args.version, args.tune_threshold))
