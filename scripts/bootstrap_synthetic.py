"""Generate synthetic training data and train the v1 XGBoost model.

Usage:
    python scripts/bootstrap_synthetic.py [--count 20000] [--seed 42] [--force]

--force: delete all existing synthetic rows before inserting new ones.
Idempotent by default: if a trained model version already exists and --force
is not given, the script exits early after reporting current status.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

# Make sure the project root is on sys.path when run directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


async def main(count: int, seed: int, force: bool) -> None:
    import sqlalchemy as sa
    from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
    from sqlalchemy.orm import sessionmaker

    from app.config import settings
    from app.ml.registry import ModelRegistry
    from app.ml.synthetic_data import generate_synthetic_dataset
    from app.ml.training import run_training_from_rows
    from app.db.repositories.feedback import bulk_insert_feedback

    engine = create_async_engine(settings.database_url, echo=False)
    AsyncSessionLocal = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    registry = ModelRegistry(settings.model_registry_path)

    # Idempotency check
    if not force:
        try:
            version = registry.get_active_version()
            print(f"[bootstrap] Active model already exists: {version}. Use --force to retrain.")
            await engine.dispose()
            return
        except FileNotFoundError:
            pass

    async with AsyncSessionLocal() as db:
        if force:
            from app.db.models import Feedback
            await db.execute(
                sa.delete(Feedback).where(Feedback.source == "synthetic")
            )
            await db.commit()
            print("[bootstrap] Cleared existing synthetic rows.")

        print(f"[bootstrap] Generating {count} synthetic rows (seed={seed})...")
        rows = generate_synthetic_dataset(count=count, seed=seed)
        print(f"[bootstrap] Inserting {len(rows)} rows into feedback table...")
        inserted = await bulk_insert_feedback(db, rows)
        print(f"[bootstrap] Inserted {inserted} feedback rows.")

    print("[bootstrap] Training XGBoost model...")
    async with AsyncSessionLocal() as db:
        result = await run_training_from_rows(rows, db=db)
    print(
        f"[bootstrap] Training complete.\n"
        f"  version         : {result['version']}\n"
        f"  AUC             : {result['metrics']['auc']}\n"
        f"  Precision@10    : {result['metrics']['precision_at_10']}\n"
        f"  NDCG@10         : {result['metrics']['ndcg_at_10']}\n"
        f"  trained_on_count: {result['trained_on_count']}\n"
        f"  synthetic_ratio : {result['synthetic_ratio']}\n"
        f"  activated       : {result['activated']}"
    )

    if not result["activated"]:
        print(
            f"[bootstrap] WARNING: model NOT activated — AUC {result['metrics']['auc']} "
            f"below threshold 0.70."
        )
        sys.exit(1)

    await engine.dispose()
    print("[bootstrap] Done. Ranker will load the new model on next startup (or call ranker.reload()).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bootstrap synthetic training data.")
    parser.add_argument("--count", type=int, default=20_000, help="Synthetic rows to generate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--force", action="store_true", help="Overwrite existing synthetic rows and model")
    args = parser.parse_args()
    asyncio.run(main(args.count, args.seed, args.force))
