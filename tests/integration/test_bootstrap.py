"""Integration test: synthetic data generation + training pipeline (no real DB)."""

import pytest

from app.ml.synthetic_data import generate_synthetic_dataset
from app.ml.training import run_training_from_rows
from app.ml.registry import ModelRegistry


@pytest.mark.asyncio
async def test_full_bootstrap_pipeline(tmp_path):
    """End-to-end: generate data, train, register, activate, load path."""
    rows = generate_synthetic_dataset(count=400, seed=7)
    assert len(rows) == 400

    import app.ml.training as training_mod
    original_path = training_mod.settings.model_registry_path
    training_mod.settings.model_registry_path = str(tmp_path)
    try:
        result = await run_training_from_rows(rows)
    finally:
        training_mod.settings.model_registry_path = original_path

    assert result["trained_on_count"] == 400
    metrics = result["metrics"]
    assert "auc" in metrics and "precision_at_10" in metrics and "ndcg_at_10" in metrics

    if result["activated"]:
        registry = ModelRegistry(str(tmp_path))
        active_version = registry.get_active_version()
        assert active_version == result["version"]
        weights_path = registry.get_active_path()
        assert weights_path.endswith(".pkl")

        import os
        assert os.path.exists(weights_path)


@pytest.mark.asyncio
async def test_registry_list_versions(tmp_path):
    rows = generate_synthetic_dataset(count=200, seed=8)

    import app.ml.training as training_mod
    original_path = training_mod.settings.model_registry_path
    training_mod.settings.model_registry_path = str(tmp_path)
    try:
        await run_training_from_rows(rows)
    finally:
        training_mod.settings.model_registry_path = original_path

    registry = ModelRegistry(str(tmp_path))
    versions = registry.list_versions()
    assert len(versions) >= 1
    assert "version" in versions[0]
    assert "metrics" in versions[0]


@pytest.mark.asyncio
async def test_ranker_loads_after_training(tmp_path, monkeypatch):
    """Ranker should load the model from registry after training."""
    import app.ml.training as training_mod
    monkeypatch.setattr(training_mod, "settings", type("S", (), {
        "model_registry_path": str(tmp_path),
        "target_precision_at_10": 0.7,
        "regression_tolerance": 0.02,
    })())

    rows = generate_synthetic_dataset(count=300, seed=9)
    result = await run_training_from_rows(rows)

    if not result["activated"]:
        pytest.skip("Model did not meet AUC threshold; skipping ranker load test")

    import app.engine.ranker as ranker_mod
    monkeypatch.setattr(ranker_mod.settings, "model_registry_path", str(tmp_path))

    from app.engine.ranker import XGBoostRanker
    r = XGBoostRanker()
    assert r.is_loaded
    assert r.model_version == result["version"]
