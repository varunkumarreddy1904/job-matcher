"""Unit tests for training logic."""

import asyncio
import pytest
import numpy as np

from app.ml.synthetic_data import generate_synthetic_dataset
from app.ml.training import _build_matrices, _precision_at_k, _ndcg_at_k


def test_build_matrices_filters_empty_snapshots():
    rows = [
        {"label": 1, "features_snapshot": None, "source": "synthetic"},
        {"label": 0, "features_snapshot": {}, "source": "synthetic"},
        {
            "label": 1,
            "source": "recruiter",
            "features_snapshot": {
                "skill_overlap": 0.9, "experience_gap": 0.0,
                "seniority_alignment": 0.0, "education_level_diff": 0.0,
                "education_field_match": 1.0, "semantic_similarity": 0.85,
            },
        },
    ]
    X, y, w = _build_matrices(rows)
    assert len(X) == 1
    assert y[0] == 1
    assert w[0] == 10.0  # recruiter weight


def test_precision_at_k():
    y_true = np.array([1, 0, 1, 0, 1])
    y_score = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    p3 = _precision_at_k(y_true, y_score, k=3)
    assert p3 == pytest.approx(2 / 3, abs=1e-6)


def test_ndcg_at_k_perfect():
    y_true = np.array([1, 0, 0])
    y_score = np.array([0.9, 0.5, 0.1])
    ndcg = _ndcg_at_k(y_true, y_score, k=3)
    assert ndcg == pytest.approx(1.0, abs=1e-6)


def test_run_training_produces_metrics(tmp_path, monkeypatch):
    """Run training synchronously to avoid event-loop scope issues."""
    monkeypatch.setattr("app.ml.training.settings.model_registry_path", str(tmp_path))
    monkeypatch.setattr("app.ml.training.settings.target_precision_at_10", 0.7)
    monkeypatch.setattr("app.ml.training.settings.regression_tolerance", 0.02)

    rows = generate_synthetic_dataset(count=500, seed=0)
    from app.ml.training import run_training_from_rows

    result = asyncio.run(run_training_from_rows(rows))

    assert "auc" in result["metrics"]
    assert 0.0 <= result["metrics"]["auc"] <= 1.0
    assert result["trained_on_count"] == 500
    assert result["version"].startswith("v1_")
    assert "confidence_threshold" in result["metrics"]
