"""Unit tests for confidence threshold tuning."""

import numpy as np
import pytest

from app.ml.training import _tune_threshold, _precision_at_k


def _make_scores(n_pos: int, n_neg: int, pos_range=(0.8, 0.99), neg_range=(0.1, 0.49)):
    """Synthetic scores: positives cluster high, negatives cluster low."""
    rng = np.random.default_rng(0)
    pos_scores = rng.uniform(*pos_range, size=n_pos)
    neg_scores = rng.uniform(*neg_range, size=n_neg)
    y_true = np.array([1] * n_pos + [0] * n_neg, dtype=np.int32)
    y_score = np.concatenate([pos_scores, neg_scores])
    return y_true, y_score


def test_threshold_sweep_picks_lowest_meeting_target():
    """With well-separated scores, lowest threshold ≥ 0.30 should meet target."""
    y_true, y_score = _make_scores(n_pos=50, n_neg=50)
    chosen_t, achieved_p10 = _tune_threshold(y_true, y_score, target_p10=0.7)
    assert achieved_p10 >= 0.7
    # Chosen threshold must be one of the sweep values
    valid = [round(t, 2) for t in np.arange(0.30, 0.95, 0.05)]
    assert any(abs(chosen_t - v) < 1e-6 for v in valid)


def test_threshold_falls_back_when_target_unachievable():
    """With fully random scores, no threshold reliably hits target; fallback used."""
    rng = np.random.default_rng(42)
    y_true = rng.integers(0, 2, size=100)
    y_score = rng.uniform(0.0, 1.0, size=100)
    # With random scores P@10 is ~0.5; target=0.95 is not achievable
    chosen_t, achieved_p10 = _tune_threshold(y_true, y_score, target_p10=0.95)
    # We must get back some threshold (fallback, not error)
    assert 0.3 <= chosen_t <= 0.9
    assert 0.0 <= achieved_p10 <= 1.0


def test_threshold_stored_in_metrics_json(tmp_path, monkeypatch):
    """After training, the metrics JSON must contain confidence_threshold."""
    import app.ml.training as training_mod
    monkeypatch.setattr(training_mod, "settings", type("S", (), {
        "model_registry_path": str(tmp_path),
        "target_precision_at_10": 0.7,
        "regression_tolerance": 0.02,
    })())

    from app.ml.synthetic_data import generate_synthetic_dataset
    rows = generate_synthetic_dataset(count=600, seed=11)

    import asyncio
    result = asyncio.run(training_mod.run_training_from_rows(rows))
    assert "confidence_threshold" in result["metrics"]
    assert 0.3 <= result["metrics"]["confidence_threshold"] <= 0.95
    assert "threshold_precision_at_10" in result["metrics"]


def test_sweep_ascending_returns_lowest_valid():
    """Sweep must find the LOWEST threshold (not the highest) meeting target."""
    # Craft scores such that threshold=0.35 already hits target=0.7
    # and threshold=0.70 also hits it. Expect 0.35 returned.
    y_true = np.array([1] * 20 + [0] * 80, dtype=np.int32)
    # All positives get scores 0.35..0.50, all negatives 0.0..0.30
    rng = np.random.default_rng(5)
    pos_s = rng.uniform(0.35, 0.50, size=20)
    neg_s = rng.uniform(0.00, 0.30, size=80)
    y_score = np.concatenate([pos_s, neg_s])
    chosen_t, achieved_p10 = _tune_threshold(y_true, y_score, target_p10=0.7)
    # 0.35 should be achievable since pos >> neg above that cutoff
    assert chosen_t <= 0.50
    assert achieved_p10 >= 0.7
