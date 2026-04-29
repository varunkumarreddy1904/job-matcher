"""Unit tests for synthetic data generation."""

import pytest

from app.ml.synthetic_data import generate_synthetic_dataset


def test_generate_correct_count():
    rows = generate_synthetic_dataset(count=100, seed=0)
    assert len(rows) == 100


def test_labels_are_binary():
    rows = generate_synthetic_dataset(count=200, seed=1)
    labels = {r["label"] for r in rows}
    assert labels <= {0, 1}


def test_features_snapshot_has_all_keys():
    expected_keys = {
        "skill_overlap",
        "experience_gap",
        "seniority_alignment",
        "education_level_diff",
        "education_field_match",
        "semantic_similarity",
    }
    rows = generate_synthetic_dataset(count=50, seed=2)
    for row in rows:
        assert expected_keys == set(row["features_snapshot"].keys()), (
            f"Missing keys in row: {set(row['features_snapshot'].keys())}"
        )


def test_roughly_balanced_labels():
    rows = generate_synthetic_dataset(count=1000, seed=3)
    pos = sum(r["label"] for r in rows)
    neg = len(rows) - pos
    # With 5% noise the split should stay roughly 50/50 (allow ±15%)
    assert 350 < pos < 650, f"Unexpected positive count: {pos}"
    assert 350 < neg < 650, f"Unexpected negative count: {neg}"


def test_source_is_synthetic():
    rows = generate_synthetic_dataset(count=20, seed=4)
    for row in rows:
        assert row["source"] == "synthetic"


def test_deterministic_with_same_seed():
    rows_a = generate_synthetic_dataset(count=50, seed=99)
    rows_b = generate_synthetic_dataset(count=50, seed=99)
    for a, b in zip(rows_a, rows_b):
        assert a["label"] == b["label"]
        assert a["features_snapshot"] == b["features_snapshot"]
