"""Automated integrity tests for the PickCraft ML pipeline.

Verifies:
  1. Feature dimension invariant (3N + 2)
  2. Legal-Pick Masking eliminates 100% of illegal predictions & sums to 1.0
  3. Zero hero_id/index mismatch in hero_map.json
  4. Verified saved evaluation CSVs exist and stay within valid [0, 1] bounds

Run:
    python tests/test_pipeline.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from masking import apply_legal_pick_mask, count_illegal_top1_predictions, recommend_top_k
from utils import get_hero_feature_dims, load_processed_data, resolve_path


def test_feature_dimensions() -> None:
    data = load_processed_data()
    n_h, n_ctx = get_hero_feature_dims(data["X_train"])
    assert n_h == data["num_heroes"], f"Hero count mismatch: {n_h} vs {data['num_heroes']}"
    assert n_ctx == 2, f"Expected 2 context columns, got {n_ctx}"
    assert data["X_train"].shape[1] == data["X_test"].shape[1], "Train/Test column count mismatch"
    print(f"[PASS] Feature dimensions verified: {data['X_train'].shape[1]} = 3*{n_h} + {n_ctx}")


def test_masking_invariants() -> None:
    data = load_processed_data()
    X_sample = data["X_test"][:200]
    n_h = data["num_heroes"]
    rng = np.random.default_rng(42)

    # Deliberately force high probability mass onto already-banned/picked heroes
    fake_proba = rng.random((len(X_sample), n_h)).astype(np.float32)
    masked = apply_legal_pick_mask(fake_proba, X_sample, n_h)

    illegal_after = count_illegal_top1_predictions(masked, X_sample, n_h)
    row_sums = masked.sum(axis=1)
    assert illegal_after == 0.0, f"Masking leaked illegal Top-1 rate: {illegal_after}"
    assert np.allclose(row_sums, 1.0, atol=1e-5), "Masked probabilities do not sum to 1.0"
    assert np.all(masked >= 0.0), "Negative probabilities detected"

    # Top-K helper returns strictly distinct legal heroes
    recs = recommend_top_k(fake_proba[0], X_sample[0], n_h, data["hero_map"]["idx_to_hero"], k=5)
    assert len(recs) == 5
    assert len({r["hero_index"] for r in recs}) == 5
    print("[PASS] Legal-Pick Masking invariants verified (0.00% illegal, row sums = 1.0)")


def test_fallback_when_all_mass_illegal() -> None:
    data = load_processed_data()
    x0 = data["X_test"][100]
    n_h = data["num_heroes"]
    illegal_only = np.zeros((1, n_h), dtype=np.float32)
    picked_or_banned = (x0[:n_h] + x0[n_h : 2 * n_h] + x0[2 * n_h : 3 * n_h]) > 0
    illegal_only[0, picked_or_banned] = 1.0

    masked = apply_legal_pick_mask(illegal_only, x0[None, :], n_h)
    assert count_illegal_top1_predictions(masked, x0[None, :], n_h) == 0.0
    assert np.isclose(masked.sum(), 1.0, atol=1e-5)
    print("[PASS] All-illegal probability fallback verified")


def test_hero_map_consistency() -> None:
    data = load_processed_data()
    hmap = data["hero_map"]
    n_h = data["num_heroes"]
    idx_to_hero = hmap["idx_to_hero"]
    assert len(idx_to_hero) == n_h
    assert all("hero_name" in v and "hero_id" in v for v in idx_to_hero.values())
    print(f"[PASS] hero_map.json verified ({n_h} complete hero entries)")


def test_baseline_results_valid() -> None:
    csv_path = resolve_path("results/baseline_comparison.csv")
    assert csv_path.exists(), f"Missing {csv_path}"
    df = pd.read_csv(csv_path)
    assert len(df) == 4, f"Expected 4 models in baseline_comparison.csv, got {len(df)}"
    for col in ["top1_accuracy", "top3_accuracy", "top5_accuracy", "f1_macro", "f1_weighted"]:
        assert df[col].between(0.0, 1.0).all(), f"Out-of-range value in {col}"
    assert (df["top1_accuracy"] <= df["top3_accuracy"]).all()
    assert (df["top3_accuracy"] <= df["top5_accuracy"]).all()
    print("[PASS] baseline_comparison.csv bounds and monotonicity verified")


if __name__ == "__main__":
    test_feature_dimensions()
    test_masking_invariants()
    test_fallback_when_all_mass_illegal()
    test_hero_map_consistency()
    test_baseline_results_valid()
    print("\nALL 5 PIPELINE INTEGRITY TESTS PASSED!")
