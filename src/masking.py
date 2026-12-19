"""Legal-Pick Masking for draft next-pick prediction.

Owner: Mahamuda Afroz (0112330106) — branch: logreg_0112330106

In a real MOBA draft, a hero that has already been picked (by either team)
or banned CANNOT be picked again. Raw classifiers assign non-zero probability
to unavailable heroes; masking zeroes those entries and renormalizes.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np


def build_unavailable_mask(X: np.ndarray, num_heroes: int) -> np.ndarray:
    """Return boolean mask of shape (n_samples, num_heroes) where True = illegal.

    Assumes feature layout: [allied_picks (N), enemy_picks (N), bans (N), side, pick_step].
    """
    ally = X[:, :num_heroes]
    enemy = X[:, num_heroes : 2 * num_heroes]
    banned = X[:, 2 * num_heroes : 3 * num_heroes]
    return (ally + enemy + banned) > 0


def apply_legal_pick_mask(
    proba: np.ndarray,
    X: np.ndarray,
    num_heroes: int,
    eps: float = 1e-12,
) -> np.ndarray:
    """Zero out probabilities of banned/already-picked heroes and renormalize."""
    illegal = build_unavailable_mask(X, num_heroes)
    masked = proba.astype(np.float32, copy=True)
    masked[illegal] = 0.0

    row_sums = masked.sum(axis=1, keepdims=True)
    valid_rows = row_sums[:, 0] > eps
    masked[valid_rows] /= row_sums[valid_rows]

    # Fallback if a model placed 100% probability mass on illegal heroes:
    # distribute uniformly over legal heroes so predictions remain legal.
    if not np.all(valid_rows):
        legal_fallback = (~illegal[~valid_rows]).astype(np.float32)
        legal_counts = np.maximum(legal_fallback.sum(axis=1, keepdims=True), 1.0)
        masked[~valid_rows] = legal_fallback / legal_counts

    return masked


def recommend_top_k(
    single_proba: np.ndarray,
    single_x: np.ndarray,
    num_heroes: int,
    idx_to_hero: Dict[str, Dict[str, str]],
    k: int = 5,
) -> List[Dict[str, object]]:
    """Return top-K legal hero recommendations for a single draft state."""
    masked = apply_legal_pick_mask(single_proba[None, :], single_x[None, :], num_heroes)[0]
    k = min(k, num_heroes)
    top_idx = np.argsort(masked)[::-1][:k]

    recommendations: List[Dict[str, object]] = []
    for rank, idx in enumerate(top_idx, start=1):
        meta = idx_to_hero[str(int(idx))]
        recommendations.append(
            {
                "rank": rank,
                "hero_index": int(idx),
                "hero_id": int(meta["hero_id"]),
                "hero_name": meta["hero_name"],
                "role": meta.get("role", "Unknown"),
                "probability": float(masked[idx]),
            }
        )
    return recommendations


def count_illegal_top1_predictions(
    proba: np.ndarray,
    X: np.ndarray,
    num_heroes: int,
) -> float:
    """Fraction of raw Top-1 predictions that violate draft legality rules."""
    illegal = build_unavailable_mask(X, num_heroes)
    top1 = np.argmax(proba, axis=1)
    violations = illegal[np.arange(len(top1)), top1]
    return float(np.mean(violations))
