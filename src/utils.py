"""Shared utilities for PickCraft ML (config, data loading, metrics, I/O)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import yaml
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Load YAML pipeline configuration."""
    path = Path(config_path) if config_path else PROJECT_ROOT / "configs" / "default.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(rel_or_abs: str | Path) -> Path:
    """Resolve a path relative to the repository root."""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_processed_data(processed_dir: str | Path | None = None) -> Dict[str, Any]:
    """Load preprocessed train/test matrices and metadata from data/processed/."""
    if processed_dir is None:
        cfg = load_config()
        processed_dir = resolve_path(cfg["data"]["processed_dir"])
    else:
        processed_dir = resolve_path(processed_dir)

    arrays = np.load(processed_dir / "dataset.npz")
    with open(processed_dir / "hero_map.json", "r", encoding="utf-8") as f:
        hero_map = json.load(f)

    return {
        "X_train": arrays["X_train"],
        "y_train": arrays["y_train"],
        "X_test": arrays["X_test"],
        "y_test": arrays["y_test"],
        "step_train": arrays["step_train"],
        "step_test": arrays["step_test"],
        "side_train": arrays["side_train"],
        "side_test": arrays["side_test"],
        "year_train": arrays["year_train"],
        "year_test": arrays["year_test"],
        "hero_map": hero_map,
        "num_heroes": int(hero_map["num_heroes"]),
    }


def align_proba_to_all_classes(
    proba: np.ndarray,
    model_classes: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """Expand predict_proba output to full (n_samples, num_classes) matrix.

    Some heroes may appear rarely or only in the test set; aligning ensures
    every model outputs probabilities over the exact same hero index space.
    """
    if proba.shape[1] == num_classes and np.array_equal(model_classes, np.arange(num_classes)):
        return proba.astype(np.float32, copy=False)

    full = np.zeros((proba.shape[0], num_classes), dtype=np.float32)
    full[:, model_classes.astype(int)] = proba.astype(np.float32, copy=False)
    return full


def top_k_accuracy_from_proba(y_true: np.ndarray, proba: np.ndarray, k: int) -> float:
    """Compute Top-K accuracy from an aligned probability matrix."""
    k = min(k, proba.shape[1])
    top_k_idx = np.argpartition(proba, -k, axis=1)[:, -k:]
    hits = np.any(top_k_idx == y_true[:, None], axis=1)
    return float(np.mean(hits))


def compute_classification_metrics(
    y_true: np.ndarray,
    proba: np.ndarray,
    label: str = "",
) -> Dict[str, Any]:
    """Compute standard Type B classification metrics plus Top-3/Top-5."""
    y_pred = np.argmax(proba, axis=1)
    present_labels = np.unique(np.concatenate([y_true, y_pred]))

    return {
        "model": label,
        "top1_accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "top3_accuracy": round(top_k_accuracy_from_proba(y_true, proba, k=3), 4),
        "top5_accuracy": round(top_k_accuracy_from_proba(y_true, proba, k=5), 4),
        "precision_macro": round(
            float(precision_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0)), 4
        ),
        "recall_macro": round(
            float(recall_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0)), 4
        ),
        "f1_macro": round(
            float(f1_score(y_true, y_pred, labels=present_labels, average="macro", zero_division=0)), 4
        ),
        "precision_weighted": round(
            float(precision_score(y_true, y_pred, labels=present_labels, average="weighted", zero_division=0)), 4
        ),
        "recall_weighted": round(
            float(recall_score(y_true, y_pred, labels=present_labels, average="weighted", zero_division=0)), 4
        ),
        "f1_weighted": round(
            float(f1_score(y_true, y_pred, labels=present_labels, average="weighted", zero_division=0)), 4
        ),
    }


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")


def save_json(data: Dict[str, Any], path: str | Path) -> None:
    """Write a dictionary cleanly to JSON."""
    out = resolve_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=_json_default)


def get_hero_feature_dims(X: np.ndarray) -> Tuple[int, int]:
    """Return (num_heroes, num_context_features) assuming layout [ally|enemy|ban|context]."""
    total_cols = X.shape[1]
    n_context = 2
    if (total_cols - n_context) % 3 != 0:
        raise ValueError(f"Expected 3N+2 columns, got {total_cols}")
    return (total_cols - n_context) // 3, n_context
