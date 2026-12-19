"""Model 3: K-Nearest Neighbors (KNN) baseline for PickCraft ML.

Owner: Md. Nizam Uddin Sakil (011221099) — branch: knn_011221099

Uses cosine similarity with distance weighting to find the most similar
historical draft states and aggregate their next-pick distributions.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

SRC_DIR = Path(__file__).resolve().parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from masking import apply_legal_pick_mask, count_illegal_top1_predictions
from utils import (
    align_proba_to_all_classes,
    compute_classification_metrics,
    load_config,
    load_processed_data,
    resolve_path,
)


def scale_step_feature(X: np.ndarray) -> np.ndarray:
    """Scale pick_step (1..10) into [0.1, 1.0] so cosine similarity is balanced."""
    X_out = X.astype(np.float32, copy=True)
    X_out[:, -1] = X_out[:, -1] / 10.0
    return X_out


def train_and_evaluate(
    data: Dict[str, Any] | None = None,
    n_neighbors: int = 35,
    metric: str = "cosine",
    weights: str = "distance",
    batch_size: int = 2000,
    save_model: bool = True,
) -> Dict[str, Any]:
    cfg = load_config()
    if data is None:
        data = load_processed_data()

    num_heroes = data["num_heroes"]
    X_train = scale_step_feature(data["X_train"])
    X_test = scale_step_feature(data["X_test"])
    y_train = data["y_train"]
    y_test = data["y_test"]

    model = KNeighborsClassifier(
        n_neighbors=n_neighbors,
        metric=metric,
        weights=weights,
        n_jobs=-1,
    )

    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    # Batch inference to keep peak memory reasonable on large test sets
    t1 = time.perf_counter()
    chunks = []
    for start in range(0, len(X_test), batch_size):
        chunks.append(model.predict_proba(X_test[start : start + batch_size]).astype(np.float32))
    raw_proba = align_proba_to_all_classes(np.vstack(chunks), model.classes_, num_heroes)
    infer_time = time.perf_counter() - t1

    illegal_rate = count_illegal_top1_predictions(raw_proba, data["X_test"], num_heroes)
    masked_proba = apply_legal_pick_mask(raw_proba, data["X_test"], num_heroes)

    raw_metrics = compute_classification_metrics(y_test, raw_proba, label="KNN (Raw)")
    masked_metrics = compute_classification_metrics(y_test, masked_proba, label="KNN")
    masked_metrics.update(
        {
            "train_time_sec": round(train_time, 2),
            "infer_time_sec": round(infer_time, 2),
            "raw_illegal_top1_rate": round(illegal_rate, 4),
            "raw_top1_accuracy": raw_metrics["top1_accuracy"],
            "raw_top5_accuracy": raw_metrics["top5_accuracy"],
            "owner": "Md. Nizam Uddin Sakil (011221099)",
            "branch": "knn_011221099",
        }
    )

    if save_model:
        out_dir = resolve_path(cfg["data"]["models_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": model, "num_heroes": num_heroes}, out_dir / "knn.joblib", compress=3)

    return {"metrics": masked_metrics, "raw_metrics": raw_metrics, "proba": masked_proba}


if __name__ == "__main__":
    result = train_and_evaluate()
    print("=== KNN Result ===")
    for k, v in result["metrics"].items():
        print(f"  {k}: {v}")
