"""Model 4: Multi-Layer Perceptron (Neural Network) baseline for PickCraft ML.

Owner: Md. Rejwan (0112330133) — branch: mlp_0112330133
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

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


def scale_context(X: np.ndarray, scaler: StandardScaler | None = None):
    X_out = X.astype(np.float32, copy=True)
    if scaler is None:
        scaler = StandardScaler()
        X_out[:, -1:] = scaler.fit_transform(X_out[:, -1:])
        return X_out, scaler
    X_out[:, -1:] = scaler.transform(X_out[:, -1:])
    return X_out


def train_and_evaluate(
    data: Dict[str, Any] | None = None,
    hidden_layer_sizes: Tuple[int, ...] = (256, 128),
    alpha: float = 1e-4,
    batch_size: int = 256,
    max_iter: int = 35,
    save_model: bool = True,
) -> Dict[str, Any]:
    cfg = load_config()
    if data is None:
        data = load_processed_data()

    num_heroes = data["num_heroes"]
    X_train, scaler = scale_context(data["X_train"])
    X_test = scale_context(data["X_test"], scaler=scaler)
    y_train = data["y_train"]
    y_test = data["y_test"]

    model = MLPClassifier(
        hidden_layer_sizes=hidden_layer_sizes,
        activation="relu",
        solver="adam",
        alpha=alpha,
        batch_size=batch_size,
        learning_rate_init=1e-3,
        max_iter=max_iter,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=5,
        random_state=int(cfg["project"]["random_seed"]),
    )

    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    raw_proba = align_proba_to_all_classes(model.predict_proba(X_test), model.classes_, num_heroes)
    infer_time = time.perf_counter() - t1

    illegal_rate = count_illegal_top1_predictions(raw_proba, data["X_test"], num_heroes)
    masked_proba = apply_legal_pick_mask(raw_proba, data["X_test"], num_heroes)

    raw_metrics = compute_classification_metrics(y_test, raw_proba, label="MLP Neural Network (Raw)")
    masked_metrics = compute_classification_metrics(y_test, masked_proba, label="MLP Neural Network")
    masked_metrics.update(
        {
            "train_time_sec": round(train_time, 2),
            "infer_time_sec": round(infer_time, 2),
            "raw_illegal_top1_rate": round(illegal_rate, 4),
            "raw_top1_accuracy": raw_metrics["top1_accuracy"],
            "raw_top5_accuracy": raw_metrics["top5_accuracy"],
            "epochs_run": int(model.n_iter_),
            "owner": "Md. Rejwan (0112330133)",
            "branch": "mlp_0112330133",
        }
    )

    if save_model:
        out_dir = resolve_path(cfg["data"]["models_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": model, "scaler": scaler, "num_heroes": num_heroes}, out_dir / "mlp.joblib")

    return {"metrics": masked_metrics, "raw_metrics": raw_metrics, "proba": masked_proba}


if __name__ == "__main__":
    result = train_and_evaluate()
    print("=== MLP Neural Network Result ===")
    for k, v in result["metrics"].items():
        print(f"  {k}: {v}")
