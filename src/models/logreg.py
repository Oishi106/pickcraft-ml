"""Model 1: Logistic Regression baseline for PickCraft ML.

Owner: Mahamuda Afroz (0112330106) — branch: logreg_0112330106
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# Allow running directly as `python src/models/logreg.py`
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
    """Keep binary hero indicators untouched and normalize context feature magnitudes."""
    X_out = X.astype(np.float32, copy=True)
    if scaler is None:
        scaler = StandardScaler()
        X_out[:, -1:] = scaler.fit_transform(X_out[:, -1:])
        return X_out, scaler
    X_out[:, -1:] = scaler.transform(X_out[:, -1:])
    return X_out


def train_and_evaluate(
    data: Dict[str, Any] | None = None,
    alpha: float = 1.0,
    max_iter: int = 200,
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

    model = LogisticRegression(
        alpha=alpha,
        solver="lbfgs",
        max_iter=max_iter,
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

    raw_metrics = compute_classification_metrics(y_test, raw_proba, label="Logistic Regression (Raw)")
    masked_metrics = compute_classification_metrics(y_test, masked_proba, label="Logistic Regression")
    masked_metrics.update(
        {
            "train_time_sec": round(train_time, 2),
            "infer_time_sec": round(infer_time, 2),
            "raw_illegal_top1_rate": round(illegal_rate, 4),
            "raw_top1_accuracy": raw_metrics["top1_accuracy"],
            "raw_top5_accuracy": raw_metrics["top5_accuracy"],
            "owner": "Mahamuda Afroz (0112330106)",
            "branch": "logreg_0112330106",
        }
    )

    if save_model:
        out_dir = resolve_path(cfg["data"]["models_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": model, "scaler": scaler, "num_heroes": num_heroes}, out_dir / "logreg.joblib")

    return {"metrics": masked_metrics, "raw_metrics": raw_metrics, "proba": masked_proba}


if __name__ == "__main__":
    result = train_and_evaluate()
    print("=== Logistic Regression Result ===")
    for k, v in result["metrics"].items():
        print(f"  {k}: {v}")
