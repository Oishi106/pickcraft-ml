"""Model 2: Random Forest baseline for PickCraft ML.

Owner: Nusrat Ahmed Meem (0112330259) — branch: randomforest_0112330259
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict

import joblib
from sklearn.ensemble import RandomForestClassifier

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


def train_and_evaluate(
    data: Dict[str, Any] | None = None,
    n_estimators: int = 120,
    max_depth: int = 24,
    min_samples_leaf: int = 2,
    save_model: bool = True,
) -> Dict[str, Any]:
    cfg = load_config()
    if data is None:
        data = load_processed_data()

    num_heroes = data["num_heroes"]
    X_train = data["X_train"]
    X_test = data["X_test"]
    y_train = data["y_train"]
    y_test = data["y_test"]

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        n_jobs=-1,
        random_state=int(cfg["project"]["random_seed"]),
    )

    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    raw_proba = align_proba_to_all_classes(model.predict_proba(X_test), model.classes_, num_heroes)
    infer_time = time.perf_counter() - t1

    illegal_rate = count_illegal_top1_predictions(raw_proba, X_test, num_heroes)
    masked_proba = apply_legal_pick_mask(raw_proba, X_test, num_heroes)

    raw_metrics = compute_classification_metrics(y_test, raw_proba, label="Random Forest (Raw)")
    masked_metrics = compute_classification_metrics(y_test, masked_proba, label="Random Forest")
    masked_metrics.update(
        {
            "train_time_sec": round(train_time, 2),
            "infer_time_sec": round(infer_time, 2),
            "raw_illegal_top1_rate": round(illegal_rate, 4),
            "raw_top1_accuracy": raw_metrics["top1_accuracy"],
            "raw_top5_accuracy": raw_metrics["top5_accuracy"],
            "owner": "Nusrat Ahmed Meem (0112330259)",
            "branch": "randomforest_0112330259",
        }
    )

    if save_model:
        out_dir = resolve_path(cfg["data"]["models_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": model, "num_heroes": num_heroes}, out_dir / "random_forest.joblib", compress=3)

    return {"metrics": masked_metrics, "raw_metrics": raw_metrics, "proba": masked_proba}


if __name__ == "__main__":
    result = train_and_evaluate()
    print("=== Random Forest Result ===")
    for k, v in result["metrics"].items():
        print(f"  {k}: {v}")
