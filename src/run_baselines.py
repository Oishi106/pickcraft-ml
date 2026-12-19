"""Run all 4 baseline models on the exact same leak-free split and save comparison."""

from __future__ import annotations

import pandas as pd

from models import knn, logreg, mlp, random_forest
from utils import load_config, load_processed_data, resolve_path


def main() -> None:
    cfg = load_config()
    results_dir = resolve_path(cfg["data"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    print("Loading preprocessed leak-free dataset...")
    data = load_processed_data()
    print(
        f"Train: {data['X_train'].shape} | Test: {data['X_test'].shape} | "
        f"Heroes (classes): {data['num_heroes']}"
    )

    runners = [
        ("Logistic Regression", logreg.train_and_evaluate),
        ("Random Forest", random_forest.train_and_evaluate),
        ("KNN", knn.train_and_evaluate),
        ("MLP Neural Network", mlp.train_and_evaluate),
    ]

    rows = []
    for name, fn in runners:
        print(f"\n---> Training baseline: {name} ...")
        res = fn(data=data, save_model=True)
        m = res["metrics"]
        rows.append(m)
        print(
            f"     Top-1: {m['top1_accuracy']:.4f} | Top-3: {m['top3_accuracy']:.4f} | "
            f"Top-5: {m['top5_accuracy']:.4f} | F1-macro: {m['f1_macro']:.4f} | "
            f"Raw illegal Top-1: {m['raw_illegal_top1_rate']:.2%} | "
            f"Train: {m['train_time_sec']}s | Infer: {m['infer_time_sec']}s"
        )

    df = pd.DataFrame(rows)
    cols = [
        "model",
        "top1_accuracy",
        "top3_accuracy",
        "top5_accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
        "raw_top1_accuracy",
        "raw_top5_accuracy",
        "raw_illegal_top1_rate",
        "train_time_sec",
        "infer_time_sec",
        "owner",
        "branch",
    ]
    df = df[[c for c in cols if c in df.columns]]
    out_csv = results_dir / "baseline_comparison.csv"
    df.to_csv(out_csv, index=False)

    print("\n=== BASELINE COMPARISON (MASKED LEGAL PICKS) ===")
    print(
        df[
            [
                "model",
                "top1_accuracy",
                "top3_accuracy",
                "top5_accuracy",
                "f1_macro",
                "f1_weighted",
                "train_time_sec",
            ]
        ].to_string(index=False)
    )
    print(f"\nSaved comparison CSV to: {out_csv}")


if __name__ == "__main__":
    main()
