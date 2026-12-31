"""Step 6: Systematic leak-free hyperparameter tuning for all 4 models.

Uses an internal 85/15 battle-grouped validation split inside X_train so the
final X_test split (19,440 samples) remains completely untouched until the end.
Saves:
  - results/tuning_log.csv              (all 16 validation trials)
  - results/best_params.json            (winning hyperparameters per model)
  - results/tuned_comparison.csv        (final Baseline vs Tuned test metrics)
  - results/tuning_comparison_chart.png (visual Baseline vs Tuned chart)
  - models/<model>.joblib               (best refitted model artifacts)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from masking import apply_legal_pick_mask, count_illegal_top1_predictions
from utils import (
    align_proba_to_all_classes,
    compute_classification_metrics,
    load_config,
    load_processed_data,
    resolve_path,
    save_json,
)


def scale_last_col(X_fit: np.ndarray, X_other: np.ndarray) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
    """Standardize only pick_step (last column) while leaving binary indicators intact."""
    scaler = StandardScaler()
    Xf = X_fit.astype(np.float32, copy=True)
    Xo = X_other.astype(np.float32, copy=True)
    Xf[:, -1:] = scaler.fit_transform(Xf[:, -1:])
    Xo[:, -1:] = scaler.transform(Xo[:, -1:])
    return Xf, Xo, scaler


def scale_step_unit(X: np.ndarray) -> np.ndarray:
    X_out = X.astype(np.float32, copy=True)
    X_out[:, -1] = X_out[:, -1] / 10.0
    return X_out


def evaluate_masked(proba_raw: np.ndarray, X_raw: np.ndarray, y_true: np.ndarray, num_heroes: int, label: str):
    illegal = count_illegal_top1_predictions(proba_raw, X_raw, num_heroes)
    masked = apply_legal_pick_mask(proba_raw, X_raw, num_heroes)
    raw_m = compute_classification_metrics(y_true, proba_raw, label=f"{label} (Raw)")
    msk_m = compute_classification_metrics(y_true, masked, label=label)
    msk_m["raw_top1_accuracy"] = raw_m["top1_accuracy"]
    msk_m["raw_top5_accuracy"] = raw_m["top5_accuracy"]
    msk_m["raw_illegal_top1_rate"] = round(illegal, 4)
    return msk_m


def knn_proba_from_neighbors(
    distances: np.ndarray,
    indices: np.ndarray,
    y_ref: np.ndarray,
    k: int,
    num_heroes: int,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute distance-weighted KNN probabilities for any k <= distances.shape[1]."""
    d_k = distances[:, :k]
    idx_k = indices[:, :k]
    y_k = y_ref[idx_k]

    # Exact match with sklearn weights='distance': 1/d (or uniform on zero-distance ties)
    zero_mask = d_k <= eps
    has_zero = zero_mask.any(axis=1, keepdims=True)
    w = np.where(has_zero, zero_mask.astype(np.float32), 1.0 / np.maximum(d_k, eps)).astype(np.float32)

    n = len(d_k)
    proba = np.zeros((n, num_heroes), dtype=np.float32)
    row_idx = np.repeat(np.arange(n), k)
    np.add.at(proba, (row_idx, y_k.ravel()), w.ravel())
    row_sums = np.maximum(proba.sum(axis=1, keepdims=True), eps)
    proba /= row_sums
    return proba


def make_comparison_chart(df_cmp: pd.DataFrame, out_path: Path) -> None:
    models = df_cmp["model"].tolist()
    y = np.arange(len(models))
    h = 0.34

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8))

    # Top-1 Baseline vs Tuned
    b1 = ax1.barh(y - h / 2, df_cmp["baseline_top1"] * 100, h, label="Baseline", color="#94a3b8")
    t1 = ax1.barh(y + h / 2, df_cmp["top1_accuracy"] * 100, h, label="Tuned", color="#2563eb")
    ax1.set_yticks(y)
    ax1.set_yticklabels(models, fontsize=9, fontweight="bold")
    ax1.set_xlabel("Top-1 Accuracy (%)", fontsize=9)
    ax1.set_title("Top-1 Accuracy: Baseline vs Tuned", fontsize=10, fontweight="bold", pad=22)
    ax1.set_xlim(0, max(df_cmp["top1_accuracy"].max(), df_cmp["baseline_top1"].max()) * 130)
    ax1.grid(axis="x", linestyle="--", alpha=0.4)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=8)
    for bars in (b1, t1):
        for bar in bars:
            w = bar.get_width()
            ax1.text(w + 0.35, bar.get_y() + bar.get_height() / 2, f"{w:.2f}%", va="center", fontsize=7.5)

    # Top-5 Baseline vs Tuned
    b5 = ax2.barh(y - h / 2, df_cmp["baseline_top5"] * 100, h, label="Baseline", color="#94a3b8")
    t5 = ax2.barh(y + h / 2, df_cmp["top5_accuracy"] * 100, h, label="Tuned", color="#0f766e")
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(models))
    ax2.set_xlabel("Top-5 Accuracy (%)", fontsize=9)
    ax2.set_title("Top-5 Accuracy: Baseline vs Tuned", fontsize=10, fontweight="bold", pad=22)
    ax2.set_xlim(0, max(df_cmp["top5_accuracy"].max(), df_cmp["baseline_top5"].max()) * 120)
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=8)
    for bars in (b5, t5):
        for bar in bars:
            w = bar.get_width()
            ax2.text(w + 0.6, bar.get_y() + bar.get_height() / 2, f"{w:.2f}%", va="center", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    seed = int(cfg["project"]["random_seed"])
    results_dir = resolve_path(cfg["data"]["results_dir"])
    models_dir = resolve_path(cfg["data"]["models_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    print("Loading preprocessed dataset...")
    data = load_processed_data()
    X_train_full, y_train_full = data["X_train"], data["y_train"]
    X_test, y_test = data["X_test"], data["y_test"]
    num_heroes = data["num_heroes"]

    # Exact battle-grouped 85/15 validation split inside X_train (verified 10 rows/battle)
    picks_per_battle = int(cfg["draft"]["picks_per_match"])
    assert len(y_train_full) % picks_per_battle == 0
    battle_groups = np.arange(len(y_train_full)) // picks_per_battle
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    tr_idx, va_idx = next(gss.split(X_train_full, y_train_full, groups=battle_groups))

    X_tr, y_tr = X_train_full[tr_idx], y_train_full[tr_idx]
    X_va, y_va = X_train_full[va_idx], y_train_full[va_idx]
    print(
        f"Internal tuning split (battle-grouped, 0 overlap): "
        f"train_sub={len(tr_idx):,} | val_sub={len(va_idx):,} | test (untouched)={len(y_test):,}"
    )

    tuning_log: List[Dict[str, Any]] = []
    best_params: Dict[str, Dict[str, Any]] = {}

    # ---------------- 1. Logistic Regression ----------------
    print("\n[1/4] Tuning Logistic Regression (alpha = 1/C, sklearn 1.10 API)...", flush=True)
    X_tr_s, X_va_s, _ = scale_last_col(X_tr, X_va)
    logreg_grid = [
        {"alpha": 0.5, "max_iter": 200},
        {"alpha": 1.0, "max_iter": 200},
        {"alpha": 2.0, "max_iter": 200},
        {"alpha": 4.0, "max_iter": 200},
    ]
    best_lr = None
    best_lr_key = (-1.0, -1.0)
    for params in logreg_grid:
        t0 = time.perf_counter()
        clf = LogisticRegression(solver="lbfgs", random_state=seed, **params)
        clf.fit(X_tr_s, y_tr)
        dt = time.perf_counter() - t0
        proba = align_proba_to_all_classes(clf.predict_proba(X_va_s), clf.classes_, num_heroes)
        m = evaluate_masked(proba, X_va, y_va, num_heroes, "Logistic Regression")
        tuning_log.append(
            {
                "model": "Logistic Regression",
                "params": json.dumps(params),
                "val_top1": m["top1_accuracy"],
                "val_top3": m["top3_accuracy"],
                "val_top5": m["top5_accuracy"],
                "val_f1_macro": m["f1_macro"],
                "val_f1_weighted": m["f1_weighted"],
                "val_raw_illegal": m["raw_illegal_top1_rate"],
                "fit_time_sec": round(dt, 2),
            }
        )
        print(f"   alpha={params['alpha']:<4} -> val Top-1={m['top1_accuracy']:.4f} | Top-5={m['top5_accuracy']:.4f} | MacroF1={m['f1_macro']:.4f} ({dt:.1f}s)", flush=True)
        key = (m["top5_accuracy"], m["top1_accuracy"])
        if key > best_lr_key:
            best_lr_key = key
            best_lr = params
    best_params["Logistic Regression"] = best_lr
    pd.DataFrame(tuning_log).to_csv(results_dir / "tuning_log.csv", index=False)
    print(f"   --> Winner: {best_lr}", flush=True)

    # ---------------- 2. MLP Neural Network ----------------
    print("\n[2/4] Tuning MLP Neural Network...", flush=True)
    mlp_grid = [
        {"hidden_layer_sizes": (256, 128), "alpha": 1e-4, "learning_rate_init": 1e-3, "batch_size": 256, "max_iter": 35},
        {"hidden_layer_sizes": (256, 128), "alpha": 1e-3, "learning_rate_init": 1e-3, "batch_size": 256, "max_iter": 35},
        {"hidden_layer_sizes": (256, 128, 64), "alpha": 1e-3, "learning_rate_init": 1e-3, "batch_size": 256, "max_iter": 35},
    ]
    best_mlp = None
    best_mlp_key = (-1.0, -1.0)
    for params in mlp_grid:
        t0 = time.perf_counter()
        clf = MLPClassifier(
            activation="relu",
            solver="adam",
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=5,
            random_state=seed,
            **params,
        )
        clf.fit(X_tr_s, y_tr)
        dt = time.perf_counter() - t0
        proba = align_proba_to_all_classes(clf.predict_proba(X_va_s), clf.classes_, num_heroes)
        m = evaluate_masked(proba, X_va, y_va, num_heroes, "MLP Neural Network")
        log_params = dict(params)
        log_params["hidden_layer_sizes"] = list(params["hidden_layer_sizes"])
        log_params["epochs_run"] = int(clf.n_iter_)
        tuning_log.append(
            {
                "model": "MLP Neural Network",
                "params": json.dumps(log_params),
                "val_top1": m["top1_accuracy"],
                "val_top3": m["top3_accuracy"],
                "val_top5": m["top5_accuracy"],
                "val_f1_macro": m["f1_macro"],
                "val_f1_weighted": m["f1_weighted"],
                "val_raw_illegal": m["raw_illegal_top1_rate"],
                "fit_time_sec": round(dt, 2),
            }
        )
        print(
            f"   layers={str(params['hidden_layer_sizes']):<14} alpha={params['alpha']:<6} "
            f"-> val Top-1={m['top1_accuracy']:.4f} | Top-5={m['top5_accuracy']:.4f} | epochs={clf.n_iter_} ({dt:.1f}s)",
            flush=True,
        )
        key = (m["top5_accuracy"], m["top1_accuracy"])
        if key > best_mlp_key:
            best_mlp_key = key
            best_mlp = params
    best_params["MLP Neural Network"] = {
        **best_mlp,
        "hidden_layer_sizes": list(best_mlp["hidden_layer_sizes"]),
    }
    pd.DataFrame(tuning_log).to_csv(results_dir / "tuning_log.csv", index=False)
    print(f"   --> Winner: {best_mlp}", flush=True)

    # ---------------- 3. Random Forest ----------------
    print("\n[3/4] Tuning Random Forest...", flush=True)
    rf_grid = [
        {"n_estimators": 120, "max_depth": 24, "min_samples_leaf": 2, "max_features": "sqrt"},
        {"n_estimators": 160, "max_depth": 28, "min_samples_leaf": 2, "max_features": "sqrt"},
        {"n_estimators": 180, "max_depth": 32, "min_samples_leaf": 3, "max_features": "sqrt"},
    ]
    best_rf = None
    best_rf_key = (-1.0, -1.0)
    for params in rf_grid:
        t0 = time.perf_counter()
        clf = RandomForestClassifier(n_jobs=-1, random_state=seed, **params)
        clf.fit(X_tr, y_tr)
        dt = time.perf_counter() - t0
        proba = align_proba_to_all_classes(clf.predict_proba(X_va), clf.classes_, num_heroes)
        m = evaluate_masked(proba, X_va, y_va, num_heroes, "Random Forest")
        tuning_log.append(
            {
                "model": "Random Forest",
                "params": json.dumps(params),
                "val_top1": m["top1_accuracy"],
                "val_top3": m["top3_accuracy"],
                "val_top5": m["top5_accuracy"],
                "val_f1_macro": m["f1_macro"],
                "val_f1_weighted": m["f1_weighted"],
                "val_raw_illegal": m["raw_illegal_top1_rate"],
                "fit_time_sec": round(dt, 2),
            }
        )
        print(
            f"   n={params['n_estimators']} depth={str(params['max_depth']):<4} leaf={params['min_samples_leaf']} "
            f"feat={params['max_features']} -> val Top-1={m['top1_accuracy']:.4f} | Top-5={m['top5_accuracy']:.4f} ({dt:.1f}s)",
            flush=True,
        )
        key = (m["top5_accuracy"], m["top1_accuracy"])
        if key > best_rf_key:
            best_rf_key = key
            best_rf = params
    best_params["Random Forest"] = best_rf
    pd.DataFrame(tuning_log).to_csv(results_dir / "tuning_log.csv", index=False)
    print(f"   --> Winner: {best_rf}", flush=True)

    # ---------------- 4. KNN (Fast Exact Single Neighbor Search) ----------------
    print("\n[4/4] Tuning KNN (cosine distance, weighted voting)...", flush=True)
    knn_ks = [35, 55, 80, 120]
    X_tr_k = scale_step_unit(X_tr)
    X_va_k = scale_step_unit(X_va)
    t0 = time.perf_counter()
    nn = NearestNeighbors(n_neighbors=max(knn_ks), metric="cosine", n_jobs=-1)
    nn.fit(X_tr_k)
    d_chunks, i_chunks = [], []
    for start in range(0, len(X_va_k), 2000):
        d_c, i_c = nn.kneighbors(X_va_k[start : start + 2000])
        d_chunks.append(d_c.astype(np.float32))
        i_chunks.append(i_c.astype(np.int32))
    all_dist = np.vstack(d_chunks)
    all_idx = np.vstack(i_chunks)
    nn_time = time.perf_counter() - t0

    best_knn = None
    best_knn_key = (-1.0, -1.0)
    for k in knn_ks:
        t_eval = time.perf_counter()
        proba = knn_proba_from_neighbors(all_dist, all_idx, y_tr, k=k, num_heroes=num_heroes)
        dt = time.perf_counter() - t_eval
        m = evaluate_masked(proba, X_va, y_va, num_heroes, "KNN")
        params = {"n_neighbors": k, "metric": "cosine", "weights": "distance"}
        tuning_log.append(
            {
                "model": "KNN",
                "params": json.dumps(params),
                "val_top1": m["top1_accuracy"],
                "val_top3": m["top3_accuracy"],
                "val_top5": m["top5_accuracy"],
                "val_f1_macro": m["f1_macro"],
                "val_f1_weighted": m["f1_weighted"],
                "val_raw_illegal": m["raw_illegal_top1_rate"],
                "fit_time_sec": round(nn_time + dt, 2),
            }
        )
        print(f"   k={k:<3} -> val Top-1={m['top1_accuracy']:.4f} | Top-5={m['top5_accuracy']:.4f} | MacroF1={m['f1_macro']:.4f}")
        key = (m["top5_accuracy"], m["top1_accuracy"])
        if key > best_knn_key:
            best_knn_key = key
            best_knn = params
    best_params["KNN"] = best_knn
    print(f"   --> Winner: {best_knn}")

    # Save full tuning log & winning params
    pd.DataFrame(tuning_log).to_csv(results_dir / "tuning_log.csv", index=False)
    save_json(best_params, results_dir / "best_params.json")

    # ---------------- Final Refit on FULL X_train & Evaluate on Untouched X_test ----------------
    print("\n=== REFITTING WINNING MODELS ON FULL X_train (78,730) & EVALUATING ON X_test (19,440) ===")
    baseline_df = pd.read_csv(results_dir / "baseline_comparison.csv").set_index("model")
    X_full_s, X_test_s, scaler_full = scale_last_col(X_train_full, X_test)

    final_rows: List[Dict[str, Any]] = []

    def record_final(name: str, model_obj, raw_proba: np.ndarray, train_t: float, infer_t: float, owner: str, branch: str, artifact: dict, filename: str):
        m = evaluate_masked(raw_proba, X_test, y_test, num_heroes, name)
        m["train_time_sec"] = round(train_t, 2)
        m["infer_time_sec"] = round(infer_t, 2)
        m["baseline_top1"] = float(baseline_df.loc[name, "top1_accuracy"])
        m["baseline_top5"] = float(baseline_df.loc[name, "top5_accuracy"])
        m["delta_top1"] = round(m["top1_accuracy"] - m["baseline_top1"], 4)
        m["delta_top5"] = round(m["top5_accuracy"] - m["baseline_top5"], 4)
        m["owner"] = owner
        m["branch"] = branch
        final_rows.append(m)
        joblib.dump(artifact, models_dir / filename, compress=3 if filename in ("random_forest.joblib", "knn.joblib") else 0)
        print(
            f"   {name:<20} | Top-1: {m['top1_accuracy']:.4f} ({m['delta_top1']:+.4f}) | "
            f"Top-5: {m['top5_accuracy']:.4f} ({m['delta_top5']:+.4f}) | "
            f"MacroF1: {m['f1_macro']:.4f} | RawIll: {m['raw_illegal_top1_rate']:.2%} | "
            f"Train: {train_t:.1f}s | Infer: {infer_t:.2f}s"
        )

    # 1. Logistic Regression
    t0 = time.perf_counter()
    lr_final = LogisticRegression(solver="lbfgs", random_state=seed, **best_lr)
    lr_final.fit(X_full_s, y_train_full)
    t_tr = time.perf_counter() - t0
    t1 = time.perf_counter()
    lr_proba = align_proba_to_all_classes(lr_final.predict_proba(X_test_s), lr_final.classes_, num_heroes)
    t_in = time.perf_counter() - t1
    record_final("Logistic Regression", lr_final, lr_proba, t_tr, t_in, "Mahamuda Afroz (0112330106)", "logreg_0112330106",
                 {"model": lr_final, "scaler": scaler_full, "num_heroes": num_heroes, "params": best_lr}, "logreg.joblib")

    # 2. Random Forest
    t0 = time.perf_counter()
    rf_final = RandomForestClassifier(n_jobs=-1, random_state=seed, **best_rf)
    rf_final.fit(X_train_full, y_train_full)
    t_tr = time.perf_counter() - t0
    t1 = time.perf_counter()
    rf_proba = align_proba_to_all_classes(rf_final.predict_proba(X_test), rf_final.classes_, num_heroes)
    t_in = time.perf_counter() - t1
    record_final("Random Forest", rf_final, rf_proba, t_tr, t_in, "Nusrat Ahmed Meem (0112330259)", "randomforest_0112330259",
                 {"model": rf_final, "num_heroes": num_heroes, "params": best_rf}, "random_forest.joblib")

    # 3. KNN
    X_full_k = scale_step_unit(X_train_full)
    X_test_k = scale_step_unit(X_test)
    t0 = time.perf_counter()
    knn_final = KNeighborsClassifier(n_jobs=-1, **best_knn)
    knn_final.fit(X_full_k, y_train_full)
    t_tr = time.perf_counter() - t0
    t1 = time.perf_counter()
    chunks = [knn_final.predict_proba(X_test_k[s : s + 2000]).astype(np.float32) for s in range(0, len(X_test_k), 2000)]
    knn_proba = align_proba_to_all_classes(np.vstack(chunks), knn_final.classes_, num_heroes)
    t_in = time.perf_counter() - t1
    record_final("KNN", knn_final, knn_proba, t_tr, t_in, "Md. Nizam Uddin Sakil (011221099)", "knn_011221099",
                 {"model": knn_final, "num_heroes": num_heroes, "params": best_knn}, "knn.joblib")

    # 4. MLP
    t0 = time.perf_counter()
    mlp_final = MLPClassifier(
        activation="relu",
        solver="adam",
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=5,
        random_state=seed,
        **best_mlp,
    )
    mlp_final.fit(X_full_s, y_train_full)
    t_tr = time.perf_counter() - t0
    t1 = time.perf_counter()
    mlp_proba = align_proba_to_all_classes(mlp_final.predict_proba(X_test_s), mlp_final.classes_, num_heroes)
    t_in = time.perf_counter() - t1
    record_final("MLP Neural Network", mlp_final, mlp_proba, t_tr, t_in, "Md. Rejwan (0112330133)", "mlp_0112330133",
                 {"model": mlp_final, "scaler": scaler_full, "num_heroes": num_heroes, "params": best_params["MLP Neural Network"]}, "mlp.joblib")

    df_out = pd.DataFrame(final_rows)
    cols = [
        "model", "top1_accuracy", "top3_accuracy", "top5_accuracy",
        "precision_macro", "recall_macro", "f1_macro",
        "precision_weighted", "recall_weighted", "f1_weighted",
        "raw_top1_accuracy", "raw_top5_accuracy", "raw_illegal_top1_rate",
        "baseline_top1", "delta_top1", "baseline_top5", "delta_top5",
        "train_time_sec", "infer_time_sec", "owner", "branch",
    ]
    df_out = df_out[[c for c in cols if c in df_out.columns]]
    df_out.to_csv(results_dir / "tuned_comparison.csv", index=False)
    make_comparison_chart(df_out, results_dir / "tuning_comparison_chart.png")

    print("\nSaved:")
    print(f"  - {results_dir / 'tuning_log.csv'}")
    print(f"  - {results_dir / 'best_params.json'}")
    print(f"  - {results_dir / 'tuned_comparison.csv'}")
    print(f"  - {results_dir / 'tuning_comparison_chart.png'}")
    print("Step 6 tuning complete!")


if __name__ == "__main__":
    main()
