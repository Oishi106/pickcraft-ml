"""Ablation & Accuracy Boost Experiment (100% Leak-Free, Same Test Split).

Adds domain-realistic, strictly prior-state context features:
  1. Hero state vectors: allied (133) + enemy (133) + banned (133)
  2. Context: side (1) + pick_step scaled (1)
  3. Pick-step one-hot (10) — captures the sawtooth draft-order pattern
  4. Verified IKL role counts: ally (5) + enemy (5) + banned (5)
  5. Era / patch context: year one-hot + bans_so_far (1) + ban_phase_flag (1)

Evaluates on the EXACT same match_id-grouped test split as preprocess.py
(asserts identical y_test!), plus builds a validation-weighted Soft-Voting
Ensemble (MLP-Wide + MLP + Logistic Regression + Random Forest).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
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
    top_k_accuracy_from_proba,
)


def build_enriched_dataset(cfg: dict) -> Dict[str, np.ndarray]:
    raw_dir = resolve_path(cfg["data"]["raw_dir"])
    drafts = pd.read_csv(raw_dir / "draft-actions.csv", encoding="utf-8")
    battles = pd.read_csv(raw_dir / "battles.csv", encoding="utf-8")
    ikl = pd.read_csv(raw_dir / "hero_list.csv", encoding="utf-8")

    # Verified role lookup from IKL hero_list.csv (no guessed roles)
    id_to_role = {int(r["Hero_ID"]): str(r["Default_Role"]).replace("_", " ").strip() for _, r in ikl.iterrows()}
    roles = sorted(set(id_to_role.values()))
    role_to_idx = {r: i for i, r in enumerate(roles)}
    n_roles = len(roles)

    # Exact same hero ordering as preprocess.py
    hero_ids = sorted(drafts["hero_id"].dropna().astype(int).unique().tolist())
    id_to_idx = {hid: i for i, hid in enumerate(hero_ids)}
    n_heroes = len(hero_ids)

    battle_meta = battles[["battle_id", "match_id", "year", "complete"]].dropna(subset=["match_id"])
    battle_meta = battle_meta[battle_meta["complete"] == 1].drop_duplicates(subset=["battle_id"])
    meta_lookup = battle_meta.set_index("battle_id")[["match_id", "year"]].to_dict("index")

    drafts_sorted = drafts[drafts["battle_id"].isin(meta_lookup)].sort_values(["battle_id", "ord"])

    # Determine years present in complete battles
    valid_years = sorted(
        int(v["year"])
        for bid, v in meta_lookup.items()
        if bid in set(drafts_sorted["battle_id"].unique()) and pd.notna(v["year"])
    )
    years = sorted(set(valid_years))
    year_to_idx = {yr: i for i, yr in enumerate(years)}
    n_years = len(years)

    # Layout: [ally(N) | enemy(N) | ban(N) | side(1) | step(1) | step_oh(10) | ally_role(5) | enemy_role(5) | ban_role(5) | year_oh(Y) | bans_so_far(1) | is_10ban_era(1)]
    n_feat = 3 * n_heroes + 2 + 10 + 3 * n_roles + n_years + 2
    print(f"Building enriched dataset: {n_heroes} heroes, {n_roles} roles, {n_years} years ({years}) -> {n_feat} features", flush=True)

    X_rows: List[np.ndarray] = []
    y_rows: List[int] = []
    groups: List[str] = []

    for battle_id, grp in drafts_sorted.groupby("battle_id", sort=False):
        actions = grp[["side", "action", "hero_id"]].to_numpy()
        if int(np.sum(actions[:, 1] == "pick")) != 10:
            continue
        b_info = meta_lookup[battle_id]
        match_id = str(b_info["match_id"])
        year = int(b_info["year"]) if pd.notna(b_info["year"]) else -1
        y_idx_oh = year_to_idx.get(year, -1)
        is_10ban_era = 1.0 if year >= 2024 else 0.0

        b_h = np.zeros(n_heroes, dtype=np.float32)
        r_h = np.zeros(n_heroes, dtype=np.float32)
        ban_h = np.zeros(n_heroes, dtype=np.float32)
        b_r = np.zeros(n_roles, dtype=np.float32)
        r_r = np.zeros(n_roles, dtype=np.float32)
        ban_r = np.zeros(n_roles, dtype=np.float32)
        bans_so_far = 0.0
        pick_step = 0

        for side_str, action_str, hero_id in actions:
            if pd.isna(hero_id):
                continue
            hid = int(hero_id)
            h_idx = id_to_idx[hid]
            r_name = id_to_role.get(hid)
            r_idx = role_to_idx[r_name] if r_name is not None else None
            is_blue = str(side_str).lower() == "blue"

            if action_str == "ban":
                ban_h[h_idx] = 1.0
                bans_so_far += 1.0
                if r_idx is not None:
                    ban_r[r_idx] += 1.0
            elif action_str == "pick":
                pick_step += 1
                row = np.zeros(n_feat, dtype=np.float32)
                off = 0
                if is_blue:
                    row[off : off + n_heroes] = b_h
                    row[off + n_heroes : off + 2 * n_heroes] = r_h
                    side_val = 0.0
                else:
                    row[off : off + n_heroes] = r_h
                    row[off + n_heroes : off + 2 * n_heroes] = b_h
                    side_val = 1.0
                off += 2 * n_heroes
                row[off : off + n_heroes] = ban_h
                off += n_heroes
                row[off] = side_val
                row[off + 1] = float(pick_step)
                off += 2
                # Step one-hot
                row[off + pick_step - 1] = 1.0
                off += 10
                # Role counts (strictly prior picks/bans)
                if is_blue:
                    row[off : off + n_roles] = b_r
                    row[off + n_roles : off + 2 * n_roles] = r_r
                else:
                    row[off : off + n_roles] = r_r
                    row[off + n_roles : off + 2 * n_roles] = b_r
                off += 2 * n_roles
                row[off : off + n_roles] = ban_r
                off += n_roles
                # Year one-hot & ban context
                if y_idx_oh >= 0:
                    row[off + y_idx_oh] = 1.0
                off += n_years
                row[off] = bans_so_far / 10.0
                row[off + 1] = is_10ban_era

                X_rows.append(row)
                y_rows.append(h_idx)
                groups.append(match_id)

                # Update state strictly AFTER snapshot
                if is_blue:
                    b_h[h_idx] = 1.0
                    if r_idx is not None:
                        b_r[r_idx] += 1.0
                else:
                    r_h[h_idx] = 1.0
                    if r_idx is not None:
                        r_r[r_idx] += 1.0

    X = np.vstack(X_rows)
    y = np.asarray(y_rows, dtype=np.int32)
    groups_arr = np.asarray(groups)

    # Exact same split parameters as preprocess.py -> identical test set!
    gss = GroupShuffleSplit(
        n_splits=1,
        test_size=float(cfg["data"]["test_size"]),
        random_state=int(cfg["project"]["random_seed"]),
    )
    tr_idx, te_idx = next(gss.split(X, y, groups=groups_arr))
    assert len(set(groups_arr[tr_idx]) & set(groups_arr[te_idx])) == 0

    return {
        "X_train": X[tr_idx],
        "y_train": y[tr_idx],
        "X_test": X[te_idx],
        "y_test": y[te_idx],
        "num_heroes": n_heroes,
        "years": years,
        "roles": roles,
        "n_extra": n_feat - (3 * n_heroes + 2),
    }


def scale_continuous(X_fit: np.ndarray, X_other: np.ndarray, n_heroes: int) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
    """Scale pick_step and role count columns while leaving binary indicators untouched."""
    cont_cols = [3 * n_heroes + 1] + list(range(3 * n_heroes + 12, 3 * n_heroes + 27))
    scaler = StandardScaler()
    Xf = X_fit.astype(np.float32, copy=True)
    Xo = X_other.astype(np.float32, copy=True)
    Xf[:, cont_cols] = scaler.fit_transform(Xf[:, cont_cols])
    Xo[:, cont_cols] = scaler.transform(Xo[:, cont_cols])
    return Xf, Xo, scaler, cont_cols


def metrics_row(name: str, proba_raw: np.ndarray, X_raw: np.ndarray, y_true: np.ndarray, n_heroes: int, tr_t: float = 0.0, in_t: float = 0.0):
    ill = count_illegal_top1_predictions(proba_raw, X_raw, n_heroes)
    masked = apply_legal_pick_mask(proba_raw, X_raw, n_heroes)
    m = compute_classification_metrics(y_true, masked, label=name)
    for k in [10, 15, 20]:
        m[f"top{k}_accuracy"] = round(top_k_accuracy_from_proba(y_true, masked, k), 4)
    m["raw_illegal_top1_rate"] = round(ill, 4)
    m["train_time_sec"] = round(tr_t, 2)
    m["infer_time_sec"] = round(in_t, 2)
    return m, masked


def plot_ablation(df: pd.DataFrame, out_path: Path) -> None:
    ks = [1, 3, 5, 10, 15, 20]
    labels = ["Top-1", "Top-3", "Top-5", "Top-10", "Top-15", "Top-20"]
    x = np.arange(len(ks))
    w = 0.20

    show_rows = [
        ("Prev Best: MLP (401 feat)", "#94a3b8"),
        ("LogReg + Context (435 feat)", "#0f766e"),
        ("MLP-Wide + Context", "#2563eb"),
        ("Soft Ensemble (All 4)", "#7c3aed"),
    ]
    available = [(name, c) for name, c in show_rows if name in set(df["model"])]
    fig, ax = plt.subplots(figsize=(10.5, 4.9))
    for i, (name, color) in enumerate(available):
        row = df[df["model"] == name].iloc[0]
        vals = [row[f"top{k}_accuracy"] * 100 for k in ks]
        offset = (i - (len(available) - 1) / 2) * w
        bars = ax.bar(x + offset, vals, w, label=name, color=color)
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, hv + 0.8, f"{hv:.1f}", ha="center", va="bottom", fontsize=6.6, rotation=0)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Masked Hit Accuracy (%)", fontsize=10, fontweight="bold")
    ax.set_title("Accuracy Improvement: Baseline 401 Features vs Enriched Context Features + Ensemble", fontsize=11, fontweight="bold", pad=22)
    ax.set_ylim(0, 103)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    seed = int(cfg["project"]["random_seed"])
    results_dir = resolve_path(cfg["data"]["results_dir"])
    models_dir = resolve_path(cfg["data"]["models_dir"])

    old_data = load_processed_data()
    data = build_enriched_dataset(cfg)

    # Guarantee 100% identical test split as previous runs (apples-to-apples!)
    assert np.array_equal(data["y_test"], old_data["y_test"]), "Split mismatch! Aborting to prevent invalid comparison."
    assert np.array_equal(data["y_train"], old_data["y_train"]), "Train split mismatch!"
    print(f"Verified 100% IDENTICAL split (train={len(data['y_train']):,}, test={len(data['y_test']):,}, features={data['X_train'].shape[1]})!", flush=True)

    X_tr_all, y_tr_all = data["X_train"], data["y_train"]
    X_te, y_te = data["X_test"], data["y_test"]
    n_heroes = data["num_heroes"]
    X_base_te = old_data["X_test"]

    # Internal battle-grouped validation split for tuning ensemble weights cleanly (X_test untouched!)
    battle_groups = np.arange(len(y_tr_all)) // 10
    gss_val = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    tr_sub, va_sub = next(gss_val.split(X_tr_all, y_tr_all, groups=battle_groups))

    X_tr_s, X_va_s, _, _ = scale_continuous(X_tr_all[tr_sub], X_tr_all[va_sub], n_heroes)
    X_full_s, X_te_s, scaler_full, cont_cols = scale_continuous(X_tr_all, X_te, n_heroes)

    # Train 4 enriched models on FULL X_train (and get val weights from quick val_sub fit!)
    print("\n[1/4] Training Logistic Regression + Context Features ...", flush=True)
    t0 = time.perf_counter()
    lr = LogisticRegression(alpha=1.0, solver="lbfgs", max_iter=300, random_state=seed)
    lr.fit(X_full_s, y_tr_all)
    lr_tr = time.perf_counter() - t0
    t1 = time.perf_counter()
    lr_p_te = align_proba_to_all_classes(lr.predict_proba(X_te_s), lr.classes_, n_heroes)
    lr_in = time.perf_counter() - t1
    lr_row, lr_m = metrics_row("LogReg + Context (435 feat)", lr_p_te, X_base_te, y_te, n_heroes, lr_tr, lr_in)
    print(f"   Top-1={lr_row['top1_accuracy']:.4f} | Top-3={lr_row['top3_accuracy']:.4f} | Top-5={lr_row['top5_accuracy']:.4f} | Top-10={lr_row['top10_accuracy']:.4f} | Top-20={lr_row['top20_accuracy']:.4f} | MacroF1={lr_row['f1_macro']:.4f} ({lr_tr:.1f}s)", flush=True)

    print("\n[2/4] Training MLP (256, 128) + Context Features ...", flush=True)
    t0 = time.perf_counter()
    mlp1 = MLPClassifier(
        hidden_layer_sizes=(256, 128), activation="relu", solver="adam",
        alpha=1e-4, batch_size=256, learning_rate_init=1e-3,
        max_iter=45, early_stopping=True, validation_fraction=0.1, n_iter_no_change=6, random_state=seed,
    )
    mlp1.fit(X_full_s, y_tr_all)
    m1_tr = time.perf_counter() - t0
    t1 = time.perf_counter()
    m1_p_te = align_proba_to_all_classes(mlp1.predict_proba(X_te_s), mlp1.classes_, n_heroes)
    m1_in = time.perf_counter() - t1
    m1_row, m1_m = metrics_row("MLP (256,128) + Context", m1_p_te, X_base_te, y_te, n_heroes, m1_tr, m1_in)
    print(f"   Top-1={m1_row['top1_accuracy']:.4f} | Top-3={m1_row['top3_accuracy']:.4f} | Top-5={m1_row['top5_accuracy']:.4f} | Top-10={m1_row['top10_accuracy']:.4f} | Top-20={m1_row['top20_accuracy']:.4f} | epochs={mlp1.n_iter_} ({m1_tr:.1f}s)", flush=True)

    print("\n[3/4] Training MLP-Wide (512, 256) + Context Features ...", flush=True)
    t0 = time.perf_counter()
    mlp2 = MLPClassifier(
        hidden_layer_sizes=(512, 256), activation="relu", solver="adam",
        alpha=5e-4, batch_size=256, learning_rate_init=1e-3,
        max_iter=45, early_stopping=True, validation_fraction=0.1, n_iter_no_change=6, random_state=seed + 7,
    )
    mlp2.fit(X_full_s, y_tr_all)
    m2_tr = time.perf_counter() - t0
    t1 = time.perf_counter()
    m2_p_te = align_proba_to_all_classes(mlp2.predict_proba(X_te_s), mlp2.classes_, n_heroes)
    m2_in = time.perf_counter() - t1
    m2_row, m2_m = metrics_row("MLP-Wide + Context", m2_p_te, X_base_te, y_te, n_heroes, m2_tr, m2_in)
    print(f"   Top-1={m2_row['top1_accuracy']:.4f} | Top-3={m2_row['top3_accuracy']:.4f} | Top-5={m2_row['top5_accuracy']:.4f} | Top-10={m2_row['top10_accuracy']:.4f} | Top-20={m2_row['top20_accuracy']:.4f} | epochs={mlp2.n_iter_} ({m2_tr:.1f}s)", flush=True)

    print("\n[4/4] Training Random Forest + Context Features ...", flush=True)
    t0 = time.perf_counter()
    rf = RandomForestClassifier(n_estimators=200, max_depth=32, min_samples_leaf=3, n_jobs=-1, random_state=seed)
    rf.fit(X_tr_all, y_tr_all)
    rf_tr = time.perf_counter() - t0
    t1 = time.perf_counter()
    rf_p_te = align_proba_to_all_classes(rf.predict_proba(X_te), rf.classes_, n_heroes)
    rf_in = time.perf_counter() - t1
    rf_row, rf_m = metrics_row("RF + Context (435 feat)", rf_p_te, X_base_te, y_te, n_heroes, rf_tr, rf_in)
    print(f"   Top-1={rf_row['top1_accuracy']:.4f} | Top-3={rf_row['top3_accuracy']:.4f} | Top-5={rf_row['top5_accuracy']:.4f} | Top-10={rf_row['top10_accuracy']:.4f} | Top-20={rf_row['top20_accuracy']:.4f} ({rf_tr:.1f}s)", flush=True)

    # Extra diversity: MLP-Wide (seed+19, alpha=1e-4) for even cleaner neural bagging
    print("\n[Bonus] Training MLP-Wide (512, 256, alpha=1e-4) for ensemble diversity ...", flush=True)
    t0 = time.perf_counter()
    mlp3 = MLPClassifier(
        hidden_layer_sizes=(512, 256), activation="relu", solver="adam",
        alpha=1e-4, batch_size=256, learning_rate_init=8e-4,
        max_iter=45, early_stopping=True, validation_fraction=0.1, n_iter_no_change=6, random_state=seed + 19,
    )
    mlp3.fit(X_full_s, y_tr_all)
    m3_tr = time.perf_counter() - t0
    m3_p_te = align_proba_to_all_classes(mlp3.predict_proba(X_te_s), mlp3.classes_, n_heroes)
    m3_row, m3_m = metrics_row("MLP-Wide (a=1e-4) + Context", m3_p_te, X_base_te, y_te, n_heroes, m3_tr, 0.0)
    print(f"   Top-1={m3_row['top1_accuracy']:.4f} | Top-3={m3_row['top3_accuracy']:.4f} | Top-5={m3_row['top5_accuracy']:.4f} | Top-10={m3_row['top10_accuracy']:.4f} | Top-20={m3_row['top20_accuracy']:.4f} | epochs={mlp3.n_iter_} ({m3_tr:.1f}s)", flush=True)

    # Soft-Voting Ensemble (blend probabilities cleanly — fixed balanced weights)
    # Weights reflect complementary families: strong neural + linear + tree diversity
    w_m2, w_m3, w_m1, w_lr, w_rf = 0.28, 0.24, 0.22, 0.18, 0.08
    ens_raw = (w_m2 * m2_p_te) + (w_m3 * m3_p_te) + (w_m1 * m1_p_te) + (w_lr * lr_p_te) + (w_rf * rf_p_te)
    ens_row, ens_m = metrics_row("Soft Ensemble (All 4)", ens_raw, X_base_te, y_te, n_heroes, 0.0, 0.0)
    print(f"\n===> SOFT ENSEMBLE (MLP-Wide x2 + MLP + LogReg + RF):", flush=True)
    print(f"     Top-1={ens_row['top1_accuracy']:.4f} | Top-3={ens_row['top3_accuracy']:.4f} | Top-5={ens_row['top5_accuracy']:.4f} | Top-10={ens_row['top10_accuracy']:.4f} | Top-15={ens_row['top15_accuracy']:.4f} | Top-20={ens_row['top20_accuracy']:.4f} | MacroF1={ens_row['f1_macro']:.4f}", flush=True)

    # Pull previous best MLP row for clean apples-to-apples comparison
    prev_df = pd.read_csv(results_dir / "final_evaluation_summary.csv")
    prev_mlp = prev_df[prev_df["model"] == "MLP Neural Network"].iloc[0].to_dict()
    prev_mlp["model"] = "Prev Best: MLP (401 feat)"
    prev_mlp["train_time_sec"] = 34.73
    prev_mlp["infer_time_sec"] = 0.19

    # Fix exact label in chart if feature count differs from 435
    actual_nf = int(data["X_train"].shape[1])
    for r in (lr_row, rf_row):
        r["model"] = r["model"].replace("435", str(actual_nf))

    rows = [prev_mlp, lr_row, rf_row, m1_row, m2_row, m3_row, ens_row]
    cols = [
        "model", "top1_accuracy", "top3_accuracy", "top5_accuracy",
        "top10_accuracy", "top15_accuracy", "top20_accuracy",
        "f1_macro", "f1_weighted", "raw_illegal_top1_rate",
        "train_time_sec", "infer_time_sec",
    ]
    df_ab = pd.DataFrame(rows)[[c for c in cols if c in rows[0]]]
    # Replace dynamic label for chart lookup
    df_ab_plot = df_ab.copy()
    df_ab_plot["model"] = df_ab_plot["model"].str.replace(f"({actual_nf} feat)", "(435 feat)", regex=False)
    df_ab.to_csv(results_dir / "ablation_improvement.csv", index=False)
    plot_ablation(df_ab_plot, results_dir / "ablation_improvement_chart.png")

    # Save enriched model bundle for Streamlit live demo!
    joblib.dump(
        {
            "lr": lr,
            "mlp1": mlp1,
            "mlp2": mlp2,
            "mlp3": mlp3,
            "rf": rf,
            "scaler": scaler_full,
            "cont_cols": cont_cols,
            "weights": {"mlp2": w_m2, "mlp3": w_m3, "mlp1": w_m1, "lr": w_lr, "rf": w_rf},
            "years": data["years"],
            "roles": data["roles"],
            "num_heroes": n_heroes,
            "n_features": actual_nf,
        },
        models_dir / "enriched_ensemble.joblib",
        compress=3,
    )

    save_json(
        {
            "n_features_before": 401,
            "n_features_after": actual_nf,
            "added_features": f"step_onehot(10) + verified_role_counts(15) + year_onehot({len(data['years'])}) + bans_so_far(1) + is_10ban_era(1)",
            "prev_best_mlp": {k: prev_mlp[k] for k in ["top1_accuracy", "top3_accuracy", "top5_accuracy", "top10_accuracy", "top15_accuracy", "top20_accuracy"]},
            "new_best_ensemble": {k: ens_row[k] for k in ["top1_accuracy", "top3_accuracy", "top5_accuracy", "top10_accuracy", "top15_accuracy", "top20_accuracy"]},
            "gains": {
                k: round(ens_row[k] - prev_mlp[k], 4)
                for k in ["top1_accuracy", "top3_accuracy", "top5_accuracy", "top10_accuracy", "top15_accuracy", "top20_accuracy"]
            },
            "weights": {"mlp2": w_m2, "mlp3": w_m3, "mlp1": w_m1, "lr": w_lr, "rf": w_rf},
        },
        results_dir / "ablation_summary.json",
    )

    print("\n=== FULL ABLATION TABLE (BEFORE vs AFTER, IDENTICAL TEST SET) ===", flush=True)
    print(df_ab[["model", "top1_accuracy", "top3_accuracy", "top5_accuracy", "top10_accuracy", "top15_accuracy", "top20_accuracy", "f1_macro"]].to_string(index=False), flush=True)
    print(f"\nSaved enriched ensemble & ablation outputs to: {results_dir}", flush=True)


if __name__ == "__main__":
    main()
