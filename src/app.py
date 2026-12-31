"""Interactive Streamlit Live Draft Predictor for PickCraft ML (Step 8).

Powered by the champion V2 Soft Ensemble (435 enriched features: hero picks,
bans, side, step one-hot, verified IKL role counts, tournament year & ban era)
plus single-model comparison (Logistic Regression, MLP-256, MLP-Wide, Random Forest).

Run:
    streamlit run src/app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
import streamlit as st

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from masking import apply_legal_pick_mask
from utils import align_proba_to_all_classes, resolve_path

st.set_page_config(
    page_title="PickCraft ML — Esports Draft Predictor",
    page_icon="🎮",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading PickCraft ML champion ensemble & hero registry...")
def load_assets():
    bundle_path = resolve_path("models/enriched_ensemble.joblib")
    hero_map_path = resolve_path("data/processed/hero_map.json")
    ab_path = resolve_path("results/ablation_improvement.csv")

    with open(hero_map_path, "r", encoding="utf-8") as f:
        hero_map = json.load(f)

    bundle = joblib.load(bundle_path) if bundle_path.exists() else None
    ab_df = pd.read_csv(ab_path) if ab_path.exists() else None
    return bundle, hero_map, ab_df


def build_single_feature_vector(
    bundle: Dict,
    hero_map: Dict,
    ally_names: List[str],
    enemy_names: List[str],
    ban_names: List[str],
    side: str,
    pick_step: int,
    year: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct exact (435,) enriched feature vector and (401,) mask vector."""
    idx_to_hero = hero_map["idx_to_hero"]
    name_to_idx = {v["hero_name"]: int(k) for k, v in idx_to_hero.items()}
    n_heroes = int(bundle["num_heroes"])
    roles = bundle["roles"]
    role_to_idx = {r: i for i, r in enumerate(roles)}
    n_roles = len(roles)
    years = bundle["years"]
    year_to_idx = {int(y): i for i, y in enumerate(years)}
    n_years = len(years)
    n_feat = int(bundle["n_features"])

    row = np.zeros(n_feat, dtype=np.float32)
    mask_vec = np.zeros(3 * n_heroes + 2, dtype=np.float32)
    ally_r = np.zeros(n_roles, dtype=np.float32)
    enemy_r = np.zeros(n_roles, dtype=np.float32)
    ban_r = np.zeros(n_roles, dtype=np.float32)

    for nm in ally_names:
        i = name_to_idx[nm]
        row[i] = 1.0
        mask_vec[i] = 1.0
        r = idx_to_hero[str(i)].get("role", "Unknown")
        if r in role_to_idx:
            ally_r[role_to_idx[r]] += 1.0

    for nm in enemy_names:
        i = name_to_idx[nm]
        row[n_heroes + i] = 1.0
        mask_vec[n_heroes + i] = 1.0
        r = idx_to_hero[str(i)].get("role", "Unknown")
        if r in role_to_idx:
            enemy_r[role_to_idx[r]] += 1.0

    for nm in ban_names:
        i = name_to_idx[nm]
        row[2 * n_heroes + i] = 1.0
        mask_vec[2 * n_heroes + i] = 1.0
        r = idx_to_hero[str(i)].get("role", "Unknown")
        if r in role_to_idx:
            ban_r[role_to_idx[r]] += 1.0

    off = 3 * n_heroes
    side_val = 0.0 if side == "Blue" else 1.0
    row[off] = side_val
    row[off + 1] = float(pick_step)
    mask_vec[off] = side_val
    mask_vec[off + 1] = float(pick_step)
    off += 2

    # Step one-hot (10)
    row[off + pick_step - 1] = 1.0
    off += 10

    # Role counts (15)
    row[off : off + n_roles] = ally_r
    row[off + n_roles : off + 2 * n_roles] = enemy_r
    row[off + 2 * n_roles : off + 3 * n_roles] = ban_r
    off += 3 * n_roles

    # Year one-hot & ban context
    if year in year_to_idx:
        row[off + year_to_idx[year]] = 1.0
    off += n_years
    row[off] = len(ban_names) / 10.0
    row[off + 1] = 1.0 if year >= 2024 else 0.0

    return row[None, :], mask_vec[None, :]


def predict_probs(bundle: Dict, X_row: np.ndarray, model_choice: str) -> np.ndarray:
    n_heroes = int(bundle["num_heroes"])
    X_s = X_row.copy()
    cont_cols = bundle["cont_cols"]
    X_s[:, cont_cols] = bundle["scaler"].transform(X_s[:, cont_cols])

    def _p(clf, X_in):
        return align_proba_to_all_classes(clf.predict_proba(X_in), clf.classes_, n_heroes)

    if model_choice == "V2 Soft Ensemble (Champion)":
        w = bundle["weights"]
        return (
            w["mlp2"] * _p(bundle["mlp2"], X_s)
            + w["mlp3"] * _p(bundle["mlp3"], X_s)
            + w["mlp1"] * _p(bundle["mlp1"], X_s)
            + w["lr"] * _p(bundle["lr"], X_s)
            + w["rf"] * _p(bundle["rf"], X_row)
        )
    if model_choice == "Logistic Regression (alpha=1.0)":
        return _p(bundle["lr"], X_s)
    if model_choice == "MLP-Wide (512, 256)":
        return _p(bundle["mlp2"], X_s)
    if model_choice == "MLP (256, 128)":
        return _p(bundle["mlp1"], X_s)
    return _p(bundle["rf"], X_row)


def main() -> None:
    bundle, hero_map, ab_df = load_assets()

    st.title("🎮 PickCraft ML — Next-Pick Draft Predictor")
    st.caption(
        "Game-Agnostic Esports Draft Assistant  •  CSE 3812 AI Lab (Fall 2026, Sec F)  •  "
        "Champion V2 Soft Ensemble (Top-5: 62.24% | Top-10: 81.28% | Top-20: 93.88%)"
    )

    if bundle is None:
        st.error(
            "Trained ensemble artifact `models/enriched_ensemble.joblib` not found. "
            "Run `python src/improve_models.py` first to train and save the champion bundle."
        )
        st.stop()

    idx_to_hero = hero_map["idx_to_hero"]
    all_names = sorted(v["hero_name"] for v in idx_to_hero.values())
    n_heroes = int(bundle["num_heroes"])

    # Sidebar controls
    with st.sidebar:
        st.header("⚙️ Draft Settings")
        model_choice = st.selectbox(
            "Model",
            [
                "V2 Soft Ensemble (Champion)",
                "Logistic Regression (alpha=1.0)",
                "MLP-Wide (512, 256)",
                "MLP (256, 128)",
                "Random Forest (200 trees)",
            ],
        )
        side = st.radio("Your Team Side", ["Blue", "Red"], horizontal=True)
        year = st.selectbox("Meta Year / Patch Era", sorted(bundle["years"], reverse=True), index=0)
        top_k = st.slider("Recommendations to Show (Top-K)", min_value=3, max_value=15, value=5)
        st.divider()
        st.markdown(
            "**Verified Test Metrics (19,440 states)**\n"
            "- Top-1: **23.49%** *(vs 0.75% random)*\n"
            "- Top-5: **62.24%** *(vs 3.76% random)*\n"
            "- Top-10: **81.28%**\n"
            "- Top-15: **89.70%**\n"
            "- Top-20: **93.88%**\n"
            "- Illegal Picks After Masking: **0.00%**"
        )

    # Draft inputs
    c1, c2, c3 = st.columns(3)
    with c1:
        ban_names = st.multiselect("🚫 Banned Heroes (up to 10)", all_names, max_selections=10)
    avail_after_bans = [n for n in all_names if n not in ban_names]
    with c2:
        ally_names = st.multiselect("🟦 Allied Picks (max 4)", avail_after_bans, max_selections=4)
    avail_after_ally = [n for n in avail_after_bans if n not in ally_names]
    with c3:
        enemy_names = st.multiselect("🟥 Enemy Picks (max 5)", avail_after_ally, max_selections=5)

    inferred_step = min(max(len(ally_names) + len(enemy_names) + 1, 1), 10)
    pick_step = st.slider("Draft Pick Step (auto-estimated from current picks)", 1, 10, inferred_step)

    # Predict
    X_row, mask_vec = build_single_feature_vector(bundle, hero_map, ally_names, enemy_names, ban_names, side, pick_step, year)
    raw_proba = predict_probs(bundle, X_row, model_choice)
    masked_proba = apply_legal_pick_mask(raw_proba, mask_vec, n_heroes)[0]

    # Top-K table
    top_idx = np.argsort(masked_proba)[::-1][:top_k]
    recs = []
    for rank, idx in enumerate(top_idx, start=1):
        meta = idx_to_hero[str(int(idx))]
        recs.append(
            {
                "Rank": rank,
                "Hero": meta["hero_name"],
                "Role": meta.get("role", "Unknown"),
                "Probability (%)": round(float(masked_proba[idx]) * 100, 2),
            }
        )
    rec_df = pd.DataFrame(recs)

    st.divider()
    left, right = st.columns([1.25, 1])
    with left:
        st.subheader(f"🏆 Top-{top_k} Legal Next-Pick Recommendations")
        st.dataframe(rec_df, use_container_width=True, hide_index=True)

        # Suggested role distribution across remaining legal probability mass
        role_probs: Dict[str, float] = {}
        for i in range(n_heroes):
            r = idx_to_hero[str(i)].get("role", "Unknown")
            if r != "Unknown":
                role_probs[r] = role_probs.get(r, 0.0) + float(masked_proba[i])
        if role_probs:
            best_role = max(role_probs.items(), key=lambda kv: kv[1])
            st.info(f"💡 **Most Likely Role Needed (from hero probabilities):** **{best_role[0]}** ({best_role[1]*100:.1f}% mass)")

    with right:
        st.subheader("📊 Confidence Bar Chart")
        chart_df = rec_df.set_index("Hero")[["Probability (%)"]].sort_values("Probability (%)", ascending=True)
        st.bar_chart(chart_df, horizontal=True)

    # Expandable model comparison reference
    with st.expander("📈 View Full Verified Model Comparison (19,440 Test Samples)"):
        if ab_df is not None:
            st.dataframe(ab_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
