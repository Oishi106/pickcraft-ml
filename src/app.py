"""PickCraft ML — Esports Broadcast-Style Live Draft Predictor (Streamlit).

Powered by the champion V2 Soft Ensemble (435 enriched features: hero picks,
bans, side, step one-hot, verified IKL role counts, tournament year & ban era).

Run:
    streamlit run src/app.py
"""

from __future__ import annotations

import html
import json
import os
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List

import altair as alt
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
    initial_sidebar_state="expanded",
)

ROLE_STYLES = {
    "Roamer": ("#b8d9cb", "#23614b", "#e6f2ed"),
    "Farm Lane": ("#e8cfa5", "#8a5a18", "#fcf3e4"),
    "Clash Lane": ("#e7b8b0", "#8f3428", "#faeae7"),
    "Mid Lane": ("#d2c4e0", "#553d73", "#f2edf7"),
    "Jungler": ("#b7cfd9", "#24576b", "#e8f2f6"),
    "Unknown": ("#d5cdc2", "#5c534a", "#f0ebe3"),
}

CUSTOM_CSS = """
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

  html, body, [class*="css"] {
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif;
  }

  /* #4 Warm Alabaster — Soft Cream + Deep Espresso + Terracotta & Forest */
  .stApp {
    background-color: #f5f1ea;
    background-image:
      radial-gradient(ellipse 75% 40% at 15% -5%, rgba(194, 101, 59, 0.06), transparent 60%),
      radial-gradient(ellipse 60% 40% at 92% 2%, rgba(47, 122, 95, 0.05), transparent 55%);
    color: #241f1b;
  }

  [data-testid="stHeader"] {
    background: rgba(245, 241, 234, 0.88);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid rgba(118, 108, 99, 0.14);
  }

  [data-testid="stSidebar"] {
    background-color: #fffdf9;
    border-right: 1px solid #e4dcd0;
  }

  [data-testid="stSidebar"] h3 {
    color: #241f1b !important;
    font-weight: 700 !important;
    letter-spacing: -0.01em;
  }

  .block-container {
    padding-top: 2.2rem;
    padding-bottom: 2.5rem;
    max-width: 1220px;
  }

  /* Warm Espresso Hero Banner */
  .hero-banner {
    background:
      radial-gradient(circle at 88% 20%, rgba(194, 101, 59, 0.24), transparent 48%),
      linear-gradient(125deg, #27221e 0%, #3d322a 100%);
    border: 1px solid #4a3d33;
    border-radius: 16px;
    padding: 22px 28px;
    margin-bottom: 18px;
    box-shadow: 0 10px 28px rgba(39, 34, 30, 0.18);
  }

  .hero-eyebrow {
    display: inline-block;
    font-size: 0.70rem;
    font-weight: 600;
    letter-spacing: 0.9px;
    text-transform: uppercase;
    color: #f3b391;
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(243, 179, 145, 0.32);
    padding: 3.5px 11px;
    border-radius: 999px;
    margin-bottom: 10px;
  }

  .hero-title {
    font-size: 2.02rem;
    font-weight: 800;
    color: #faf7f2;
    margin: 0 0 6px 0;
    letter-spacing: -0.025em;
    line-height: 1.15;
  }

  .hero-title span {
    color: #f3b391;
  }

  .hero-sub {
    font-size: 0.90rem;
    color: #d6cabd;
    margin: 0;
  }

  .hero-chips {
    margin-top: 13px;
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }

  .hero-chip {
    font-size: 0.75rem;
    font-weight: 500;
    color: #ede6dc;
    background: rgba(255, 255, 255, 0.10);
    border: 1px solid rgba(255, 255, 255, 0.18);
    padding: 4px 11px;
    border-radius: 8px;
  }

  .hero-chip strong { color: #ffffff; font-weight: 700; }

  /* Warm editorial KPI cards */
  .kpi-row {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin: 14px 0 20px 0;
  }

  .kpi-card {
    background: #fffdf9;
    border: 1px solid #e4dcd0;
    border-radius: 13px;
    padding: 14px 16px;
    box-shadow: 0 3px 12px rgba(36, 31, 27, 0.05);
    position: relative;
    overflow: hidden;
  }

  .kpi-card::before {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 3px;
    background: #c2653b;
  }

  .kpi-card.blue::before { background: #3b6e82; }
  .kpi-card.gold::before { background: #2f7a5f; }
  .kpi-card.emerald::before { background: #9c7244; }

  .kpi-label {
    font-size: 0.69rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.6px;
    color: #766c63;
    margin-bottom: 6px;
  }

  .kpi-val {
    font-size: 1.56rem;
    font-weight: 800;
    color: #241f1b;
    line-height: 1.1;
    letter-spacing: -0.02em;
  }

  .kpi-sub {
    font-size: 0.75rem;
    color: #2f7a5f;
    font-weight: 700;
    margin-top: 4px;
  }

  .kpi-sub.muted { color: #8c8176; font-weight: 500; }

  .panel-title {
    font-size: 1.02rem;
    font-weight: 700;
    color: #241f1b;
    letter-spacing: -0.01em;
    margin: 0 0 11px 0;
  }

  /* Recommendation Cards */
  .rec-card {
    background: #fffdf9;
    border: 1px solid #e4dcd0;
    border-radius: 12px;
    padding: 12px 15px;
    margin-bottom: 9px;
    box-shadow: 0 2px 8px rgba(36, 31, 27, 0.04);
    transition: border-color 0.16s ease, transform 0.16s ease, box-shadow 0.16s ease;
  }

  .rec-card:hover {
    border-color: #d99d80;
    box-shadow: 0 5px 14px rgba(194, 101, 59, 0.10);
    transform: translateY(-1px);
  }

  .rec-card.rank-1 {
    border: 1.5px solid #d99d80;
    background: #fbf5ef;
    box-shadow: 0 6px 18px rgba(194, 101, 59, 0.10);
  }

  .rec-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 8px;
  }

  .rec-left {
    display: flex;
    align-items: center;
    gap: 11px;
    min-width: 0;
  }

  .rank-badge {
    width: 28px;
    height: 28px;
    border-radius: 8px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 0.82rem;
    flex-shrink: 0;
    background: #f0ebe3;
    color: #5c534a;
    border: 1px solid #ddd4c7;
  }

  .rank-badge.r1 {
    background: #c2653b;
    color: #ffffff;
    border: none;
    box-shadow: 0 2px 8px rgba(194, 101, 59, 0.30);
  }
  .rank-badge.r2 {
    background: #2f7a5f;
    color: #ffffff;
    border: none;
  }
  .rank-badge.r3 {
    background: #5c534a;
    color: #ffffff;
    border: none;
  }

  .hero-name {
    font-size: 0.97rem;
    font-weight: 700;
    color: #241f1b;
    margin-right: 7px;
  }

  .role-pill {
    display: inline-block;
    font-size: 0.68rem;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 999px;
    vertical-align: middle;
  }

  .rec-right {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-shrink: 0;
  }

  .prob-text {
    font-size: 1.03rem;
    font-weight: 800;
    color: #3b332c;
    font-variant-numeric: tabular-nums;
  }

  .rank-1 .prob-text { color: #a94f27; }

  .lift-pill {
    font-size: 0.68rem;
    font-weight: 600;
    color: #23614b;
    background: #e6f2ed;
    border: 1px solid #b8d9cb;
    padding: 2px 8px;
    border-radius: 999px;
  }

  .bar-track {
    width: 100%;
    height: 6px;
    background: #ebe4d9;
    border-radius: 999px;
    overflow: hidden;
  }

  .bar-fill {
    height: 100%;
    border-radius: 999px;
    background: #bfb5a7;
  }

  .rank-1 .bar-fill {
    background: linear-gradient(90deg, #a94f27, #d97b52);
  }

  .role-callout {
    background: #fbf5ef;
    border: 1px solid #e4baa3;
    border-left: 3px solid #c2653b;
    border-radius: 10px;
    padding: 11px 14px;
    margin-top: 10px;
    font-size: 0.84rem;
    color: #3b332c;
  }

  /* Sidebar metric boxes */
  .sidebar-box {
    background: #f6f1e8;
    border: 1px solid #e4dcd0;
    border-radius: 11px;
    padding: 12px 13px;
    margin-bottom: 10px;
    font-size: 0.79rem;
    line-height: 1.6;
    color: #5c534a;
  }

  .sidebar-box h4 {
    margin: 0 0 6px 0;
    font-size: 0.70rem;
    text-transform: uppercase;
    letter-spacing: 0.7px;
    color: #a94f27;
    font-weight: 800;
  }

  .sidebar-row {
    display: flex;
    justify-content: space-between;
    padding: 2px 0;
    border-bottom: 1px dashed #dfd6c8;
  }

  .sidebar-row:last-child { border-bottom: none; }
  .sidebar-row strong { color: #241f1b; font-weight: 700; font-variant-numeric: tabular-nums; }

  /* Preset & action buttons */
  div.stButton > button {
    border-radius: 10px;
    border: 1px solid #d8cfc2;
    background: #fffdf9;
    color: #241f1b;
    font-weight: 600;
    font-size: 0.82rem;
    padding: 0.48rem 0.85rem;
    box-shadow: 0 2px 6px rgba(36, 31, 27, 0.05);
    transition: all 0.16s ease;
  }

  div.stButton > button:hover {
    border-color: #c2653b;
    background: #f9ece4;
    color: #8f401d;
  }

  /* Warm Alabaster Multiselect inputs & crisp Terracotta tag pills */
  [data-testid="stMultiSelect"] > label p {
    font-weight: 700 !important;
    font-size: 0.85rem !important;
    color: #241f1b !important;
  }

  [data-baseweb="select"] > div {
    background-color: #fffdf9 !important;
    border-color: #dcd3c6 !important;
    border-radius: 10px !important;
  }

  [data-baseweb="select"] > div:hover {
    border-color: #c2653b !important;
  }

  [data-baseweb="tag"] {
    background-color: #f9ece4 !important;
    border: 1px solid #e4baa3 !important;
    border-radius: 7px !important;
    color: #8f401d !important;
    padding: 2px 6px !important;
  }

  [data-baseweb="tag"] span {
    color: #8f401d !important;
    font-weight: 600 !important;
    font-size: 0.80rem !important;
  }

  [data-baseweb="tag"] svg {
    fill: #8f401d !important;
  }

  [data-testid="stVegaLiteChart"] {
    background: #fffdf9;
    border: 1px solid #e4dcd0;
    border-radius: 12px;
    padding: 8px 6px 4px 6px;
    overflow: hidden;
    box-shadow: 0 2px 8px rgba(36, 31, 27, 0.04);
  }

  [data-testid="stExpander"] {
    background: #fffdf9;
    border: 1px solid #e4dcd0;
    border-radius: 12px;
  }
</style>
"""


DEFAULT_MODEL_RELEASE_URL = (
    "https://github.com/Oishi106/pickcraft-ml/releases/download/v1.0/enriched_ensemble.joblib"
)


def _ensure_model_bundle(bundle_path: Path) -> Path | None:
    """Use local joblib bundle if present; otherwise download once from GitHub Releases."""
    if bundle_path.exists() and bundle_path.stat().st_size > 1_000_000:
        return bundle_path

    url = os.environ.get("PICKCRAFT_MODEL_URL", "").strip()
    if not url:
        try:
            url = str(st.secrets.get("MODEL_URL", "")).strip()
        except Exception:
            url = ""
    if not url:
        url = DEFAULT_MODEL_RELEASE_URL

    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = bundle_path.with_suffix(".joblib.part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "PickCraft-ML-Streamlit"})
        with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_path, "wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        if tmp_path.stat().st_size < 1_000_000:
            tmp_path.unlink(missing_ok=True)
            return None
        tmp_path.replace(bundle_path)
        return bundle_path
    except Exception:
        tmp_path.unlink(missing_ok=True)
        return None


@st.cache_resource(show_spinner="Loading PickCraft ML ensemble & hero registry...")
def load_assets():
    full_path = resolve_path("models/enriched_ensemble.joblib")
    cloud_path = resolve_path("models/cloud_ensemble.joblib")
    hero_map_path = resolve_path("data/processed/hero_map.json")
    ab_path = resolve_path("results/ablation_improvement.csv")
    role_path = resolve_path("results/role_prediction_boosted.csv")

    with open(hero_map_path, "r", encoding="utf-8") as f:
        hero_map = json.load(f)

    # On Streamlit Community Cloud (1 GB RAM), load the 10.2 MB LogReg + 3xMLP bundle
    # to avoid OOM from the 200-tree Random Forest (~2.78M nodes). Locally, prefer full bundle.
    on_cloud = Path("/mount/src").exists() or os.environ.get("PICKCRAFT_CLOUD_SLIM") == "1"
    bundle = None
    if not on_cloud and full_path.exists() and full_path.stat().st_size > 1_000_000:
        bundle = joblib.load(full_path)
    elif cloud_path.exists() and cloud_path.stat().st_size > 100_000:
        bundle = joblib.load(cloud_path)
    else:
        ready_path = _ensure_model_bundle(full_path)
        bundle = joblib.load(ready_path) if ready_path is not None else None

    ab_df = pd.read_csv(ab_path) if ab_path.exists() else None
    role_df = pd.read_csv(role_path) if role_path.exists() else None
    return bundle, hero_map, ab_df, role_df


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

    row[off + pick_step - 1] = 1.0
    off += 10

    row[off : off + n_roles] = ally_r
    row[off + n_roles : off + 2 * n_roles] = enemy_r
    row[off + 2 * n_roles : off + 3 * n_roles] = ban_r
    off += 3 * n_roles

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

    if model_choice in ("V2 Soft Ensemble (Champion)", "Cloud Soft Ensemble (LogReg + 3×MLP)"):
        w = bundle["weights"]
        probs = (
            w["mlp2"] * _p(bundle["mlp2"], X_s)
            + w["mlp3"] * _p(bundle["mlp3"], X_s)
            + w["mlp1"] * _p(bundle["mlp1"], X_s)
            + w["lr"] * _p(bundle["lr"], X_s)
        )
        if bundle.get("rf") is not None and w.get("rf", 0.0) > 0:
            probs = probs + w["rf"] * _p(bundle["rf"], X_row)
        return probs
    if model_choice == "Logistic Regression (alpha=1.0)":
        return _p(bundle["lr"], X_s)
    if model_choice == "MLP-Wide (512, 256)":
        return _p(bundle["mlp2"], X_s)
    if model_choice == "MLP (256, 128)":
        return _p(bundle["mlp1"], X_s)
    if bundle.get("rf") is not None:
        return _p(bundle["rf"], X_row)
    return _p(bundle["mlp2"], X_s)


def apply_preset(bans: List[str], allies: List[str], enemies: List[str], side: str, year: int) -> None:
    st.session_state["bans"] = bans
    st.session_state["allies"] = allies
    st.session_state["enemies"] = enemies
    st.session_state["side"] = side
    st.session_state["year"] = year


def render_recommendation_cards(recs: List[Dict]) -> None:
    max_p = max((r["prob"] for r in recs), default=1.0)
    parts = []
    for r in recs:
        rank = r["rank"]
        card_cls = "rec-card rank-1" if rank == 1 else "rec-card"
        badge_cls = "rank-badge r1" if rank == 1 else ("rank-badge r2" if rank == 2 else ("rank-badge r3" if rank == 3 else "rank-badge"))
        border_c, text_c, bg_c = ROLE_STYLES.get(r["role"], ROLE_STYLES["Unknown"])
        bar_w = max(min((r["prob"] / max(max_p, 1e-6)) * 100.0, 100.0), 4.0)
        hero_esc = html.escape(r["hero"])
        role_esc = html.escape(r["role"])
        parts.append(
            f'<div class="{card_cls}">'
            f'  <div class="rec-top">'
            f'    <div class="rec-left">'
            f'      <span class="{badge_cls}">#{rank}</span>'
            f'      <div>'
            f'        <span class="hero-name">{hero_esc}</span>'
            f'        <span class="role-pill" style="color:{text_c};background:{bg_c};border:1px solid {border_c};">{role_esc}</span>'
            f'      </div>'
            f'    </div>'
            f'    <div class="rec-right">'
            f'      <span class="lift-pill">{r["lift"]:.1f}× random</span>'
            f'      <span class="prob-text">{r["prob"]:.2f}%</span>'
            f'    </div>'
            f'  </div>'
            f'  <div class="bar-track"><div class="bar-fill" style="width:{bar_w:.1f}%;"></div></div>'
            f'</div>'
        )
    st.markdown("\n".join(parts), unsafe_allow_html=True)


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    bundle, hero_map, ab_df, role_df = load_assets()

    st.markdown(
        '<div class="hero-banner">'
        '  <div class="hero-eyebrow">CSE 3812 AI Lab &bull; Fall 2026 &bull; Esports Draft Intelligence</div>'
        '  <h1 class="hero-title">🎮 <span>PickCraft ML</span> — Next-Pick Draft Predictor</h1>'
        '  <p class="hero-sub">A game-agnostic machine learning framework trained on 98,170 real professional MOBA draft decisions (2020–2026).</p>'
        '  <div class="hero-chips">'
        '    <span class="hero-chip">Champion: <strong>V2 Soft Ensemble</strong></span>'
        '    <span class="hero-chip">Top-5: <strong>62.24%</strong></span>'
        '    <span class="hero-chip">Top-10: <strong>81.28%</strong></span>'
        '    <span class="hero-chip">Top-15: <strong>89.70%</strong></span>'
        '    <span class="hero-chip">Top-20: <strong>93.88%</strong></span>'
        '    <span class="hero-chip">Illegal Picks: <strong>0.00%</strong></span>'
        '  </div>'
        '</div>',
        unsafe_allow_html=True,
    )

    if bundle is None:
        st.error(
            "Model bundle `models/enriched_ensemble.joblib` not found locally and could not be downloaded from "
            "GitHub Release `v1.0` yet. Upload `enriched_ensemble.joblib` to "
            "`https://github.com/Oishi106/pickcraft-ml/releases/tag/v1.0` (or run `python src/improve_models.py` locally)."
        )
        st.stop()

    idx_to_hero = hero_map["idx_to_hero"]
    all_names = sorted(v["hero_name"] for v in idx_to_hero.values())
    n_heroes = int(bundle["num_heroes"])
    years_desc = sorted(bundle["years"], reverse=True)

    if "bans" not in st.session_state:
        st.session_state["bans"] = []
        st.session_state["allies"] = []
        st.session_state["enemies"] = []
        st.session_state["side"] = "Blue"
        st.session_state["year"] = years_desc[0]

    # One-click live demo buttons
    b1, b2, b3, _ = st.columns([1.5, 1.4, 0.85, 1.9])
    with b1:
        if st.button("⚡ Demo 1: Arli Synergy (51.6%)", use_container_width=True):
            apply_preset(["Dolia", "Da Qiao"], ["Arli"], ["Shen Mengxi"], "Blue", 2026)
            st.rerun()
    with b2:
        if st.button("🛡️ Demo 2: Heavy Ban Masking", use_container_width=True):
            apply_preset(["Master Luban", "Dunshan", "Zhang Fei"], ["Arli"], ["Shen Mengxi"], "Blue", 2026)
            st.rerun()
    with b3:
        if st.button("↺ Clear All", use_container_width=True):
            apply_preset([], [], [], "Blue", years_desc[0])
            st.rerun()

    # Sidebar controls + clean info cards
    with st.sidebar:
        st.markdown("### ⚙️ Draft Settings")
        has_rf = bundle.get("rf") is not None
        model_options = [
            "V2 Soft Ensemble (Champion)" if has_rf else "Cloud Soft Ensemble (LogReg + 3×MLP)",
            "Logistic Regression (alpha=1.0)",
            "MLP-Wide (512, 256)",
            "MLP (256, 128)",
        ]
        if has_rf:
            model_options.append("Random Forest (200 trees)")
        model_choice = st.selectbox("Prediction Model", model_options)
        if not has_rf:
            st.caption("Cloud mode (1 GB RAM) runs LogReg + 3×MLP (10.2 MB). Full 200-tree RF runs locally.")
        side = st.radio("Your Team Side", ["Blue", "Red"], horizontal=True, key="side")
        year = st.selectbox("Meta Year / Patch Era", years_desc, key="year")
        top_k = st.slider("Recommendations (Top-K)", min_value=3, max_value=12, value=5)

        st.markdown(
            '<div class="sidebar-box">'
            '  <h4>133-Hero Test Metrics</h4>'
            '  <div class="sidebar-row"><span>Top-1 (vs 0.75% rand)</span><strong>23.49%</strong></div>'
            '  <div class="sidebar-row"><span>Top-3 (vs 2.26% rand)</span><strong>47.88%</strong></div>'
            '  <div class="sidebar-row"><span>Top-5 (vs 3.76% rand)</span><strong>62.24%</strong></div>'
            '  <div class="sidebar-row"><span>Top-10 Coverage</span><strong>81.28%</strong></div>'
            '  <div class="sidebar-row"><span>Top-15 Coverage</span><strong>89.70%</strong></div>'
            '  <div class="sidebar-row"><span>Top-20 Coverage</span><strong>93.88%</strong></div>'
            '  <div class="sidebar-row"><span>Illegal After Masking</span><strong>0.00%</strong></div>'
            '</div>'
            '<div class="sidebar-box">'
            '  <h4>5-Role Bonus Task</h4>'
            '  <div class="sidebar-row"><span>Overall Top-1 (vs 20%)</span><strong>57.96%</strong></div>'
            '  <div class="sidebar-row"><span>Late Pick 8–10 Top-1</span><strong>76.56%</strong></div>'
            '  <div class="sidebar-row"><span>Overall Top-2</span><strong>82.01%</strong></div>'
            '</div>',
            unsafe_allow_html=True,
        )

    # Draft inputs (no duplicate hero picks allowed)
    valid_bans = [n for n in st.session_state["bans"] if n in all_names]
    valid_allies = [n for n in st.session_state["allies"] if n in all_names and n not in valid_bans]
    valid_enemies = [n for n in st.session_state["enemies"] if n in all_names and n not in valid_bans and n not in valid_allies]
    st.session_state["bans"] = valid_bans
    st.session_state["allies"] = valid_allies
    st.session_state["enemies"] = valid_enemies

    # Full-width Bans row + 2-column Picks row (no cramped/clipped hero names!)
    ban_names = st.multiselect("🚫 Banned Heroes (up to 10)", all_names, max_selections=10, key="bans")
    avail_after_bans = [n for n in all_names if n not in ban_names]
    c2, c3 = st.columns(2)
    with c2:
        ally_names = st.multiselect("🟦 Allied Picks (max 4)", avail_after_bans, max_selections=4, key="allies")
    avail_after_ally = [n for n in avail_after_bans if n not in ally_names]
    with c3:
        enemy_names = st.multiselect("🟥 Enemy Picks (max 5)", avail_after_ally, max_selections=5, key="enemies")

    inferred_step = min(max(len(ally_names) + len(enemy_names) + 1, 1), 10)
    pick_step = st.slider("Draft Pick Step (auto-updated from current picks)", 1, 10, inferred_step)

    # Run prediction + Legal-Pick Masking
    X_row, mask_vec = build_single_feature_vector(bundle, hero_map, ally_names, enemy_names, ban_names, side, pick_step, year)
    raw_proba = predict_probs(bundle, X_row, model_choice)
    masked_proba = apply_legal_pick_mask(raw_proba, mask_vec, n_heroes)[0]

    legal_count = max(n_heroes - len(ban_names) - len(ally_names) - len(enemy_names), 1)
    uniform_prob = 1.0 / legal_count

    top_idx = np.argsort(masked_proba)[::-1][:top_k]
    recs = []
    for rank, idx in enumerate(top_idx, start=1):
        meta = idx_to_hero[str(int(idx))]
        prob_val = float(masked_proba[idx])
        recs.append(
            {
                "rank": rank,
                "hero": meta["hero_name"],
                "role": meta.get("role", "Unknown"),
                "prob": prob_val * 100.0,
                "lift": prob_val / uniform_prob,
            }
        )

    top1_prob = recs[0]["prob"]
    top1_lift = recs[0]["lift"]
    top_k_mass = sum(r["prob"] for r in recs)

    # Styled glass KPI cards
    st.markdown(
        f'<div class="kpi-row">'
        f'  <div class="kpi-card">'
        f'    <div class="kpi-label">Legal Heroes Left</div>'
        f'    <div class="kpi-val">{legal_count} <span style="font-size:0.95rem;color:#8c8176;">/ {n_heroes}</span></div>'
        f'    <div class="kpi-sub muted">{len(ban_names)+len(ally_names)+len(enemy_names)} masked to 0%</div>'
        f'  </div>'
        f'  <div class="kpi-card blue">'
        f'    <div class="kpi-label">Random Guess Chance</div>'
        f'    <div class="kpi-val">{uniform_prob*100:.2f}%</div>'
        f'    <div class="kpi-sub muted">Uniform baseline</div>'
        f'  </div>'
        f'  <div class="kpi-card gold">'
        f'    <div class="kpi-label">#1 Pick Confidence</div>'
        f'    <div class="kpi-val">{top1_prob:.1f}%</div>'
        f'    <div class="kpi-sub">▲ {top1_lift:.1f}× vs random</div>'
        f'  </div>'
        f'  <div class="kpi-card emerald">'
        f'    <div class="kpi-label">Top-{top_k} Coverage</div>'
        f'    <div class="kpi-val">{top_k_mass:.1f}%</div>'
        f'    <div class="kpi-sub muted">Combined shortlist mass</div>'
        f'  </div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.22, 1.0])
    with left:
        st.markdown(f'<div class="panel-title">🏆 Top-{top_k} Legal Next-Pick Recommendations</div>', unsafe_allow_html=True)
        render_recommendation_cards(recs)

        role_probs: Dict[str, float] = {}
        for i in range(n_heroes):
            r = idx_to_hero[str(i)].get("role", "Unknown")
            if r != "Unknown":
                role_probs[r] = role_probs.get(r, 0.0) + float(masked_proba[i])
        if role_probs:
            best_role = max(role_probs.items(), key=lambda kv: kv[1])
            st.markdown(
                f'<div class="role-callout">'
                f'💡 <strong>Most Likely Role Needed:</strong> <span style="color:#a94f27;font-weight:700;">{best_role[0]}</span> '
                f'({best_role[1]*100:.1f}% probability mass across verified-role heroes) &bull; '
                f'Side: <strong>{side}</strong> &bull; Step <strong>#{pick_step}</strong> &bull; Year <strong>{year}</strong>'
                f'</div>',
                unsafe_allow_html=True,
            )

    with right:
        st.markdown('<div class="panel-title">📊 Confidence Chart (Ranked High → Low)</div>', unsafe_allow_html=True)
        chart_df = pd.DataFrame(
            {
                "Hero": [r["hero"] for r in recs],
                "Role": [r["role"] for r in recs],
                "Probability (%)": [round(r["prob"], 2) for r in recs],
                "vs Random": [f"{r['lift']:.1f}×" for r in recs],
                "IsTop": ["Rank #1" if r["rank"] == 1 else "Top-K" for r in recs],
            }
        )
        bar_chart = (
            alt.Chart(chart_df)
            .mark_bar(cornerRadiusEnd=6, height=24)
            .encode(
                x=alt.X(
                    "Probability (%):Q",
                    title="Probability (%)",
                    axis=alt.Axis(labelColor="#766c63", titleColor="#241f1b", gridColor="#ebe4d9", domainColor="#dfd6c8"),
                ),
                y=alt.Y(
                    "Hero:N",
                    sort="-x",
                    title=None,
                    axis=alt.Axis(labelColor="#241f1b", labelFontWeight="bold", labelFontSize=12, domainColor="#dfd6c8"),
                ),
                color=alt.Color(
                    "IsTop:N",
                    scale=alt.Scale(domain=["Rank #1", "Top-K"], range=["#c2653b", "#cfc5b8"]),
                    legend=None,
                ),
                tooltip=["Hero", "Role", "Probability (%)", "vs Random"],
            )
            .properties(height=max(260, top_k * 44), padding={"left": 8, "right": 14, "top": 12, "bottom": 8})
            .configure_view(strokeWidth=0, fill="#fffdf9")
            .configure(background="#fffdf9")
        )
        st.altair_chart(bar_chart, use_container_width=True)

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    with st.expander("📈 View Full Verified Model Comparisons (133-Hero & 5-Role Tasks)"):
        if ab_df is not None:
            st.markdown("**133-Hero Draft Prediction Progression (19,440 test samples)**")
            st.dataframe(ab_df, use_container_width=True, hide_index=True)
        if role_df is not None:
            st.markdown("**5-Class Next-Role Prediction (15,708 verified test samples)**")
            st.dataframe(role_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
