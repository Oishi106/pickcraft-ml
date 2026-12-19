"""Step 3: Leak-free preprocessing & EDA for PickCraft ML.

Owner: Mahamuda Afroz (0112330106) — branch: logreg_0112330106

Converts sequential ban/pick draft logs into (3N + 2) supervised classification
rows: [allied_picks (N), enemy_picks (N), banned_heroes (N), side, pick_step] -> target hero.
Splits strictly by `match_id` (series level) to guarantee zero data leakage.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import GroupShuffleSplit

from utils import load_config, resolve_path, save_json

# Romanized display names for KPL-only heroes not present in the IKL global hero_list.csv
# Keeps plots and reports readable without missing CJK font glyphs.
KPL_ROMANIZED_NAMES: Dict[int, str] = {
    136: "Wu Zetian",
    138: "Wang Wei",
    144: "Cheng Yaojin",
    151: "Sun Quan",
    186: "Taiyi Zhenren",
    188: "Da Yu",
    194: "Su Lie",
    312: "Shen Mengxi",
    509: "Dunshan",
    511: "Zhu Bajie",
    515: "Chang'e",
    518: "Ma Chao",
    525: "Master Luban",
    527: "Meng Tian",
    529: "Pangu",
    540: "Jin Chan",
    544: "Zhao Huaizhen",
    548: "Ge Ya",
    549: "Xinmo Liu'er",
    550: "Kong Kong'er",
    583: "Flowborn (Assassin)",
    585: "Flowborn (Support)",
}


def build_hero_registry(
    drafts: pd.DataFrame,
    ikl_heroes: pd.DataFrame,
    kpl_heroes_json: List[dict],
) -> Tuple[Dict[int, int], Dict[str, Dict[str, object]]]:
    """Build deterministic hero_id -> dense index mapping with English names where available."""
    kpl_zh_map = {int(h["hero_id"]): str(h["hero"]) for h in kpl_heroes_json}
    ikl_meta = {
        int(r["Hero_ID"]): {
            "hero_name": str(r["Hero_Name"]).replace("_", " "),
            "hero_type": str(r["Hero_Tipe"]),
            "role": str(r["Default_Role"]).replace("_", " "),
        }
        for _, r in ikl_heroes.iterrows()
    }

    hero_ids = sorted(drafts["hero_id"].dropna().astype(int).unique().tolist())
    id_to_idx: Dict[int, int] = {}
    idx_to_hero: Dict[str, Dict[str, object]] = {}

    for idx, hid in enumerate(hero_ids):
        id_to_idx[hid] = idx
        if hid in ikl_meta:
            name = ikl_meta[hid]["hero_name"]
            role = ikl_meta[hid]["role"]
            hero_type = ikl_meta[hid]["hero_type"]
            mapped_from = "IKL"
        else:
            zh_name = kpl_zh_map.get(hid, f"Hero {hid}")
            name = KPL_ROMANIZED_NAMES.get(hid, f"Hero {hid}")
            role = "Unknown"
            hero_type = "Unknown"
            mapped_from = "KPL_only"

        idx_to_hero[str(idx)] = {
            "hero_id": hid,
            "hero_name": name,
            "kpl_zh_name": kpl_zh_map.get(hid, ""),
            "role": role,
            "hero_type": hero_type,
            "source": mapped_from,
        }

    return id_to_idx, idx_to_hero


def build_feature_matrices(
    drafts: pd.DataFrame,
    battles: pd.DataFrame,
    id_to_idx: Dict[int, int],
    picks_per_match: int = 10,
) -> Dict[str, np.ndarray]:
    """Slice each complete battle into pick-state snapshots of shape (3N + 2)."""
    num_heroes = len(id_to_idx)
    n_features = 3 * num_heroes + 2

    # Keep only complete battles with valid match_id and exact pick count
    battle_meta = battles[["battle_id", "match_id", "year", "complete"]].dropna(subset=["match_id"])
    battle_meta = battle_meta[battle_meta["complete"] == 1].drop_duplicates(subset=["battle_id"])
    meta_lookup = battle_meta.set_index("battle_id")[["match_id", "year"]].to_dict("index")

    drafts_sorted = drafts[drafts["battle_id"].isin(meta_lookup)].sort_values(["battle_id", "ord"])

    X_rows: List[np.ndarray] = []
    y_rows: List[int] = []
    groups: List[str] = []
    steps: List[int] = []
    sides: List[int] = []
    years: List[int] = []

    skipped_incomplete = 0
    for battle_id, grp in drafts_sorted.groupby("battle_id", sort=False):
        actions = grp[["side", "action", "hero_id"]].to_numpy()
        n_picks = int(np.sum(actions[:, 1] == "pick"))
        if n_picks != picks_per_match:
            skipped_incomplete += 1
            continue

        b_info = meta_lookup[battle_id]
        match_id = str(b_info["match_id"])
        year = int(b_info["year"]) if pd.notna(b_info["year"]) else -1

        blue_picks = np.zeros(num_heroes, dtype=np.uint8)
        red_picks = np.zeros(num_heroes, dtype=np.uint8)
        banned = np.zeros(num_heroes, dtype=np.uint8)

        pick_step = 0
        for side_str, action_str, hero_id in actions:
            if pd.isna(hero_id):
                continue
            h_idx = id_to_idx[int(hero_id)]
            side_is_blue = str(side_str).lower() == "blue"

            if action_str == "ban":
                banned[h_idx] = 1
            elif action_str == "pick":
                pick_step += 1
                row = np.zeros(n_features, dtype=np.float32)
                if side_is_blue:
                    row[:num_heroes] = blue_picks
                    row[num_heroes : 2 * num_heroes] = red_picks
                    side_val = 0
                else:
                    row[:num_heroes] = red_picks
                    row[num_heroes : 2 * num_heroes] = blue_picks
                    side_val = 1
                row[2 * num_heroes : 3 * num_heroes] = banned
                row[3 * num_heroes] = float(side_val)
                row[3 * num_heroes + 1] = float(pick_step)

                X_rows.append(row)
                y_rows.append(h_idx)
                groups.append(match_id)
                steps.append(pick_step)
                sides.append(side_val)
                years.append(year)

                # Update state AFTER creating snapshot (no future leakage!)
                if side_is_blue:
                    blue_picks[h_idx] = 1
                else:
                    red_picks[h_idx] = 1

    print(
        f"Built {len(X_rows):,} draft-pick samples from "
        f"{len(X_rows) // picks_per_match:,} complete battles "
        f"(skipped {skipped_incomplete} incomplete battles)."
    )

    return {
        "X": np.vstack(X_rows),
        "y": np.asarray(y_rows, dtype=np.int32),
        "groups": np.asarray(groups),
        "steps": np.asarray(steps, dtype=np.int32),
        "sides": np.asarray(sides, dtype=np.int32),
        "years": np.asarray(years, dtype=np.int32),
    }


def generate_eda_plots(
    drafts: pd.DataFrame,
    battles: pd.DataFrame,
    idx_to_hero: Dict[str, Dict[str, object]],
    id_to_idx: Dict[int, int],
    out_dir: Path,
) -> None:
    """Create concise, publication-ready EDA plots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    def hero_label(hid: int) -> str:
        idx = id_to_idx.get(int(hid))
        if idx is None:
            return str(hid)
        return str(idx_to_hero[str(idx)]["hero_name"])

    # 1. Top 20 most picked heroes
    picks = drafts[drafts["action"] == "pick"]
    top_picks = picks["hero_id"].value_counts().head(20)
    labels = [hero_label(hid) for hid in top_picks.index]

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x=top_picks.values, y=labels, palette="viridis", hue=labels, legend=False, ax=ax)
    ax.set_title("Top 20 Most Picked Heroes (KPL Pro Matches)")
    ax.set_xlabel("Total Picks")
    ax.set_ylabel("Hero")
    fig.tight_layout()
    fig.savefig(out_dir / "eda_top20_picked_heroes.png", dpi=150)
    plt.close(fig)

    # 2. Top 20 most banned heroes
    bans = drafts[drafts["action"] == "ban"]
    top_bans = bans["hero_id"].value_counts().head(20)
    ban_labels = [hero_label(hid) for hid in top_bans.index]

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x=top_bans.values, y=ban_labels, palette="magma", hue=ban_labels, legend=False, ax=ax)
    ax.set_title("Top 20 Most Banned Heroes (KPL Pro Matches)")
    ax.set_xlabel("Total Bans")
    ax.set_ylabel("Hero")
    fig.tight_layout()
    fig.savefig(out_dir / "eda_top20_banned_heroes.png", dpi=150)
    plt.close(fig)

    # 3. Complete battles per year
    comp = battles[battles["complete"] == 1]
    year_counts = comp["year"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(x=year_counts.index.astype(str), y=year_counts.values, color="#3b82f6", ax=ax)
    ax.set_title("Complete Battles by Year (KPL BP Dataset)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Number of Battles")
    for container in ax.containers:
        ax.bar_label(container, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "eda_battles_by_year.png", dpi=150)
    plt.close(fig)

    # 4. Blue vs Red win rate
    win_counts = comp["winner_side"].value_counts()
    fig, ax = plt.subplots(figsize=(6, 4.2))
    side_colors = {"blue": "#2563eb", "red": "#dc2626"}
    ordered_sides = [s for s in ["blue", "red"] if s in win_counts.index]
    vals = [int(win_counts[s]) for s in ordered_sides]
    bars = ax.bar(
        [s.capitalize() for s in ordered_sides],
        vals,
        color=[side_colors[s] for s in ordered_sides],
    )
    total = max(sum(vals), 1)
    for bar, v in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + total * 0.01,
            f"{v:,} ({v / total * 100:.1f}%)",
            ha="center",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title("Blue vs Red Side Wins (Complete Battles)")
    ax.set_ylabel("Number of Battles")
    fig.tight_layout()
    fig.savefig(out_dir / "eda_blue_vs_red_wins.png", dpi=150)
    plt.close(fig)

    # 5. Hero pick distribution (class imbalance)
    hero_counts = picks["hero_id"].value_counts().values
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(np.arange(1, len(hero_counts) + 1), hero_counts, color="#0f766e", linewidth=2)
    ax.fill_between(np.arange(1, len(hero_counts) + 1), hero_counts, alpha=0.2, color="#0f766e")
    ax.set_title("Hero Pick Frequency Distribution (Class Imbalance)")
    ax.set_xlabel("Hero Rank (Most to Least Picked)")
    ax.set_ylabel("Total Picks")
    fig.tight_layout()
    fig.savefig(out_dir / "eda_hero_class_imbalance.png", dpi=150)
    plt.close(fig)

    print(f"Saved 5 EDA plots to: {out_dir}")


def run_preprocessing() -> None:
    cfg = load_config()
    raw_dir = resolve_path(cfg["data"]["raw_dir"])
    processed_dir = resolve_path(cfg["data"]["processed_dir"])
    results_dir = resolve_path(cfg["data"]["results_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    drafts = pd.read_csv(raw_dir / "draft-actions.csv", encoding="utf-8")
    battles = pd.read_csv(raw_dir / "battles.csv", encoding="utf-8")
    ikl_heroes = pd.read_csv(raw_dir / "hero_list.csv", encoding="utf-8")
    with open(raw_dir / "heroes.json", "r", encoding="utf-8") as f:
        kpl_heroes_json = json.load(f)

    id_to_idx, idx_to_hero = build_hero_registry(drafts, ikl_heroes, kpl_heroes_json)
    data = build_feature_matrices(
        drafts,
        battles,
        id_to_idx,
        picks_per_match=int(cfg["draft"]["picks_per_match"]),
    )

    # Leak-free match_id-grouped split
    gss = GroupShuffleSplit(
        n_splits=1,
        test_size=float(cfg["data"]["test_size"]),
        random_state=int(cfg["project"]["random_seed"]),
    )
    train_idx, test_idx = next(gss.split(data["X"], data["y"], groups=data["groups"]))

    train_groups = set(data["groups"][train_idx])
    test_groups = set(data["groups"][test_idx])
    assert len(train_groups & test_groups) == 0, "Data leakage detected between train and test match_ids!"

    np.savez_compressed(
        processed_dir / "dataset.npz",
        X_train=data["X"][train_idx],
        y_train=data["y"][train_idx],
        X_test=data["X"][test_idx],
        y_test=data["y"][test_idx],
        step_train=data["steps"][train_idx],
        step_test=data["steps"][test_idx],
        side_train=data["sides"][train_idx],
        side_test=data["sides"][test_idx],
        year_train=data["years"][train_idx],
        year_test=data["years"][test_idx],
    )

    mapped_count = sum(1 for v in idx_to_hero.values() if v["source"] == "IKL")
    hero_map = {
        "game": cfg["project"]["game"],
        "num_heroes": len(id_to_idx),
        "num_features": int(data["X"].shape[1]),
        "english_mapped_heroes": mapped_count,
        "id_to_idx": {str(k): v for k, v in id_to_idx.items()},
        "idx_to_hero": idx_to_hero,
    }
    save_json(hero_map, processed_dir / "hero_map.json")

    split_summary = {
        "total_samples": int(len(data["y"])),
        "num_features": int(data["X"].shape[1]),
        "num_heroes": len(id_to_idx),
        "english_mapped_heroes": mapped_count,
        "train_samples": int(len(train_idx)),
        "test_samples": int(len(test_idx)),
        "train_unique_match_ids": len(train_groups),
        "test_unique_match_ids": len(test_groups),
        "match_id_overlap": 0,
        "train_unique_classes": int(len(np.unique(data["y"][train_idx]))),
        "test_unique_classes": int(len(np.unique(data["y"][test_idx]))),
    }
    save_json(split_summary, results_dir / "preprocessing_summary.json")

    print("=== PREPROCESSING SUMMARY ===")
    for k, v in split_summary.items():
        print(f"  {k}: {v}")

    generate_eda_plots(drafts, battles, idx_to_hero, id_to_idx, results_dir / "eda")


if __name__ == "__main__":
    run_preprocessing()
