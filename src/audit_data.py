"""Step 2: Real-world dataset audit for KPL BP Dataset & IKL Hero List."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from utils import load_config, resolve_path, save_json


def run_audit() -> dict:
    cfg = load_config()
    raw_dir = resolve_path(cfg["data"]["raw_dir"])

    drafts = pd.read_csv(raw_dir / "draft-actions.csv", encoding="utf-8")
    battles = pd.read_csv(raw_dir / "battles.csv", encoding="utf-8")
    hero_list = pd.read_csv(raw_dir / "hero_list.csv", encoding="utf-8")
    with open(raw_dir / "heroes.json", "r", encoding="utf-8") as f:
        kpl_heroes = json.load(f)

    kpl_hero_ids = set(int(x) for x in drafts["hero_id"].dropna().astype(int).unique())
    kpl_json_ids = set(int(h["hero_id"]) for h in kpl_heroes)
    ikl_hero_ids = set(int(x) for x in hero_list["Hero_ID"].dropna().astype(int).unique())

    overlap = kpl_hero_ids & ikl_hero_ids
    only_in_kpl = sorted(kpl_hero_ids - ikl_hero_ids)
    only_in_ikl = sorted(ikl_hero_ids - kpl_hero_ids)

    # Check drafts completeness per battle
    picks_per_battle = drafts[drafts["action"] == "pick"].groupby("battle_id").size()
    bans_per_battle = drafts[drafts["action"] == "ban"].groupby("battle_id").size()

    summary = {
        "draft_actions_rows": int(len(drafts)),
        "draft_actions_columns": list(drafts.columns),
        "draft_actions_nulls": {k: int(v) for k, v in drafts.isna().sum().items()},
        "draft_actions_duplicates": int(drafts.duplicated().sum()),
        "action_value_counts": {k: int(v) for k, v in drafts["action"].value_counts().items()},
        "side_value_counts": {k: int(v) for k, v in drafts["side"].value_counts().items()},
        "unique_battles_in_drafts": int(drafts["battle_id"].nunique()),
        "battles_rows": int(len(battles)),
        "battles_unique_battle_id": int(battles["battle_id"].nunique()),
        "battles_unique_match_id": int(battles["match_id"].nunique()),
        "battles_complete_counts": {str(k): int(v) for k, v in battles["complete"].value_counts().items()},
        "battles_year_counts": {str(k): int(v) for k, v in battles["year"].value_counts().sort_index().items()},
        "battles_league_type_counts": {str(k): int(v) for k, v in battles["league_type"].value_counts().items()},
        "battles_match_id_nulls": int(battles["match_id"].isna().sum()),
        "picks_per_battle_distribution": {str(k): int(v) for k, v in picks_per_battle.value_counts().sort_index().items()},
        "bans_per_battle_distribution": {str(k): int(v) for k, v in bans_per_battle.value_counts().sort_index().items()},
        "kpl_draft_unique_heroes": int(len(kpl_hero_ids)),
        "kpl_heroes_json_count": int(len(kpl_json_ids)),
        "ikl_hero_list_count": int(len(ikl_hero_ids)),
        "hero_id_overlap_kpl_ikl": int(len(overlap)),
        "hero_ids_only_in_kpl": only_in_kpl,
        "hero_ids_only_in_ikl": only_in_ikl,
    }

    # Show Chinese names for any KPL-only heroes so we can verify cleanly
    kpl_name_map = {int(h["hero_id"]): h["hero"] for h in kpl_heroes}
    summary["kpl_only_hero_names"] = {str(hid): kpl_name_map.get(hid, "UNKNOWN") for hid in only_in_kpl}

    # Verify overlapping hero IDs have sensible names
    sample_check = []
    for _, row in hero_list.head(10).iterrows():
        hid = int(row["Hero_ID"])
        sample_check.append(
            {
                "hero_id": hid,
                "english_name": str(row["Hero_Name"]),
                "kpl_zh_name": kpl_name_map.get(hid, "NOT_IN_KPL"),
                "role": str(row["Default_Role"]),
            }
        )
    summary["sample_id_mapping_check"] = sample_check

    # Save audit report
    out_path = resolve_path("results/data_audit.json")
    save_json(summary, out_path)

    print("=== DATASET AUDIT SUMMARY ===")
    for k in [
        "draft_actions_rows",
        "unique_battles_in_drafts",
        "battles_rows",
        "battles_unique_match_id",
        "draft_actions_duplicates",
        "battles_match_id_nulls",
        "kpl_draft_unique_heroes",
        "ikl_hero_list_count",
        "hero_id_overlap_kpl_ikl",
        "hero_ids_only_in_kpl",
        "battles_year_counts",
        "picks_per_battle_distribution",
        "bans_per_battle_distribution",
    ]:
        print(f"  {k}: {summary[k]}")
    print(f"  kpl_only_hero_names: {summary['kpl_only_hero_names']}")
    print(f"  Saved full audit to: {out_path}")
    return summary


if __name__ == "__main__":
    run_audit()
