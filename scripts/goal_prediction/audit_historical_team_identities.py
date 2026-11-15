from pathlib import Path
import re
import unicodedata

import pandas as pd


ROOT = Path.cwd()

INPUT_FILE = (
    ROOT / "data" / "goal_prediction" / "xg_data"
    / "processed" / "xgtables" / "historical_understat"
    / "five_league_historical_xg_2017_2025.csv"
)

OUTPUT_DIR = (
    ROOT / "data" / "goal_prediction" / "xg_data"
    / "reports" / "historical_team_audit"
)


def normalize_team_name(name):
    """Conservative comparison key; does not change source names."""
    value = str(name).strip().lower()

    value = unicodedata.normalize("NFKD", value)
    value = "".join(
        char for char in value
        if not unicodedata.combining(char)
    )

    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_FILE)

    required = [
        "league",
        "league_slug",
        "season_year",
        "season_label",
        "home",
        "away",
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    inventory = []
    team_sets = {}
    collision_records = []

    print("=" * 85)
    print("HISTORICAL TEAM IDENTITY AUDIT")
    print("=" * 85)

    for (league, slug, year, season), group in df.groupby(
        ["league", "league_slug", "season_year", "season_label"]
    ):
        names = set(
            group["home"].dropna().astype(str).str.strip()
        ) | set(
            group["away"].dropna().astype(str).str.strip()
        )

        normalized_to_original = {}

        for name in sorted(names):
            key = normalize_team_name(name)
            normalized_to_original.setdefault(key, []).append(name)

        team_sets[(slug, int(year))] = {
            normalize_team_name(name): name
            for name in names
        }

        for key, originals in normalized_to_original.items():
            if len(originals) > 1:
                collision_records.append({
                    "league": league,
                    "season_label": season,
                    "normalized_name": key,
                    "original_names": " | ".join(originals),
                })

        inventory.append({
            "league": league,
            "league_slug": slug,
            "season_year": int(year),
            "season_label": season,
            "matches": len(group),
            "unique_teams": len(names),
            "team_names": " | ".join(sorted(names)),
        })

    inventory_df = pd.DataFrame(inventory).sort_values(
        ["league", "season_year"]
    )

    inventory_file = (
        OUTPUT_DIR / "team_season_inventory.csv"
    )

    inventory_df.to_csv(
        inventory_file,
        index=False
    )

    transitions = []

    for league_slug in sorted(df["league_slug"].unique()):
        league_name = df.loc[
            df["league_slug"] == league_slug,
            "league"
        ].iloc[0]

        years = sorted(
            df.loc[
                df["league_slug"] == league_slug,
                "season_year"
            ].dropna().astype(int).unique()
        )

        for previous_year, current_year in zip(
            years[:-1], years[1:]
        ):
            previous = team_sets[
                (league_slug, previous_year)
            ]

            current = team_sets[
                (league_slug, current_year)
            ]

            previous_keys = set(previous)
            current_keys = set(current)

            shared = sorted(
                previous_keys & current_keys
            )

            departed = sorted(
                previous_keys - current_keys
            )

            newcomers = sorted(
                current_keys - previous_keys
            )

            transitions.append({
                "league": league_name,
                "previous_season": f"{previous_year}_{str(previous_year + 1)[-2:]}",
                "current_season": f"{current_year}_{str(current_year + 1)[-2:]}",
                "previous_team_count": len(previous_keys),
                "current_team_count": len(current_keys),
                "continuing_teams": len(shared),
                "new_or_promoted_names": len(newcomers),
                "departed_or_relegated_names": len(departed),
                "continuing_team_names": " | ".join(
                    current[key] for key in shared
                ),
                "new_or_promoted_names_list": " | ".join(
                    current[key] for key in newcomers
                ),
                "departed_or_relegated_names_list": " | ".join(
                    previous[key] for key in departed
                ),
            })

    transitions_df = pd.DataFrame(transitions)

    transitions_file = (
        OUTPUT_DIR / "team_season_transitions.csv"
    )

    transitions_df.to_csv(
        transitions_file,
        index=False
    )

    collisions_df = pd.DataFrame(
        collision_records,
        columns=[
            "league",
            "season_label",
            "normalized_name",
            "original_names",
        ],
    )

    collisions_file = (
        OUTPUT_DIR / "team_name_normalization_collisions.csv"
    )

    collisions_df.to_csv(
        collisions_file,
        index=False
    )

    print("\nTEAM COUNTS BY LEAGUE AND SEASON:")
    print(
        inventory_df[
            [
                "league",
                "season_label",
                "matches",
                "unique_teams",
            ]
        ].to_string(index=False)
    )

    print("\nSEASON-TO-SEASON TRANSITIONS:")
    print(
        transitions_df[
            [
                "league",
                "previous_season",
                "current_season",
                "continuing_teams",
                "new_or_promoted_names",
                "departed_or_relegated_names",
            ]
        ].to_string(index=False)
    )

    print("\nNORMALIZATION COLLISIONS:")
    print("Total:", len(collisions_df))

    if not collisions_df.empty:
        print(collisions_df.to_string(index=False))
    else:
        print("No normalization collisions detected.")

    print("\nOUTPUT FILES:")
    print(inventory_file)
    print(transitions_file)
    print(collisions_file)

    print("\n" + "=" * 85)
    print("TEAM IDENTITY AUDIT COMPLETE")
    print("=" * 85)


if __name__ == "__main__":
    main()
