from pathlib import Path
import pandas as pd
import json

ROOT = Path("data/goal_prediction")

XG_FILE = Path(
    "data/goal_prediction/xg_data/processed/xgtables/"
    "historical_rolling/"
    "five_league_historical_xg_rolling_2017_2025.csv"
)

LEAGUES = [
    "epl",
    "laliga",
    "bundesliga",
    "serie_a",
    "ligue_1",
]

print("=" * 95)
print("GOAL DATASET AND HISTORICAL XG MATCHING READINESS AUDIT")
print("=" * 95)

xg = pd.read_csv(XG_FILE)

print("\nHISTORICAL XG DATASET")
print("Rows:", len(xg))
print("Columns:", len(xg.columns))
print("Full columns:")
print(xg.columns.tolist())

print("\nXG LEAGUE COUNTS:")
print(xg["league_slug"].value_counts().to_string())

print("\nXG DATE RANGE:")
print(pd.to_datetime(xg["date"]).agg(["min", "max"]))

print("\nXG SAMPLE:")
print(
    xg[
        [
            "league_slug", "date", "home", "away",
            "score", "home_xg", "away_xg",
            "home_team_xg_for_last5",
            "away_team_xg_for_last5",
        ]
    ].head(10).to_string(index=False)
)

for league in LEAGUES:
    folder = ROOT / league

    print("\n" + "=" * 95)
    print("LEAGUE:", league)
    print("=" * 95)

    for split in [
        "goal_train.csv",
        "goal_validation.csv",
        "goal_test.csv",
    ]:
        path = folder / split

        if not path.exists():
            print(f"\nMISSING: {path}")
            continue

        df = pd.read_csv(path)

        print(f"\n{split}")
        print("Rows:", len(df))
        print("Full columns:")
        print(df.columns.tolist())

        print("\nFirst three fixtures:")
        display_cols = [
            c for c in [
                "match_date",
                "home_team",
                "away_team",
                "full_time_home_goals",
                "full_time_away_goals",
            ]
            if c in df.columns
        ]

        print(df[display_cols].head(3).to_string(index=False))

        print("\nMissing target values:")
        targets = [
            "full_time_home_goals",
            "full_time_away_goals",
        ]

        for col in targets:
            if col in df.columns:
                print(col, df[col].isna().sum())

    metadata_path = folder / "metadata.json"

    if metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        print("\nFEATURE COUNT:", metadata.get("feature_count"))
        print("TARGETS:", metadata.get("target_columns"))
        print("SPLIT METHOD:", metadata.get("split_method"))

print("\nAUDIT COMPLETE")
