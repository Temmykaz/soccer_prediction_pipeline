
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

FEATURES_PATH = ROOT / "data" / "processed" / "epl_features.csv"
MODELING_DIR = ROOT / "data" / "processed" / "modeling"

KEY_COLUMNS = [
    "match_date",
    "home_team",
    "away_team",
]

GOAL_COLUMNS = [
    "full_time_home_goals",
    "full_time_away_goals",
]

SPLITS = ["train", "validation", "test"]


def main():
    print("Loading historical feature dataset...")

    features = pd.read_csv(FEATURES_PATH)

    required = KEY_COLUMNS + GOAL_COLUMNS

    missing = [
        column for column in required
        if column not in features.columns
    ]

    if missing:
        raise ValueError(
            f"Historical dataset is missing columns: {missing}"
        )

    features["match_date"] = pd.to_datetime(
        features["match_date"],
        errors="coerce",
    )

    if features["match_date"].isna().any():
        raise ValueError("Invalid match dates found.")

    if features[GOAL_COLUMNS].isna().any().any():
        raise ValueError("Missing full-time goal values found.")

    if (features[GOAL_COLUMNS] < 0).any().any():
        raise ValueError("Negative goal values found.")

    if features.duplicated(KEY_COLUMNS).any():
        raise ValueError(
            "Duplicate matches found in historical feature dataset."
        )

    goals = features[KEY_COLUMNS + GOAL_COLUMNS].copy()

    print("\nPreparing goal-modelling datasets...")

    for split_name in SPLITS:
        modeling_path = MODELING_DIR / f"{split_name}.csv"

        modeling = pd.read_csv(modeling_path)

        modeling["match_date"] = pd.to_datetime(
            modeling["match_date"],
            errors="coerce",
        )

        if modeling["match_date"].isna().any():
            raise ValueError(
                f"Invalid dates in {split_name} dataset."
            )

        if modeling.duplicated(KEY_COLUMNS).any():
            raise ValueError(
                f"Duplicate matches found in {split_name} dataset."
            )

        merged = modeling.merge(
            goals,
            on=KEY_COLUMNS,
            how="left",
            validate="one_to_one",
            indicator=True,
        )

        unmatched = merged["_merge"] != "both"

        if unmatched.any():
            raise ValueError(
                f"{unmatched.sum()} matches in {split_name} "
                "could not be matched to historical goals."
            )

        merged = merged.drop(columns=["_merge"])

        if merged[GOAL_COLUMNS].isna().any().any():
            raise ValueError(
                f"Missing goal values in {split_name} dataset."
            )

        output_path = (
            MODELING_DIR / f"goal_{split_name}.csv"
        )

        merged.to_csv(output_path, index=False)

        print(f"\n{split_name.upper()}:")
        print(f"Matches: {len(merged):,}")
        print(f"From: {merged['match_date'].min().date()}")
        print(f"To:   {merged['match_date'].max().date()}")
        print(f"Saved: {output_path}")

    print("\nGoal-modelling datasets prepared successfully.")


if __name__ == "__main__":
    main()
