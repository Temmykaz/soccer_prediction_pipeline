
from pathlib import Path

import pandas as pd


def main():
    root = Path(__file__).resolve().parents[1]

    input_path = root / "data" / "processed" / "epl_features.csv"
    output_dir = root / "data" / "processed" / "modeling"

    print("Loading feature dataset...")
    df = pd.read_csv(input_path)

    required = [
        "match_date",
        "home_team",
        "away_team",
        "full_time_result",
        "home_team_elo",
        "away_team_elo",
        "elo_difference",
    ]

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["match_date"] = pd.to_datetime(
        df["match_date"],
        errors="coerce",
    )

    if df["match_date"].isna().any():
        raise ValueError("Some match dates are missing or invalid.")

    if df["full_time_result"].isna().any():
        raise ValueError("Some target labels are missing.")

    # Select the 32 historical form features.
    form_features = [
        column
        for column in df.columns
        if column.startswith((
            "home_team_last5_",
            "away_team_last5_",
            "home_team_home_last5_",
            "away_team_away_last5_",
        ))
    ]

    if len(form_features) != 32:
        raise ValueError(
            f"Expected 32 form features, found {len(form_features)}."
        )

    # Add calendar features.
    df["match_month"] = df["match_date"].dt.month
    df["match_day_of_week"] = df["match_date"].dt.day_of_week

    # Add the three pre-match Elo features.
    elo_features = [
        "home_team_elo",
        "away_team_elo",
        "elo_difference",
    ]

    feature_columns = [
        "home_team",
        "away_team",
        "match_month",
        "match_day_of_week",
    ] + form_features + elo_features

    # Keep match date for auditing, not as a predictor.
    selected = df[
        ["match_date"] + feature_columns + ["full_time_result"]
    ].copy()

    # Split by unique dates to prevent same-day leakage.
    unique_dates = sorted(selected["match_date"].unique())

    if len(unique_dates) < 10:
        raise ValueError(
            "Not enough unique match dates for chronological splitting."
        )

    train_end = int(len(unique_dates) * 0.70)
    validation_end = int(len(unique_dates) * 0.85)

    train_boundary = unique_dates[train_end]
    test_boundary = unique_dates[validation_end]

    train = selected[
        selected["match_date"] < train_boundary
    ].copy()

    validation = selected[
        (selected["match_date"] >= train_boundary)
        & (selected["match_date"] < test_boundary)
    ].copy()

    test = selected[
        selected["match_date"] >= test_boundary
    ].copy()

    if train.empty or validation.empty or test.empty:
        raise ValueError("One or more data splits are empty.")

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    train.to_csv(output_dir / "train.csv", index=False)
    validation.to_csv(output_dir / "validation.csv", index=False)
    test.to_csv(output_dir / "test.csv", index=False)

    print("\nChronological data preparation completed.")
    print(f"Total matches: {len(selected):,}")
    print(f"Predictor columns: {len(feature_columns)}")
    print(f"Form features: {len(form_features)}")
    print(f"Elo features: {len(elo_features)}")

    for name, split in [
        ("Training", train),
        ("Validation", validation),
        ("Testing", test),
    ]:
        print(f"\n{name}:")
        print(f"  Matches: {len(split):,}")
        print(f"  From: {split['match_date'].min().date()}")
        print(f"  To:   {split['match_date'].max().date()}")
        print(
            f"  Outcomes: "
            f"{split['full_time_result'].value_counts().to_dict()}"
        )

    print(f"\nFiles saved in: {output_dir}")


if __name__ == "__main__":
    main()
