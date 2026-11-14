from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "data/processed/"
    "epl_features_with_2627_validation.csv"
)

OUTPUT_DIR = (
    ROOT / "data/processed/modeling_independent"
)

TARGET = "full_time_result"

CATEGORICAL_COLUMNS = [
    "home_team",
    "away_team",
]

ELO_COLUMNS = [
    "home_team_elo",
    "away_team_elo",
    "elo_difference",
]


def main():
    print("=" * 65)
    print("MARKET-INDEPENDENT MODEL DATA PREPARATION")
    print("=" * 65)

    df = pd.read_csv(INPUT_FILE)

    df["match_date"] = pd.to_datetime(
        df["match_date"],
        errors="coerce",
    )

    if df["match_date"].isna().any():
        raise ValueError("Invalid match dates found.")

    required = [
        "match_date",
        "home_team",
        "away_team",
        TARGET,
        *ELO_COLUMNS,
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["match_month"] = df["match_date"].dt.month
    df["match_day_of_week"] = (
        df["match_date"].dt.dayofweek
    )

    form_columns = [
        col for col in df.columns
        if col.startswith((
            "home_team_last5_",
            "away_team_last5_",
            "home_team_home_last5_",
            "away_team_away_last5_",
        ))
    ]

    if len(form_columns) != 32:
        raise ValueError(
            f"Expected 32 form features, found {len(form_columns)}"
        )

    feature_columns = (
        CATEGORICAL_COLUMNS
        + ["match_month", "match_day_of_week"]
        + form_columns
        + ELO_COLUMNS
    )

    if len(feature_columns) != 39:
        raise ValueError(
            f"Expected 39 predictors, found {len(feature_columns)}"
        )

    selected = df[
        ["match_date"] + feature_columns + [TARGET]
    ].copy()

    if selected.isna().any().any():
        missing_counts = selected.isna().sum()
        raise ValueError(
            "Missing values found:\n"
            f"{missing_counts[missing_counts > 0]}"
        )

    if not set(selected[TARGET].unique()).issubset({"H", "D", "A"}):
        raise ValueError("Unexpected target labels found.")

    selected = selected.sort_values(
        ["match_date", "home_team", "away_team"],
        kind="mergesort",
    ).reset_index(drop=True)

    dates = sorted(selected["match_date"].unique())

    if len(dates) < 10:
        raise ValueError("Not enough unique match dates.")

    train_boundary = dates[int(len(dates) * 0.70)]
    validation_boundary = dates[int(len(dates) * 0.85)]

    train = selected[
        selected["match_date"] < train_boundary
    ].copy()

    validation = selected[
        (selected["match_date"] >= train_boundary)
        & (selected["match_date"] < validation_boundary)
    ].copy()

    test = selected[
        selected["match_date"] >= validation_boundary
    ].copy()

    if train.empty or validation.empty or test.empty:
        raise ValueError("An empty data split was generated.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train.to_csv(OUTPUT_DIR / "train.csv", index=False)
    validation.to_csv(
        OUTPUT_DIR / "validation.csv",
        index=False,
    )
    test.to_csv(OUTPUT_DIR / "test.csv", index=False)

    print("\nDATA PREPARATION COMPLETED")

    print("Total matches:", len(selected))
    print("Predictors:", len(feature_columns))
    print("Form features:", len(form_columns))
    print("Elo features:", len(ELO_COLUMNS))

    for name, split in [
        ("Training", train),
        ("Validation", validation),
        ("Final test", test),
    ]:
        print(f"\n{name}:")
        print("Matches:", len(split))
        print("Start:", split["match_date"].min())
        print("End:", split["match_date"].max())
        print(
            "Outcomes:",
            split[TARGET].value_counts().to_dict(),
        )

    print("\nOutput directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()