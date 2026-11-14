from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from soccer_pipeline.features.form_features import build_form_features
from soccer_pipeline.features.elo_features import build_elo_features


HISTORICAL_FILE = ROOT / "data/processed/epl_historical_matches.csv"
CURRENT_FILE = ROOT / "data/raw/open_matchday/2627/results_2627.csv"

OUTPUT_DIR = ROOT / "data/processed"

RAW_OUTPUT = OUTPUT_DIR / "epl_historical_matches_with_2627_validation.csv"
FEATURE_OUTPUT = OUTPUT_DIR / "epl_features_with_2627_validation.csv"


TEAM_ALIASES = {
    "Spurs": "Tottenham",
    "Man Utd": "Man United",
}


def calculate_result(home_goals, away_goals):
    if home_goals > away_goals:
        return "H"
    if home_goals < away_goals:
        return "A"
    return "D"


def validate_results(df, label):
    home_goals = pd.to_numeric(
        df["full_time_home_goals"], errors="coerce"
    )
    away_goals = pd.to_numeric(
        df["full_time_away_goals"], errors="coerce"
    )

    if home_goals.isna().any() or away_goals.isna().any():
        raise ValueError(f"{label}: missing or invalid full-time scores")

    if (
        (home_goals < 0).any()
        or (away_goals < 0).any()
        or (home_goals % 1 != 0).any()
        or (away_goals % 1 != 0).any()
    ):
        raise ValueError(f"{label}: invalid football scores")

    expected = [
        calculate_result(h, a)
        for h, a in zip(home_goals, away_goals)
    ]

    actual = df["full_time_result"].astype(str).str.strip().str.upper()

    mismatches = (actual != expected)

    if mismatches.any():
        print(f"\n{label}: result mismatches")
        print(df.loc[mismatches, [
            "match_date",
            "home_team",
            "away_team",
            "full_time_home_goals",
            "full_time_away_goals",
            "full_time_result",
        ]].head(10))

        raise ValueError(
            f"{label}: found {mismatches.sum()} score/result mismatches"
        )


def main():
    print("=" * 65)
    print("2026/27 HISTORICAL DATA INTEGRATION")
    print("=" * 65)

    historical = pd.read_csv(HISTORICAL_FILE)
    current = pd.read_csv(CURRENT_FILE)

    print("\nLoaded datasets:")
    print("Historical matches:", len(historical))
    print("Current-season matches:", len(current))

    # ---------------------------------------------------------
    # 1. Normalize historical data
    # ---------------------------------------------------------

    historical["match_date"] = pd.to_datetime(
        historical["match_date"], errors="coerce"
    ).dt.normalize()

    if historical["match_date"].isna().any():
        raise ValueError("Historical dataset contains invalid dates")

    historical["home_team"] = (
        historical["home_team"].replace(TEAM_ALIASES)
    )
    historical["away_team"] = (
        historical["away_team"].replace(TEAM_ALIASES)
    )

    validate_results(historical, "Historical dataset")

    # ---------------------------------------------------------
    # 2. Convert current-season data to historical schema
    # ---------------------------------------------------------

    current["date"] = pd.to_datetime(
        current["date"], errors="coerce"
    ).dt.normalize()

    if current["date"].isna().any():
        raise ValueError("Current-season dataset contains invalid dates")

    current["home"] = current["home"].replace(TEAM_ALIASES)
    current["away"] = current["away"].replace(TEAM_ALIASES)

    current_rows = pd.DataFrame(
        index=current.index,
        columns=historical.columns,
    )

    # Map fields shared by both datasets.
    column_mapping = {
        "match_date": "date",
        "home_team": "home",
        "away_team": "away",
        "full_time_home_goals": "ft_home",
        "full_time_away_goals": "ft_away",
        "full_time_result": "ft_result",
        "half_time_home_goals": "ht_home",
        "half_time_away_goals": "ht_away",
        "half_time_result": "ht_result",
        "home_shots": "home_shots",
        "away_shots": "away_shots",
        "home_shots_on_target": "home_target",
        "away_shots_on_target": "away_target",
        "home_fouls": "home_fouls",
        "away_fouls": "away_fouls",
        "home_corners": "home_corners",
        "away_corners": "away_corners",
        "home_yellow_cards": "home_yellow",
        "away_yellow_cards": "away_yellow",
        "home_red_cards": "home_red",
        "away_red_cards": "away_red",
        "kickoff_time": "time",
    }

    for historical_column, current_column in column_mapping.items():
        if (
            historical_column in current_rows.columns
            and current_column in current.columns
        ):
            current_rows[historical_column] = current[current_column].values

    current_rows["division"] = "E0"
    current_rows["season_code"] = "2627"
    current_rows["source_file"] = "open_matchday_results_2627.csv"

    # Convert dates and scores to consistent types.
    current_rows["match_date"] = pd.to_datetime(
        current_rows["match_date"], errors="coerce"
    ).dt.normalize()

    for column in [
        "full_time_home_goals",
        "full_time_away_goals",
        "half_time_home_goals",
        "half_time_away_goals",
    ]:
        current_rows[column] = pd.to_numeric(
            current_rows[column], errors="coerce"
        )

    current_rows = current_rows.reset_index(drop=True)

    validate_results(current_rows, "2026/27 dataset")

    # ---------------------------------------------------------
    # 3. Check duplicates and overlapping fixtures
    # ---------------------------------------------------------

    key_columns = ["match_date", "home_team", "away_team"]

    historical_keys = set(
        map(tuple, historical[key_columns].itertuples(index=False, name=None))
    )

    current_keys = list(
        map(tuple, current_rows[key_columns].itertuples(index=False, name=None))
    )

    if len(current_keys) != len(set(current_keys)):
        raise ValueError("Duplicate fixtures found in current-season data")

    overlap = historical_keys.intersection(set(current_keys))

    if overlap:
        raise ValueError(f"Historical overlap detected: {list(overlap)[:5]}")

    print("\nDuplicate and overlap checks passed.")

    # ---------------------------------------------------------
    # 4. Combine without changing original files
    # ---------------------------------------------------------

    combined = pd.concat(
        [historical, current_rows],
        ignore_index=True,
    )

    combined = combined.sort_values(
        ["match_date", "kickoff_time"],
        kind="mergesort",
        na_position="first",
    ).reset_index(drop=True)

    if len(combined) != len(historical) + len(current_rows):
        raise ValueError("Unexpected combined row count")

    print("\nCombined matches:", len(combined))
    print("First match:", combined["match_date"].min())
    print("Latest match:", combined["match_date"].max())

    # ---------------------------------------------------------
    # 5. Rebuild form and Elo features
    # ---------------------------------------------------------

    print("\nBuilding form features...")

    featured = build_form_features(combined, window=5)

    print("Building Elo features...")

    featured = build_elo_features(
        featured,
        initial_rating=1500.0,
        k_factor=20.0,
        home_advantage=60.0,
    )

    # ---------------------------------------------------------
    # 6. Validate generated features
    # ---------------------------------------------------------

    required_features = [
        "home_team_last5_matches",
        "away_team_last5_matches",
        "home_team_elo",
        "away_team_elo",
        "elo_difference",
    ]

    missing_features = [
        column for column in required_features
        if column not in featured.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing generated features: {missing_features}"
        )

    if len(featured) != len(combined):
        raise ValueError("Feature generation changed the row count")

    if featured[required_features].isna().any().any():
        raise ValueError("Generated features contain missing values")

    # ---------------------------------------------------------
    # 7. Save separate validation datasets
    # ---------------------------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    combined.to_csv(RAW_OUTPUT, index=False)
    featured.to_csv(FEATURE_OUTPUT, index=False)

    print("\n" + "=" * 65)
    print("INTEGRATION COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print("Historical rows:", len(historical))
    print("New 2026/27 rows:", len(current_rows))
    print("Combined rows:", len(combined))
    print("Feature rows:", len(featured))
    print("Feature columns:", len(featured.columns))

    print("\nValidation files created:")
    print(RAW_OUTPUT)
    print(FEATURE_OUTPUT)

    print("\nOriginal datasets were not overwritten.")


if __name__ == "__main__":
    main()