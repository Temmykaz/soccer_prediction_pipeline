from pathlib import Path

import pandas as pd


HISTORY_FILE = Path("data/predictions/prediction_history.csv")
RESULTS_FILE = Path("data/processed/epl_features.csv")


def normalize_team(value):
    return " ".join(str(value).strip().lower().split())


def main():
    print("=" * 65)
    print("SOCCER PREDICTION RESULT SETTLEMENT")
    print("=" * 65)

    if not HISTORY_FILE.exists():
        raise FileNotFoundError(f"Missing file: {HISTORY_FILE}")

    if not RESULTS_FILE.exists():
        raise FileNotFoundError(f"Missing file: {RESULTS_FILE}")

    history = pd.read_csv(HISTORY_FILE)
    results = pd.read_csv(RESULTS_FILE)

    required_history = [
        "match_date",
        "home_team",
        "away_team",
        "settlement_status",
    ]

    required_results = [
        "match_date",
        "home_team",
        "away_team",
        "full_time_home_goals",
        "full_time_away_goals",
        "full_time_result",
    ]

    for column in required_history:
        if column not in history.columns:
            raise ValueError(f"History missing column: {column}")

    for column in required_results:
        if column not in results.columns:
            raise ValueError(f"Results missing column: {column}")

    history["match_date"] = pd.to_datetime(
        history["match_date"], errors="coerce"
    ).dt.normalize()

    results["match_date"] = pd.to_datetime(
        results["match_date"], errors="coerce"
    ).dt.normalize()

    if history["match_date"].isna().any():
        raise ValueError("Invalid match dates found in prediction history.")

    if results["match_date"].isna().any():
        raise ValueError("Invalid match dates found in historical results.")

    # Normalize team names for matching without changing saved display names.
    for df in [history, results]:
        df["_home_key"] = df["home_team"].map(normalize_team)
        df["_away_key"] = df["away_team"].map(normalize_team)

    keys = ["match_date", "_home_key", "_away_key"]

    if results.duplicated(keys).any():
        duplicates = results.loc[
            results.duplicated(keys, keep=False),
            ["match_date", "home_team", "away_team"]
        ]
        raise ValueError(
            "Duplicate historical match keys found:\n"
            + duplicates.to_string(index=False)
        )

    results_by_key = results.set_index(keys)

    pending_indices = history.index[
        history["settlement_status"].eq("PENDING")
    ]

    settled_count = 0
    unmatched_count = 0

    for index in pending_indices:
        row = history.loc[index]

        key = (
            row["match_date"],
            normalize_team(row["home_team"]),
            normalize_team(row["away_team"]),
        )

        if key not in results_by_key.index:
            unmatched_count += 1
            continue

        actual = results_by_key.loc[key]

        home_goals = actual["full_time_home_goals"]
        away_goals = actual["full_time_away_goals"]
        actual_result = str(actual["full_time_result"]).strip().upper()

        if pd.isna(home_goals) or pd.isna(away_goals):
            unmatched_count += 1
            continue

        if actual_result not in ["H", "D", "A"]:
            raise ValueError(
                f"Unexpected result '{actual_result}' for "
                f"{row['home_team']} vs {row['away_team']}"
            )

        history.at[index, "actual_home_goals"] = int(home_goals)
        history.at[index, "actual_away_goals"] = int(away_goals)
        history.at[index, "actual_result"] = actual_result
        history.at[index, "settlement_status"] = "SETTLED"

        settled_count += 1

    # Remove temporary matching columns.
    history = history.drop(
        columns=["_home_key", "_away_key"],
        errors="ignore"
    )

    # Save safely using a temporary file before replacing the history.
    temp_file = HISTORY_FILE.with_suffix(".tmp")

    history.to_csv(temp_file, index=False)
    temp_file.replace(HISTORY_FILE)

    print(f"\nTotal predictions: {len(history)}")
    print(f"Newly settled: {settled_count}")
    print(f"Still pending / unmatched: {unmatched_count}")
    print(
        "Already settled:",
        int(history["settlement_status"].eq("SETTLED").sum())
    )

    print("\nPrediction settlement status:")
    print(
        history[
            [
                "match_date",
                "home_team",
                "away_team",
                "actual_home_goals",
                "actual_away_goals",
                "actual_result",
                "settlement_status",
            ]
        ].to_string(index=False)
    )

    print("\nSettlement process completed.")


if __name__ == "__main__":
    main()
