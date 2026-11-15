from pathlib import Path
from collections import defaultdict, deque

import numpy as np
import pandas as pd


RAW_FILE = Path(
    "data/goal_prediction/xg_data/processed/xgtables/"
    "historical_understat/five_league_historical_xg_2017_2025.csv"
)

ROLLING_FILE = Path(
    "data/goal_prediction/xg_data/processed/xgtables/"
    "historical_rolling/five_league_historical_xg_rolling_2017_2025.csv"
)

FEATURES = [
    "home_team_xg_for_last5",
    "home_team_xg_against_last5",
    "home_team_prior_matches",
    "home_venue_xg_for_last5",
    "home_venue_xg_against_last5",
    "home_venue_prior_matches",
    "away_team_xg_for_last5",
    "away_team_xg_against_last5",
    "away_team_prior_matches",
    "away_venue_xg_for_last5",
    "away_venue_xg_against_last5",
    "away_venue_prior_matches",
]

TOLERANCE = 1e-9


def average(values):
    if not values:
        return np.nan
    return float(np.mean(values))


def get_features(history):
    return {
        "xg_for": average([x[0] for x in history]),
        "xg_against": average([x[1] for x in history]),
        "count": len(history),
    }


def compare_values(actual, expected):
    if pd.isna(actual) and pd.isna(expected):
        return True

    if pd.isna(actual) or pd.isna(expected):
        return False

    return bool(np.isclose(
        float(actual),
        float(expected),
        atol=TOLERANCE,
        rtol=TOLERANCE,
    ))


def main():
    raw = pd.read_csv(RAW_FILE)
    actual = pd.read_csv(ROLLING_FILE)

    raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
    actual["date"] = pd.to_datetime(actual["date"], errors="coerce")

    required = [
        "fixture_id", "league_slug", "date",
        "home", "away", "home_xg", "away_xg",
    ]

    for col in required:
        if col not in raw.columns:
            raise ValueError(f"Missing raw column: {col}")

    if raw["date"].isna().any():
        raise ValueError("Raw dataset contains invalid dates.")

    if not raw["fixture_id"].equals(actual["fixture_id"]):
        raise ValueError("Raw and rolling fixture order differs.")

    # Each history contains (xG for, xG against).
    team_history = defaultdict(lambda: deque(maxlen=5))
    venue_history = defaultdict(lambda: deque(maxlen=5))

    expected = {}

    # Process each calendar date as a separate batch.
    for match_date, day in raw.groupby("date", sort=True):

        # Calculate every fixture's features BEFORE updating
        # any history from this date.
        for row in day.itertuples(index=False):

            league = row.league_slug
            home = str(row.home).strip()
            away = str(row.away).strip()

            home_team = (league, home)
            away_team = (league, away)

            home_venue = (league, home, "home")
            away_venue = (league, away, "away")

            ht = get_features(team_history[home_team])
            at = get_features(team_history[away_team])

            hv = get_features(venue_history[home_venue])
            av = get_features(venue_history[away_venue])

            expected[row.fixture_id] = {
                "home_team_xg_for_last5": ht["xg_for"],
                "home_team_xg_against_last5": ht["xg_against"],
                "home_team_prior_matches": ht["count"],

                "home_venue_xg_for_last5": hv["xg_for"],
                "home_venue_xg_against_last5": hv["xg_against"],
                "home_venue_prior_matches": hv["count"],

                "away_team_xg_for_last5": at["xg_for"],
                "away_team_xg_against_last5": at["xg_against"],
                "away_team_prior_matches": at["count"],

                "away_venue_xg_for_last5": av["xg_for"],
                "away_venue_xg_against_last5": av["xg_against"],
                "away_venue_prior_matches": av["count"],
            }

        # Only after the entire date has been evaluated do
        # today's completed matches enter future histories.
        for row in day.itertuples(index=False):

            if pd.isna(row.home_xg) or pd.isna(row.away_xg):
                continue

            league = row.league_slug
            home = str(row.home).strip()
            away = str(row.away).strip()

            home_xg = float(row.home_xg)
            away_xg = float(row.away_xg)

            team_history[(league, home)].append(
                (home_xg, away_xg)
            )

            team_history[(league, away)].append(
                (away_xg, home_xg)
            )

            venue_history[(league, home, "home")].append(
                (home_xg, away_xg)
            )

            venue_history[(league, away, "away")].append(
                (away_xg, home_xg)
            )

    print("=" * 85)
    print("INDEPENDENT ROLLING XG AND DATA LEAKAGE AUDIT")
    print("=" * 85)

    mismatch_records = []

    for row in actual.itertuples(index=False):

        fixture_id = row.fixture_id
        calculated = expected.get(fixture_id)

        if calculated is None:
            mismatch_records.append({
                "fixture_id": fixture_id,
                "feature": "FIXTURE",
                "actual": None,
                "expected": "Missing",
            })
            continue

        for feature in FEATURES:
            actual_value = getattr(row, feature)
            expected_value = calculated[feature]

            if not compare_values(actual_value, expected_value):
                mismatch_records.append({
                    "fixture_id": fixture_id,
                    "feature": feature,
                    "actual": actual_value,
                    "expected": expected_value,
                })

    mismatches = pd.DataFrame(mismatch_records)

    print("\nFIXTURE CHECKS:")
    print("Raw fixtures:", len(raw))
    print("Rolling fixtures:", len(actual))
    print("Independently reconstructed:", len(expected))

    print("\nFEATURE COMPARISON:")
    print("Features checked:", len(FEATURES))
    print("Total comparisons:", len(actual) * len(FEATURES))
    print("Mismatches:", len(mismatches))

    if mismatches.empty:
        print("[PASS] All independently reconstructed features match.")
    else:
        print("[FAIL] Rolling feature mismatches detected.")
        print("\nFIRST 30 MISMATCHES:")
        print(mismatches.head(30).to_string(index=False))

    valid_xg = raw["home_xg"].notna() & raw["away_xg"].notna()

    print("\nHISTORY UPDATE CHECK:")
    print("Valid xG matches available for history:", int(valid_xg.sum()))
    print("Incomplete xG matches excluded:", int((~valid_xg).sum()))

    print("\nFINAL RESULT:")

    if mismatches.empty and len(expected) == len(raw):
        print("[PASS] INDEPENDENT ROLLING XG AUDIT PASSED")
    else:
        print("[FAIL] DO NOT USE THESE FEATURES FOR MODEL TRAINING")


if __name__ == "__main__":
    main()
