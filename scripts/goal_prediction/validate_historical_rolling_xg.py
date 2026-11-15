from pathlib import Path
import numpy as np
import pandas as pd

FILE = Path(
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

COUNTS = [c for c in FEATURES if c.endswith("prior_matches")]
VALUES = [c for c in FEATURES if c not in COUNTS]


def check(condition, description):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {description}")
    return bool(condition)


def main():
    df = pd.read_csv(FILE)
    results = []

    print("=" * 75)
    print("CORRECTED HISTORICAL ROLLING XG VALIDATION")
    print("=" * 75)

    results.append(check(
        all(c in df.columns for c in FEATURES),
        "All 12 rolling features exist"
    ))

    numeric = df[VALUES].apply(pd.to_numeric, errors="coerce")
    array = numeric.to_numpy(dtype=float)

    results.append(check(
        (np.isfinite(array) | np.isnan(array)).all(),
        "No infinite rolling xG values"
    ))

    results.append(check(
        (numeric.isna() | numeric.ge(0)).all().all(),
        "No negative rolling xG values"
    ))

    results.append(check(
        df[COUNTS].notna().all().all()
        and df[COUNTS].ge(0).all().all()
        and df[COUNTS].le(5).all().all(),
        "All prior-match counts are populated and between 0 and 5"
    ))

    zero_history_ok = True

    for count_col in COUNTS:
        prefix = count_col.removesuffix("prior_matches")

        for suffix in ["xg_for_last5", "xg_against_last5"]:
            value_col = prefix + suffix
            zero_rows = df[count_col] == 0

            if not df.loc[zero_rows, value_col].isna().all():
                zero_history_ok = False
                print("Unexpected value:", count_col, value_col)

    results.append(check(
        zero_history_ok,
        "Both xG averages are missing when prior-match count is zero"
    ))

    print("\nRESULT")
    print(f"Passed: {sum(results)} / {len(results)}")
    print(f"Failed: {len(results) - sum(results)}")

    if all(results):
        print("\nCORRECTED CHECKS PASSED")
    else:
        print("\nDO NOT INTEGRATE - INVESTIGATE FAILURES")


if __name__ == "__main__":
    main()
