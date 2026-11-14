
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data" / "leagues"

LEAGUES = [
    "laliga",
    "bundesliga",
    "serie_a",
    "ligue_1",
]

KEYS = ["match_date", "home_team", "away_team"]

REQUIRED = [
    "match_date",
    "home_team",
    "away_team",
    "full_time_home_goals",
    "full_time_away_goals",
    "full_time_result",
]


def load_csv(path):
    df = pd.read_csv(path)

    missing = [c for c in REQUIRED if c not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df["match_date"] = pd.to_datetime(
        df["match_date"], errors="coerce"
    )

    return df


def validate_league(league):
    print("\n" + "=" * 65)
    print(f"VALIDATION: {league.upper()}")
    print("=" * 65)

    folder = BASE / league

    historical_files = sorted(
        (folder / "historical").glob("results_*.csv")
    )

    historical_frames = []

    for file in historical_files:
        df = load_csv(file)
        df["source_file"] = file.name
        historical_frames.append(df)

        print(f"{file.stem}: {len(df)} matches")

    if not historical_frames:
        print("ERROR: No historical files found.")
        return

    historical = pd.concat(
        historical_frames,
        ignore_index=True,
    )

    current_file = folder / "current" / "results_2627.csv"
    fixtures_file = folder / "current" / "fixtures_2627.csv"

    if current_file.exists():
        current = load_csv(current_file)
    else:
        current = pd.DataFrame(columns=REQUIRED)

    if fixtures_file.exists():
        fixtures = pd.read_csv(fixtures_file)
        fixtures["match_date"] = pd.to_datetime(
            fixtures["match_date"], errors="coerce"
        )
    else:
        fixtures = pd.DataFrame()

    print("\nHISTORICAL SUMMARY")
    print("-" * 40)
    print(f"Historical seasons: {len(historical_files)}")
    print(f"Historical matches: {len(historical):,}")
    print(
        f"Date range: {historical['match_date'].min()} "
        f"to {historical['match_date'].max()}"
    )

    print("\nSEASON COVERAGE")
    for file in historical_files:
        print(file.stem.replace("results_", ""))

    print("\nCURRENT SEASON SUMMARY")
    print("-" * 40)
    print(f"Completed matches: {len(current)}")
    print(f"Upcoming fixtures: {len(fixtures)}")

    if not current.empty:
        print(
            f"Current season date range: "
            f"{current['match_date'].min()} "
            f"to {current['match_date'].max()}"
        )

    # Check historical duplicate matches.
    historical_duplicates = historical.duplicated(
        subset=KEYS, keep=False
    ).sum()

    current_duplicates = (
        current.duplicated(subset=KEYS, keep=False).sum()
        if not current.empty else 0
    )

    fixture_duplicates = (
        fixtures.duplicated(subset=KEYS, keep=False).sum()
        if not fixtures.empty else 0
    )

    print("\nDUPLICATE CHECK")
    print("-" * 40)
    print(f"Historical duplicate rows: {historical_duplicates}")
    print(f"Current duplicate rows: {current_duplicates}")
    print(f"Fixture duplicate rows: {fixture_duplicates}")

    # Validate scores and outcome labels.
    for label, df in [
        ("Historical", historical),
        ("Current", current),
    ]:
        if df.empty:
            continue

        expected = df.apply(
            lambda row: (
                "H" if row["full_time_home_goals"]
                > row["full_time_away_goals"]
                else "A" if row["full_time_home_goals"]
                < row["full_time_away_goals"]
                else "D"
            ),
            axis=1,
        )

        invalid = (
            df["full_time_result"].astype(str).to_numpy()
            != expected.to_numpy()
        )

        print(
            f"{label} result/score disagreements: "
            f"{invalid.sum()}"
        )

        invalid_scores = (
            df["full_time_home_goals"].isna()
            | df["full_time_away_goals"].isna()
            | (df["full_time_home_goals"] < 0)
            | (df["full_time_away_goals"] < 0)
        ).sum()

        print(f"{label} invalid scores: {invalid_scores}")

    # Check current completed results against fixtures.
    if not current.empty and not fixtures.empty:
        completed_keys = set(
            map(tuple, current[KEYS].astype(str).values)
        )

        fixture_keys = set(
            map(tuple, fixtures[KEYS].astype(str).values)
        )

        overlap = completed_keys.intersection(fixture_keys)

        print(
            f"Completed results also listed as fixtures: "
            f"{len(overlap)}"
        )

    # Team coverage.
    historical_teams = sorted(
        set(historical["home_team"].dropna())
        | set(historical["away_team"].dropna())
    )

    current_teams = sorted(
        set(current["home_team"].dropna())
        | set(current["away_team"].dropna())
    )

    print("\nTEAM COVERAGE")
    print("-" * 40)
    print(f"Historical teams: {len(historical_teams)}")
    print(f"Current-season teams: {len(current_teams)}")

    new_teams = sorted(set(current_teams) - set(historical_teams))

    print(f"Teams absent from historical data: {new_teams}")

    print("\nVALIDATION FINISHED")


def main():
    for league in LEAGUES:
        validate_league(league)

    print("\n" + "=" * 65)
    print("ALL FOUR LEAGUES INSPECTED")
    print("=" * 65)


if __name__ == "__main__":
    main()
