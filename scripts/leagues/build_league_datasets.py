
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data" / "leagues"

LEAGUES = [
    "laliga",
    "bundesliga",
    "serie_a",
    "ligue_1",
    "championship",
    "eredivisie",
    "primeira_liga",
    "pro_league",
    "super_lig",
    "scottish_premiership",
]

RESULT_COLUMNS = [
    "match_date",
    "home_team",
    "away_team",
    "full_time_home_goals",
    "full_time_away_goals",
    "full_time_result",
    "season",
]

FIXTURE_COLUMNS = [
    "match_date",
    "kickoff_time",
    "home_team",
    "away_team",
]

NEW_TEAMS_WITHOUT_HISTORY = {
    "laliga": set(),
    "bundesliga": {"SV 07 Elversberg"},
    "serie_a": set(),
    "ligue_1": {"Le Mans FC"},
    "championship": {"Lincoln City"},
    "eredivisie": set(),
    "primeira_liga": set(),
    "pro_league": {"Lommel SK"},
    "super_lig": {"Amedspor", "Çorum"},
    "scottish_premiership": set(),
}


def load_historical(league):
    folder = BASE / league / "historical"
    files = sorted(folder.glob("results_*.csv"))

    if not files:
        raise FileNotFoundError(
            f"No historical files found for {league}"
        )

    frames = []

    for file in files:
        df = pd.read_csv(file)

        missing = set(RESULT_COLUMNS) - set(df.columns)

        if missing:
            raise ValueError(
                f"{file.name}: missing columns {sorted(missing)}"
            )

        df = df[RESULT_COLUMNS].copy()
        df["source_file"] = file.name
        frames.append(df)

    return pd.concat(frames, ignore_index=True)


def load_current_results(league):
    file = (
        BASE / league / "current" / "normalized"
        / "results_2627.csv"
    )

    if not file.exists():
        raise FileNotFoundError(file)

    df = pd.read_csv(file)

    missing = set(RESULT_COLUMNS) - set(df.columns)

    if missing:
        raise ValueError(
            f"{file.name}: missing columns {sorted(missing)}"
        )

    df = df[RESULT_COLUMNS].copy()
    df["source_file"] = "results_2627.csv"

    return df


def validate_results(df, league):
    errors = []

    df = df.copy()

    df["match_date"] = pd.to_datetime(
        df["match_date"],
        errors="coerce",
    )

    if df["match_date"].isna().any():
        errors.append("Invalid or missing match dates.")

    for column in ["home_team", "away_team"]:
        if df[column].isna().any():
            errors.append(f"Missing values in {column}.")
        elif (df[column].astype(str).str.strip() == "").any():
            errors.append(f"Blank team names in {column}.")

    for column in [
        "full_time_home_goals",
        "full_time_away_goals",
    ]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

        if df[column].isna().any():
            errors.append(f"Invalid scores in {column}.")
        elif (df[column] < 0).any():
            errors.append(f"Negative scores in {column}.")

    if not df["full_time_result"].isin(["H", "D", "A"]).all():
        errors.append("Unexpected full-time result labels.")

    valid_scores = (
        df["full_time_home_goals"].notna()
        & df["full_time_away_goals"].notna()
    )

    expected = pd.Series(index=df.index, dtype="object")

    expected.loc[valid_scores] = "D"

    expected.loc[
        valid_scores
        & (
            df["full_time_home_goals"]
            > df["full_time_away_goals"]
        )
    ] = "H"

    expected.loc[
        valid_scores
        & (
            df["full_time_home_goals"]
            < df["full_time_away_goals"]
        )
    ] = "A"

    mismatch = (
        valid_scores
        & (df["full_time_result"] != expected)
    )

    if mismatch.any():
        errors.append(
            f"{int(mismatch.sum())} score/result disagreements."
        )

    if (
        df["home_team"].astype(str)
        == df["away_team"].astype(str)
    ).any():
        errors.append("A team is listed as both home and away.")

    keys = ["match_date", "home_team", "away_team"]

    duplicates = df.duplicated(keys, keep=False)

    if duplicates.any():
        errors.append(
            f"{int(duplicates.sum())} rows belong to duplicate matches."
        )

    historical_teams = set(
        df.loc[
            df["source_file"] != "results_2627.csv",
            "home_team",
        ].dropna()
    ) | set(
        df.loc[
            df["source_file"] != "results_2627.csv",
            "away_team",
        ].dropna()
    )

    current_teams = (
        set(df["home_team"].dropna())
        | set(df["away_team"].dropna())
    )

    allowed_new = NEW_TEAMS_WITHOUT_HISTORY[league]

    unexpected = current_teams - historical_teams - allowed_new

    if unexpected:
        errors.append(
            "Current teams without a historical match or approved "
            f"exception: {sorted(unexpected)}"
        )

    return df, errors


def load_fixtures(league):
    file = (
        BASE / league / "current" / "normalized"
        / "fixtures_2627.csv"
    )

    if not file.exists():
        raise FileNotFoundError(file)

    df = pd.read_csv(file)

    missing = set(FIXTURE_COLUMNS) - set(df.columns)

    if missing:
        raise ValueError(
            f"{file.name}: missing columns {sorted(missing)}"
        )

    return df[FIXTURE_COLUMNS].copy()


def validate_fixtures(fixtures, results, league):
    errors = []

    fixtures = fixtures.copy()

    fixtures["match_date"] = pd.to_datetime(
        fixtures["match_date"],
        errors="coerce",
    )

    if fixtures["match_date"].isna().any():
        errors.append("Invalid fixture dates.")

    for column in ["home_team", "away_team"]:
        if fixtures[column].isna().any():
            errors.append(f"Missing fixture team in {column}.")

    if (
        fixtures["home_team"].astype(str)
        == fixtures["away_team"].astype(str)
    ).any():
        errors.append("A fixture has the same home and away team.")

    keys = ["match_date", "home_team", "away_team"]

    if fixtures.duplicated(keys).any():
        errors.append("Duplicate upcoming fixtures found.")

    historical_teams = (
        set(results["home_team"].dropna())
        | set(results["away_team"].dropna())
    )

    fixture_teams = (
        set(fixtures["home_team"].dropna())
        | set(fixtures["away_team"].dropna())
    )

    allowed_new = NEW_TEAMS_WITHOUT_HISTORY[league]

    unexpected = fixture_teams - historical_teams - allowed_new

    if unexpected:
        errors.append(
            f"Unrecognized fixture teams: {sorted(unexpected)}"
        )

    completed_keys = set(
        zip(
            results["match_date"],
            results["home_team"],
            results["away_team"],
        )
    )

    fixture_keys = set(
        zip(
            fixtures["match_date"],
            fixtures["home_team"],
            fixtures["away_team"],
        )
    )

    overlap = completed_keys & fixture_keys

    if overlap:
        errors.append(
            f"{len(overlap)} fixtures already exist in completed results."
        )

    return fixtures, errors


def process_league(league):
    print("\n" + "=" * 70)
    print(league.upper())
    print("=" * 70)

    historical = load_historical(league)
    current = load_current_results(league)

    combined = pd.concat(
        [historical, current],
        ignore_index=True,
    )

    combined, result_errors = validate_results(
        combined,
        league,
    )

    fixtures = load_fixtures(league)

    fixtures, fixture_errors = validate_fixtures(
        fixtures,
        combined,
        league,
    )

    errors = result_errors + fixture_errors

    if errors:
        print("\nVALIDATION FAILED")

        for error in errors:
            print(" -", error)

        return False

    combined = combined.sort_values(
        ["match_date", "home_team", "away_team"]
    ).reset_index(drop=True)

    fixtures = fixtures.sort_values(
        ["match_date", "kickoff_time", "home_team"]
    ).reset_index(drop=True)

    output_dir = BASE / league / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)

    combined_file = output_dir / "combined_results.csv"
    fixtures_file = output_dir / "upcoming_fixtures_2627.csv"

    combined.to_csv(
        combined_file,
        index=False,
        date_format="%Y-%m-%d",
    )

    fixtures.to_csv(
        fixtures_file,
        index=False,
        date_format="%Y-%m-%d",
    )

    print("VALIDATION PASSED")
    print("Historical matches:", len(historical))
    print("Current completed matches:", len(current))
    print("Combined matches:", len(combined))
    print("Upcoming fixtures:", len(fixtures))
    print("Unique teams:", len(
        set(combined["home_team"])
        | set(combined["away_team"])
    ))

    print("Results saved:", combined_file)
    print("Fixtures saved:", fixtures_file)

    return True


def main():
    print("=" * 70)
    print("MULTI-LEAGUE DATASET VALIDATION AND BUILD")
    print("=" * 70)

    results = {}

    for league in LEAGUES:
        try:
            results[league] = process_league(league)
        except Exception as exc:
            print(f"\nERROR processing {league}: {exc}")
            results[league] = False

    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)

    for league, passed in results.items():
        print(f"{league:15} {'PASSED' if passed else 'FAILED'}")

    if not all(results.values()):
        raise SystemExit(
            "\nOne or more leagues failed. Check the errors above."
        )

    print("\nAll four league datasets built successfully.")


if __name__ == "__main__":
    main()
