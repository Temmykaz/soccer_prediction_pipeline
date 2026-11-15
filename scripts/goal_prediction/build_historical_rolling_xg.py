from pathlib import Path
from collections import defaultdict, deque
import json
import math

import pandas as pd


INPUT_FILE = Path(
    "data/goal_prediction/xg_data/processed/xgtables/"
    "historical_understat/five_league_historical_xg_2017_2025.csv"
)

OUTPUT_DIR = Path(
    "data/goal_prediction/xg_data/processed/xgtables/"
    "historical_rolling"
)

OUTPUT_FILE = (
    OUTPUT_DIR / "five_league_historical_xg_rolling_2017_2025.csv"
)

REPORT_FILE = (
    OUTPUT_DIR / "historical_rolling_xg_validation.csv"
)

METADATA_FILE = (
    OUTPUT_DIR / "historical_rolling_xg_metadata.json"
)

WINDOW = 5

REQUIRED_COLUMNS = [
    "league",
    "league_slug",
    "season_year",
    "season_label",
    "date",
    "home",
    "away",
    "home_xg",
    "away_xg",
]


def get_features(history):
    """Return means and observation count from prior matches."""
    values = list(history)

    if not values:
        return {
            "xg_for": float("nan"),
            "xg_against": float("nan"),
            "prior_matches": 0,
        }

    return {
        "xg_for": sum(item[0] for item in values) / len(values),
        "xg_against": sum(item[1] for item in values) / len(values),
        "prior_matches": len(values),
    }


def valid_xg(home_xg, away_xg):
    return (
        pd.notna(home_xg)
        and pd.notna(away_xg)
        and math.isfinite(float(home_xg))
        and math.isfinite(float(away_xg))
        and float(home_xg) >= 0
        and float(away_xg) >= 0
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Historical input file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if df.empty:
        raise ValueError("Historical input dataset is empty.")

    # Preserve the original row order and source columns.
    df = df.copy()
    df["_original_order"] = range(len(df))

    df["home_xg"] = pd.to_numeric(
        df["home_xg"], errors="coerce"
    )

    df["away_xg"] = pd.to_numeric(
        df["away_xg"], errors="coerce"
    )

    # Use calendar dates to prevent same-day leakage.
    parsed_dates = pd.to_datetime(
        df["date"], errors="coerce", utc=True
    )

    df["_match_day"] = parsed_dates.dt.strftime("%Y-%m-%d")

    invalid_dates = int(df["_match_day"].isna().sum())

    if invalid_dates:
        raise ValueError(
            f"{invalid_dates} rows have invalid match dates. "
            "Resolve these before calculating rolling features."
        )

    if df[["league_slug", "home", "away"]].isna().any().any():
        raise ValueError(
            "Missing league or team identity found."
        )

    if (df["home"].astype(str).str.strip() == "").any():
        raise ValueError("Blank home team name found.")

    if (df["away"].astype(str).str.strip() == "").any():
        raise ValueError("Blank away team name found.")

    if (df["home"] == df["away"]).any():
        raise ValueError("A fixture contains identical home and away teams.")

    # A team's overall history and venue-specific history
    # are maintained separately within each league.
    team_history = defaultdict(
        lambda: deque(maxlen=WINDOW)
    )

    venue_history = defaultdict(
        lambda: deque(maxlen=WINDOW)
    )

    feature_records = {}

    valid_match_count = 0
    invalid_xg_count = 0

    print("=" * 85)
    print("HISTORICAL ROLLING XG FEATURE GENERATION")
    print("=" * 85)

    print("Input rows:", len(df))
    print("Date range:", df["_match_day"].min(), "to", df["_match_day"].max())
    print("Rolling window:", WINDOW)
    print("Processing matches chronologically...")

    # All matches on the same calendar date receive features
    # before any match from that date is added to history.
    for match_day, day_group in df.groupby(
        "_match_day", sort=True
    ):

        day_updates = []

        for idx, row in day_group.iterrows():

            league = str(row["league_slug"]).strip()
            home = str(row["home"]).strip()
            away = str(row["away"]).strip()

            home_team_key = (league, home)
            away_team_key = (league, away)

            home_venue_key = (league, home, "home")
            away_venue_key = (league, away, "away")

            home_team = get_features(
                team_history[home_team_key]
            )

            home_venue = get_features(
                venue_history[home_venue_key]
            )

            away_team = get_features(
                team_history[away_team_key]
            )

            away_venue = get_features(
                venue_history[away_venue_key]
            )

            features = {
                "home_team_xg_for_last5": home_team["xg_for"],
                "home_team_xg_against_last5": home_team["xg_against"],
                "home_team_prior_matches": home_team["prior_matches"],

                "home_venue_xg_for_last5": home_venue["xg_for"],
                "home_venue_xg_against_last5": home_venue["xg_against"],
                "home_venue_prior_matches": home_venue["prior_matches"],

                "away_team_xg_for_last5": away_team["xg_for"],
                "away_team_xg_against_last5": away_team["xg_against"],
                "away_team_prior_matches": away_team["prior_matches"],

                "away_venue_xg_for_last5": away_venue["xg_for"],
                "away_venue_xg_against_last5": away_venue["xg_against"],
                "away_venue_prior_matches": away_venue["prior_matches"],
            }

            feature_records[idx] = features

            home_xg = row["home_xg"]
            away_xg = row["away_xg"]

            if valid_xg(home_xg, away_xg):

                home_xg = float(home_xg)
                away_xg = float(away_xg)

                day_updates.append((
                    home_team_key,
                    away_team_key,
                    home_venue_key,
                    away_venue_key,
                    home_xg,
                    away_xg,
                ))

                valid_match_count += 1

            else:
                invalid_xg_count += 1

        # Update histories only after every fixture on this
        # date has received its features.
        for (
            home_team_key,
            away_team_key,
            home_venue_key,
            away_venue_key,
            home_xg,
            away_xg,
        ) in day_updates:

            team_history[home_team_key].append(
                (home_xg, away_xg)
            )

            team_history[away_team_key].append(
                (away_xg, home_xg)
            )

            venue_history[home_venue_key].append(
                (home_xg, away_xg)
            )

            venue_history[away_venue_key].append(
                (away_xg, home_xg)
            )

    # Attach features without modifying original source columns.
    feature_df = pd.DataFrame.from_dict(
        feature_records,
        orient="index"
    )

    feature_df.index.name = "_row_index"

    df = df.join(feature_df)

    df = df.sort_values(
        "_original_order"
    ).drop(
        columns=["_original_order", "_match_day"]
    )

    feature_columns = list(feature_df.columns)

    # Ensure feature counts are integer columns.
    count_columns = [
        col for col in feature_columns
        if col.endswith("prior_matches")
    ]

    for col in count_columns:
        df[col] = df[col].astype("int64")

    # Validation by league.
    report_records = []

    for league, group in df.groupby("league"):

        record = {
            "league": league,
            "matches": len(group),
            "valid_xg_matches": int(
                (
                    group["home_xg"].notna()
                    & group["away_xg"].notna()
                ).sum()
            ),
            "missing_xg_matches": int(
                (
                    group["home_xg"].isna()
                    | group["away_xg"].isna()
                ).sum()
            ),
        }

        for col in feature_columns:
            record[f"{col}_coverage"] = int(
                group[col].notna().sum()
            )

        report_records.append(record)

    report = pd.DataFrame(report_records)

    # Source metadata is retained as an explicit output column.
    if "provider" in df.columns:
        df["historical_xg_provider"] = df["provider"].fillna(
            "Understat via xGTables"
        )
    else:
        df["historical_xg_provider"] = "Understat via xGTables"

    # Save results.
    df.to_csv(OUTPUT_FILE, index=False)
    report.to_csv(REPORT_FILE, index=False)

    metadata = {
        "dataset": "Historical five-league rolling xG features",
        "provider": "Understat via xGTables",
        "source_file": str(INPUT_FILE),
        "output_file": str(OUTPUT_FILE),
        "rolling_window": WINDOW,
        "rolling_method": "Mean of previous valid-xG matches",
        "team_history_scope": "Within league and team",
        "venue_history_scope": "Within league, team and venue",
        "season_boundary_policy": (
            "History carries across seasons within the same league."
        ),
        "same_day_policy": (
            "All fixtures on a calendar date receive features "
            "before that date's matches update history."
        ),
        "missing_xg_policy": (
            "Rows with missing or invalid xG are retained but "
            "are excluded from future rolling histories."
        ),
        "future_leakage_protection": (
            "Features are calculated before the current date's "
            "matches are added to history."
        ),
        "total_rows": int(len(df)),
        "valid_xg_matches": int(valid_match_count),
        "invalid_or_missing_xg_matches": int(invalid_xg_count),
        "feature_columns": feature_columns,
        "count_columns": count_columns,
        "date_min": str(df["date"].min()),
        "date_max": str(df["date"].max()),
        "historical_and_current_provider_blending": False,
    }

    with open(
        METADATA_FILE,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 85)
    print("ROLLING XG VALIDATION")
    print("=" * 85)

    print("\nRows retained:", len(df))
    print("Valid xG matches used in histories:", valid_match_count)
    print("Invalid/missing xG matches excluded from histories:", invalid_xg_count)

    print("\nFEATURE COVERAGE BY LEAGUE:")
    print(
        report[
            [
                "league",
                "matches",
                "valid_xg_matches",
                "missing_xg_matches",
                "home_team_xg_for_last5_coverage",
                "home_venue_xg_for_last5_coverage",
                "away_team_xg_for_last5_coverage",
                "away_venue_xg_for_last5_coverage",
            ]
        ].to_string(index=False)
    )

    print("\nOUTPUT FILES:")
    print(OUTPUT_FILE.resolve())
    print(REPORT_FILE.resolve())
    print(METADATA_FILE.resolve())

    print("\n" + "=" * 85)
    print("HISTORICAL ROLLING XG GENERATION COMPLETE")
    print("=" * 85)


if __name__ == "__main__":
    main()
