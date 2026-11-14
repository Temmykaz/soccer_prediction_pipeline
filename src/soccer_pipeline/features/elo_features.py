
import pandas as pd


REQUIRED_COLUMNS = [
    "match_date",
    "home_team",
    "away_team",
    "full_time_result",
]


def build_elo_features(
    matches: pd.DataFrame,
    initial_rating: float = 1500.0,
    k_factor: float = 20.0,
    home_advantage: float = 60.0,
) -> pd.DataFrame:

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in matches.columns
    ]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if matches.empty:
        raise ValueError("Matches DataFrame cannot be empty")

    if initial_rating <= 0 or k_factor <= 0:
        raise ValueError("Initial rating and K-factor must be positive")

    if home_advantage < 0:
        raise ValueError("Home advantage cannot be negative")

    work = matches.copy().reset_index(drop=True)

    work["_elo_date"] = pd.to_datetime(
        work["match_date"],
        errors="coerce",
    )

    if work["_elo_date"].isna().any():
        raise ValueError("Invalid or missing match dates")

    if work[
        ["home_team", "away_team", "full_time_result"]
    ].isna().any().any():
        raise ValueError("Team names and results cannot be missing")

    valid_results = {"H", "D", "A"}

    invalid = set(work["full_time_result"].unique()) - valid_results

    if invalid:
        raise ValueError(f"Invalid match results: {invalid}")

    if (
        work["home_team"].astype(str)
        == work["away_team"].astype(str)
    ).any():
        raise ValueError("A team cannot play against itself")

    ratings = {}

    home_values = [0.0] * len(work)
    away_values = [0.0] * len(work)

    for _, day_matches in work.groupby("_elo_date", sort=True):

        daily_changes = {}

        # Calculate pre-match ratings before updating the day's results.
        for row in day_matches.itertuples():

            home = row.home_team
            away = row.away_team

            home_rating = ratings.get(home, initial_rating)
            away_rating = ratings.get(away, initial_rating)

            home_values[row.Index] = home_rating
            away_values[row.Index] = away_rating

            expected_home = 1.0 / (
                1.0 + 10.0 ** (
                    (away_rating - home_rating - home_advantage) / 400.0
                )
            )

            if row.full_time_result == "H":
                actual_home = 1.0
            elif row.full_time_result == "D":
                actual_home = 0.5
            else:
                actual_home = 0.0

            change = k_factor * (actual_home - expected_home)

            daily_changes[home] = (
                daily_changes.get(home, 0.0) + change
            )

            daily_changes[away] = (
                daily_changes.get(away, 0.0) - change
            )

        # Apply accumulated changes after all matches on the date.
        for team, change in daily_changes.items():
            ratings[team] = (
                ratings.get(team, initial_rating) + change
            )

    work["home_team_elo"] = home_values
    work["away_team_elo"] = away_values

    work["elo_difference"] = (
        work["home_team_elo"]
        + home_advantage
        - work["away_team_elo"]
    )

    return work.drop(columns=["_elo_date"])
