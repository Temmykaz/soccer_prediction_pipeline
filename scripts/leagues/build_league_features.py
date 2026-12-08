
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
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

WINDOW = 5
INITIAL_ELO = 1500.0
ELO_K = 20.0
HOME_ADVANTAGE = 60.0


def new_team_state():
    return {
        "overall": deque(maxlen=WINDOW),
        "home": deque(maxlen=WINDOW),
        "away": deque(maxlen=WINDOW),
        "elo": INITIAL_ELO,
        "last_match_date": None,
        "matches_played": 0,
    }


def get_state(states, team):
    if team not in states:
        states[team] = new_team_state()

    return states[team]


def summarize(history):
    if not history:
        return {
            "points": 0.0,
            "goals_for": 0.0,
            "goals_against": 0.0,
            "count": 0,
        }

    return {
        "points": float(sum(x[0] for x in history)),
        "goals_for": float(np.mean([x[1] for x in history])),
        "goals_against": float(np.mean([x[2] for x in history])),
        "count": len(history),
    }


def build_features(home_team, away_team, match_date, states):
    home = get_state(states, home_team)
    away = get_state(states, away_team)

    home_overall = summarize(home["overall"])
    away_overall = summarize(away["overall"])

    home_venue = summarize(home["home"])
    away_venue = summarize(away["away"])

    def days_since(state):
        previous = state["last_match_date"]

        if previous is None:
            return 0

        return max(0, (match_date - previous).days)

    home_days = days_since(home)
    away_days = days_since(away)

    home_elo = home["elo"]
    away_elo = away["elo"]

    expected_home = 1.0 / (
        1.0 + 10.0 ** (
            (away_elo + HOME_ADVANTAGE - home_elo) / 400.0
        )
    )

    features = {
        "home_team": home_team,
        "away_team": away_team,

        "match_month": match_date.month,
        "match_day_of_week": match_date.dayofweek,

        "home_matches_played": home["matches_played"],
        "away_matches_played": away["matches_played"],

        "home_days_since_last_match": home_days,
        "away_days_since_last_match": away_days,

        "home_has_previous_match": int(
            home["last_match_date"] is not None
        ),
        "away_has_previous_match": int(
            away["last_match_date"] is not None
        ),

        "home_form_points_last5": home_overall["points"],
        "home_goals_for_avg_last5": home_overall["goals_for"],
        "home_goals_against_avg_last5": home_overall["goals_against"],
        "home_form_matches": home_overall["count"],

        "away_form_points_last5": away_overall["points"],
        "away_goals_for_avg_last5": away_overall["goals_for"],
        "away_goals_against_avg_last5": away_overall["goals_against"],
        "away_form_matches": away_overall["count"],

        "home_home_points_last5": home_venue["points"],
        "home_home_goals_for_avg_last5": home_venue["goals_for"],
        "home_home_goals_against_avg_last5": home_venue["goals_against"],
        "home_home_matches": home_venue["count"],

        "away_away_points_last5": away_venue["points"],
        "away_away_goals_for_avg_last5": away_venue["goals_for"],
        "away_away_goals_against_avg_last5": away_venue["goals_against"],
        "away_away_matches": away_venue["count"],

        "home_elo": home_elo,
        "away_elo": away_elo,
        "elo_difference": home_elo - away_elo,
        "elo_expected_home": expected_home,
    }

    return features


def actual_points(home_goals, away_goals):
    if home_goals > away_goals:
        return 3.0, 0.0, 1.0

    if home_goals < away_goals:
        return 0.0, 3.0, 0.0

    return 1.0, 1.0, 0.5


def process_completed_matches(results):
    states = {}
    feature_rows = []

    results = results.copy()

    results["match_date"] = pd.to_datetime(
        results["match_date"],
        errors="raise",
    )

    results = results.sort_values(
        ["match_date", "home_team", "away_team"]
    ).reset_index(drop=True)

    # Process complete calendar dates as batches.
    for match_date, daily_matches in results.groupby(
        "match_date",
        sort=True,
    ):
        daily_matches = daily_matches.reset_index(drop=True)

        # First calculate every feature using information
        # available strictly before this calendar date.
        for _, match in daily_matches.iterrows():
            features = build_features(
                match["home_team"],
                match["away_team"],
                match_date,
                states,
            )

            features.update({
                "match_date": match_date,
                "season": match["season"],
                "full_time_home_goals": int(
                    match["full_time_home_goals"]
                ),
                "full_time_away_goals": int(
                    match["full_time_away_goals"]
                ),
                "target": match["full_time_result"],
            })

            feature_rows.append(features)

        # Calculate Elo changes using the ratings that
        # existed before this date's matches.
        elo_deltas = defaultdict(float)
        daily_updates = []

        for _, match in daily_matches.iterrows():
            home_team = match["home_team"]
            away_team = match["away_team"]

            home = get_state(states, home_team)
            away = get_state(states, away_team)

            home_elo = home["elo"]
            away_elo = away["elo"]

            expected_home = 1.0 / (
                1.0 + 10.0 ** (
                    (away_elo + HOME_ADVANTAGE - home_elo) / 400.0
                )
            )

            home_points, away_points, actual_home = actual_points(
                int(match["full_time_home_goals"]),
                int(match["full_time_away_goals"]),
            )

            change = ELO_K * (actual_home - expected_home)

            elo_deltas[home_team] += change
            elo_deltas[away_team] -= change

            daily_updates.append({
                "home_team": home_team,
                "away_team": away_team,
                "home_points": home_points,
                "away_points": away_points,
                "home_goals": int(match["full_time_home_goals"]),
                "away_goals": int(match["full_time_away_goals"]),
            })

        # Only now update histories and ratings.
        for update in daily_updates:
            home = get_state(states, update["home_team"])
            away = get_state(states, update["away_team"])

            home["overall"].append((
                update["home_points"],
                update["home_goals"],
                update["away_goals"],
            ))

            home["home"].append((
                update["home_points"],
                update["home_goals"],
                update["away_goals"],
            ))

            away["overall"].append((
                update["away_points"],
                update["away_goals"],
                update["home_goals"],
            ))

            away["away"].append((
                update["away_points"],
                update["away_goals"],
                update["home_goals"],
            ))

            home["matches_played"] += 1
            away["matches_played"] += 1

            home["last_match_date"] = match_date
            away["last_match_date"] = match_date

        for team, change in elo_deltas.items():
            states[team]["elo"] += change

    return pd.DataFrame(feature_rows), states


def process_upcoming_fixtures(fixtures, states):
    fixtures = fixtures.copy()

    fixtures["match_date"] = pd.to_datetime(
        fixtures["match_date"],
        errors="raise",
    )

    rows = []

    for _, fixture in fixtures.iterrows():
        features = build_features(
            fixture["home_team"],
            fixture["away_team"],
            fixture["match_date"],
            states,
        )

        features.update({
            "match_date": fixture["match_date"],
            "kickoff_time": fixture["kickoff_time"],
        })

        rows.append(features)

    return pd.DataFrame(rows)


def validate_feature_frame(df, name):
    errors = []

    if df.empty:
        errors.append("Dataset is empty.")

    if df.isna().any().any():
        errors.append("Missing values detected.")

    numeric = df.select_dtypes(include=[np.number])

    if not np.isfinite(numeric.to_numpy()).all():
        errors.append("Infinite or invalid numeric values detected.")

    if "match_date" in df.columns:
        if not df["match_date"].is_monotonic_increasing:
            errors.append("Dates are not in chronological order.")

    if errors:
        print(f"\n{name}: FAILED")
        for error in errors:
            print(" -", error)
        return False

    print(f"{name}: PASSED")
    return True


def process_league(league):
    print("\n" + "=" * 70)
    print(league.upper())
    print("=" * 70)

    folder = BASE / league / "processed"

    results_file = folder / "combined_results.csv"
    fixtures_file = folder / "upcoming_fixtures_2627.csv"

    results = pd.read_csv(results_file)
    fixtures = pd.read_csv(fixtures_file)

    training_features, states = process_completed_matches(results)

    upcoming_features = process_upcoming_fixtures(
        fixtures,
        states,
    )

    training_features = training_features.sort_values(
        ["match_date", "home_team", "away_team"]
    ).reset_index(drop=True)

    upcoming_features = upcoming_features.sort_values(
        ["match_date", "kickoff_time", "home_team"]
    ).reset_index(drop=True)

    training_ok = validate_feature_frame(
        training_features,
        "Training features",
    )

    upcoming_ok = validate_feature_frame(
        upcoming_features,
        "Upcoming fixture features",
    )

    if not training_ok or not upcoming_ok:
        return False

    training_file = folder / "match_features.csv"
    upcoming_file = folder / "upcoming_fixture_features.csv"

    training_features.to_csv(
        training_file,
        index=False,
        date_format="%Y-%m-%d",
    )

    upcoming_features.to_csv(
        upcoming_file,
        index=False,
        date_format="%Y-%m-%d",
    )

    print("Training feature rows:", len(training_features))
    print("Upcoming feature rows:", len(upcoming_features))
    print("Feature columns:", len(training_features.columns) - 5)
    print("Saved:", training_file)
    print("Saved:", upcoming_file)

    return True


def main():
    print("=" * 70)
    print("MULTI-LEAGUE FEATURE ENGINEERING")
    print("=" * 70)

    outcomes = {}

    for league in LEAGUES:
        try:
            outcomes[league] = process_league(league)
        except Exception as exc:
            print(f"\nERROR in {league}: {exc}")
            outcomes[league] = False

    print("\n" + "=" * 70)
    print("FEATURE ENGINEERING SUMMARY")
    print("=" * 70)

    for league, passed in outcomes.items():
        print(f"{league:15} {'PASSED' if passed else 'FAILED'}")

    if not all(outcomes.values()):
        raise SystemExit(
            "Feature engineering failed for one or more leagues."
        )

    print("\nAll four leagues completed successfully.")


if __name__ == "__main__":
    main()
