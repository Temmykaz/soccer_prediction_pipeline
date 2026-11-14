
from pathlib import Path
from collections import defaultdict, deque

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

HISTORY_FILE = (
    ROOT / "data/processed/epl_historical_matches_with_2627_validation.csv"
)

MODEL_FILE = (
    ROOT / "models/football_only_random_forest_deployment.joblib"
)

PREDICTION_DIR = ROOT / "data/predictions"

FIXTURE_FILE = (
    PREDICTION_DIR / "upcoming_fixtures_2627.csv"
)

OUTPUT_FILE = (
    PREDICTION_DIR / "upcoming_predictions_2627.csv"
)

CLASS_LABELS = ["H", "D", "A"]

INITIAL_ELO = 1500.0
K_FACTOR = 20.0
HOME_ADVANTAGE = 60.0
FORM_WINDOW = 5

TEAM_ALIASES = {
    "Spurs": "Tottenham",
    "Man Utd": "Man United",
}

# These are the ten fixtures previously validated for matchweek 11.
DEFAULT_FIXTURES = [
    ("2026-11-21", "Man City", "Fulham"),
    ("2026-11-21", "Aston Villa", "Sunderland"),
    ("2026-11-21", "Bournemouth", "Nott'm Forest"),
    ("2026-11-21", "Chelsea", "Leeds"),
    ("2026-11-21", "Coventry", "Crystal Palace"),
    ("2026-11-21", "Tottenham", "Ipswich"),
    ("2026-11-21", "Newcastle", "Arsenal"),
    ("2026-11-22", "Hull", "Brighton"),
    ("2026-11-22", "Liverpool", "Man United"),
    ("2026-11-23", "Brentford", "Everton"),
]


def normalize_team(team):
    team = str(team).strip()
    return TEAM_ALIASES.get(team, team)


def create_fixture_file():
    PREDICTION_DIR.mkdir(parents=True, exist_ok=True)

    if not FIXTURE_FILE.exists():
        fixtures = pd.DataFrame(
            DEFAULT_FIXTURES,
            columns=["match_date", "home_team", "away_team"],
        )

        fixtures.to_csv(FIXTURE_FILE, index=False)

        print("Created fixture file:", FIXTURE_FILE)

    fixtures = pd.read_csv(FIXTURE_FILE)

    required = [
        "match_date",
        "home_team",
        "away_team",
    ]

    missing = [
        column for column in required
        if column not in fixtures.columns
    ]

    if missing:
        raise ValueError(
            f"Fixture file missing columns: {missing}"
        )

    fixtures = fixtures[required].copy()

    fixtures["match_date"] = pd.to_datetime(
        fixtures["match_date"],
        errors="coerce",
    )

    if fixtures["match_date"].isna().any():
        raise ValueError("Invalid fixture dates found.")

    fixtures["home_team"] = (
        fixtures["home_team"].map(normalize_team)
    )

    fixtures["away_team"] = (
        fixtures["away_team"].map(normalize_team)
    )

    if fixtures[["home_team", "away_team"]].isna().any().any():
        raise ValueError("Missing team names in fixtures.")

    if (fixtures["home_team"] == fixtures["away_team"]).any():
        raise ValueError("A team cannot play against itself.")

    if fixtures.duplicated(
        ["match_date", "home_team", "away_team"]
    ).any():
        raise ValueError("Duplicate fixtures detected.")

    return fixtures


def load_history():

    if not HISTORY_FILE.exists():
        raise FileNotFoundError(HISTORY_FILE)

    history = pd.read_csv(HISTORY_FILE)

    required = [
        "match_date",
        "home_team",
        "away_team",
        "full_time_home_goals",
        "full_time_away_goals",
    ]

    missing = [
        column for column in required
        if column not in history.columns
    ]

    if missing:
        raise ValueError(
            f"Historical data missing columns: {missing}"
        )

    history = history[required].copy()

    history["match_date"] = pd.to_datetime(
        history["match_date"],
        errors="coerce",
    )

    history["full_time_home_goals"] = pd.to_numeric(
        history["full_time_home_goals"],
        errors="coerce",
    )

    history["full_time_away_goals"] = pd.to_numeric(
        history["full_time_away_goals"],
        errors="coerce",
    )

    if history.isna().any().any():
        raise ValueError(
            "Historical data contains missing required values."
        )

    history["home_team"] = history["home_team"].map(normalize_team)
    history["away_team"] = history["away_team"].map(normalize_team)

    history = history.sort_values(
        "match_date"
    ).reset_index(drop=True)

    if history.duplicated(
        ["match_date", "home_team", "away_team"]
    ).any():
        raise ValueError("Duplicate historical matches detected.")

    if (
        history["full_time_home_goals"].lt(0).any()
        or history["full_time_away_goals"].lt(0).any()
    ):
        raise ValueError("Invalid historical scores.")

    history["full_time_result"] = np.select(
        [
            history["full_time_home_goals"]
            > history["full_time_away_goals"],

            history["full_time_home_goals"]
            < history["full_time_away_goals"],
        ],
        ["H", "A"],
        default="D",
    )

    return history


def summarize(history):

    records = list(history)

    return {
        "matches": len(records),
        "points": sum(r["points"] for r in records),
        "wins": sum(r["win"] for r in records),
        "draws": sum(r["draw"] for r in records),
        "losses": sum(r["loss"] for r in records),
        "goals_for": sum(r["goals_for"] for r in records),
        "goals_against": sum(r["goals_against"] for r in records),
        "goal_difference": sum(
            r["goals_for"] - r["goals_against"]
            for r in records
        ),
    }


def form_record(home_goals, away_goals, is_home):

    if home_goals > away_goals:
        if is_home:
            points, win, draw, loss = 3, 1, 0, 0
        else:
            points, win, draw, loss = 0, 0, 0, 1

    elif home_goals < away_goals:
        if is_home:
            points, win, draw, loss = 0, 0, 0, 1
        else:
            points, win, draw, loss = 3, 1, 0, 0

    else:
        points, win, draw, loss = 1, 0, 1, 0

    return {
        "points": points,
        "win": win,
        "draw": draw,
        "loss": loss,
        "goals_for": (
            home_goals if is_home else away_goals
        ),
        "goals_against": (
            away_goals if is_home else home_goals
        ),
    }


def build_form_histories(history):

    overall = defaultdict(
        lambda: deque(maxlen=FORM_WINDOW)
    )

    home_only = defaultdict(
        lambda: deque(maxlen=FORM_WINDOW)
    )

    away_only = defaultdict(
        lambda: deque(maxlen=FORM_WINDOW)
    )

    for row in history.itertuples(index=False):

        home = row.home_team
        away = row.away_team

        hg = int(row.full_time_home_goals)
        ag = int(row.full_time_away_goals)

        home_record = form_record(hg, ag, True)
        away_record = form_record(hg, ag, False)

        overall[home].append(home_record)
        overall[away].append(away_record)

        home_only[home].append(home_record)
        away_only[away].append(away_record)

    return overall, home_only, away_only


def add_form_features(output, home, away, histories):

    overall, home_only, away_only = histories

    groups = [
        (
            "home_team_last5",
            summarize(overall[home]),
        ),
        (
            "away_team_last5",
            summarize(overall[away]),
        ),
        (
            "home_team_home_last5",
            summarize(home_only[home]),
        ),
        (
            "away_team_away_last5",
            summarize(away_only[away]),
        ),
    ]

    for prefix, values in groups:
        for name, value in values.items():
            output[f"{prefix}_{name}"] = value


def calculate_elo_before_date(history, fixture_date):

    prior = history[
        history["match_date"] < fixture_date
    ]

    ratings = {}

    for _, day_matches in prior.groupby(
        prior["match_date"].dt.normalize(),
        sort=True,
    ):

        changes = defaultdict(float)

        for row in day_matches.itertuples(index=False):

            home = row.home_team
            away = row.away_team

            home_rating = ratings.get(home, INITIAL_ELO)
            away_rating = ratings.get(away, INITIAL_ELO)

            expected_home = 1.0 / (
                1.0 + 10.0 ** (
                    (
                        away_rating
                        - home_rating
                        - HOME_ADVANTAGE
                    ) / 400.0
                )
            )

            result = row.full_time_result

            actual_home = {
                "H": 1.0,
                "D": 0.5,
                "A": 0.0,
            }[result]

            change = K_FACTOR * (
                actual_home - expected_home
            )

            changes[home] += change
            changes[away] -= change

        for team, change in changes.items():
            ratings[team] = (
                ratings.get(team, INITIAL_ELO) + change
            )

    return ratings


def build_fixture_features(history, fixtures, feature_columns):

    rows = []

    # Each fixture date uses only matches completed BEFORE that date.
    for fixture in fixtures.itertuples(index=False):

        fixture_date = fixture.match_date
        home = fixture.home_team
        away = fixture.away_team

        prior = history[
            history["match_date"] < fixture_date
        ].copy()

        histories = build_form_histories(prior)

        output = {
            "home_team": home,
            "away_team": away,
            "match_month": fixture_date.month,
            "match_day_of_week": fixture_date.dayofweek,
        }

        add_form_features(
            output,
            home,
            away,
            histories,
        )

        ratings = calculate_elo_before_date(
            history,
            fixture_date,
        )

        home_elo = ratings.get(home, INITIAL_ELO)
        away_elo = ratings.get(away, INITIAL_ELO)

        output["home_team_elo"] = home_elo
        output["away_team_elo"] = away_elo

        output["elo_difference"] = (
            home_elo + HOME_ADVANTAGE - away_elo
        )

        rows.append(output)

    features = pd.DataFrame(rows)

    missing = [
        column for column in feature_columns
        if column not in features.columns
    ]

    extra = [
        column for column in features.columns
        if column not in feature_columns
    ]

    if missing or extra:
        raise ValueError(
            f"Feature mismatch. Missing: {missing}; Extra: {extra}"
        )

    features = features[feature_columns].copy()

    if features.isna().any().any():
        raise ValueError("Missing values in prediction features.")

    return features


def align_probabilities(model, X, class_order):

    raw = model.predict_proba(X)

    aligned = np.zeros(
        (len(X), len(class_order)),
        dtype=float,
    )

    for index, label in enumerate(model.classes_):
        target_index = class_order.index(label)
        aligned[:, target_index] = raw[:, index]

    totals = aligned.sum(axis=1, keepdims=True)

    if (totals <= 0).any():
        raise ValueError("Invalid probability totals.")

    return aligned / totals


def main():

    print("=" * 65)
    print("UPCOMING EPL FIXTURE PREDICTION ENGINE")
    print("=" * 65)

    if not MODEL_FILE.exists():
        raise FileNotFoundError(MODEL_FILE)

    print("\nLoading deployment model...")

    bundle = joblib.load(MODEL_FILE)

    required_bundle_keys = [
        "model",
        "feature_columns",
        "class_order",
    ]

    for key in required_bundle_keys:
        if key not in bundle:
            raise ValueError(
                f"Deployment model missing: {key}"
            )

    if bundle["class_order"] != CLASS_LABELS:
        raise ValueError("Unexpected model class order.")

    print("Loading completed match history...")

    history = load_history()

    fixtures = create_fixture_file()

    latest_history_date = history["match_date"].max()

    if (fixtures["match_date"] <= latest_history_date).any():
        raise ValueError(
            "At least one fixture is not after the latest "
            "completed historical match."
        )

    print("\nHistorical matches:", len(history))
    print("Latest completed match:", latest_history_date.date())
    print("Upcoming fixtures:", len(fixtures))

    print("\nGenerating fixture features...")

    X = build_fixture_features(
        history,
        fixtures,
        bundle["feature_columns"],
    )

    print("Feature count:", X.shape[1])
    print("Feature validation: PASSED")

    print("\nGenerating probabilities...")

    probabilities = align_probabilities(
        bundle["model"],
        X,
        bundle["class_order"],
    )

    output = fixtures.copy()

    output["home_probability"] = probabilities[:, 0]
    output["draw_probability"] = probabilities[:, 1]
    output["away_probability"] = probabilities[:, 2]

    output["predicted_outcome"] = np.array(
        CLASS_LABELS
    )[np.argmax(probabilities, axis=1)]

    output["prediction_confidence"] = probabilities.max(axis=1)

    output["model_training_end"] = bundle.get(
        "training_end",
        str(latest_history_date.date()),
    )

    output["historical_matches_used"] = len(history)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    display = output[
        [
            "match_date",
            "home_team",
            "away_team",
            "home_probability",
            "draw_probability",
            "away_probability",
            "predicted_outcome",
        ]
    ].copy()

    probability_columns = [
        "home_probability",
        "draw_probability",
        "away_probability",
    ]

    display[probability_columns] = (
        display[probability_columns] * 100
    ).round(1)

    print("\n" + "=" * 85)
    print("UPCOMING FIXTURE PROBABILITIES")
    print("=" * 85)

    print(display.to_string(index=False))

    print("\n" + "=" * 65)
    print("PREDICTIONS GENERATED SUCCESSFULLY")
    print("=" * 65)

    print("Fixtures:", len(output))
    print("Model:", MODEL_FILE.name)
    print("Output:", OUTPUT_FILE)

    print(
        "\nProbabilities are estimates, not guarantees. "
        "They should not be interpreted as certain outcomes."
    )


if __name__ == "__main__":
    main()
