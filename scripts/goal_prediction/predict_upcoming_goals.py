from scipy.stats import poisson
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import json
import importlib.util


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "goal_prediction"
MODEL_DIR = ROOT / "models" / "goal_prediction"

OUTPUT_DIR = DATA_DIR / "predictions"

LEAGUES = {
    "epl": {
        "name": "Premier League",
        "fixture_file": (
            ROOT / "data" / "predictions"
            / "upcoming_fixtures_2627.csv"
        ),
        "feature_source": "existing_epl_fixture_builder",
    },
    "laliga": {
        "name": "La Liga",
        "fixture_file": (
            ROOT / "data" / "leagues" / "laliga"
            / "processed" / "upcoming_fixture_features.csv"
        ),
        "feature_source": "existing_league_features",
    },
    "bundesliga": {
        "name": "Bundesliga",
        "fixture_file": (
            ROOT / "data" / "leagues" / "bundesliga"
            / "processed" / "upcoming_fixture_features.csv"
        ),
        "feature_source": "existing_league_features",
    },
    "serie_a": {
        "name": "Serie A",
        "fixture_file": (
            ROOT / "data" / "leagues" / "serie_a"
            / "processed" / "upcoming_fixture_features.csv"
        ),
        "feature_source": "existing_league_features",
    },
    "ligue_1": {
        "name": "Ligue 1",
        "fixture_file": (
            ROOT / "data" / "leagues" / "ligue_1"
            / "processed" / "upcoming_fixture_features.csv"
        ),
        "feature_source": "existing_league_features",
    },
    "championship": {
        "name": "EFL Championship",
        "fixture_file": (
            ROOT / "data" / "leagues" / "championship"
            / "processed" / "upcoming_fixture_features.csv"
        ),
        "feature_source": "existing_league_features",
    },
    "eredivisie": {
        "name": "Eredivisie",
        "fixture_file": (
            ROOT / "data" / "leagues" / "eredivisie"
            / "processed" / "upcoming_fixture_features.csv"
        ),
        "feature_source": "existing_league_features",
    },
    "primeira_liga": {
        "name": "Primeira Liga",
        "fixture_file": (
            ROOT / "data" / "leagues" / "primeira_liga"
            / "processed" / "upcoming_fixture_features.csv"
        ),
        "feature_source": "existing_league_features",
    },
    "pro_league": {
        "name": "Belgian Pro League",
        "fixture_file": (
            ROOT / "data" / "leagues" / "pro_league"
            / "processed" / "upcoming_fixture_features.csv"
        ),
        "feature_source": "existing_league_features",
    },
    "super_lig": {
        "name": "Super Lig",
        "fixture_file": (
            ROOT / "data" / "leagues" / "super_lig"
            / "processed" / "upcoming_fixture_features.csv"
        ),
        "feature_source": "existing_league_features",
    },
    "scottish_premiership": {
        "name": "Scottish Premiership",
        "fixture_file": (
            ROOT / "data" / "leagues" / "scottish_premiership"
            / "processed" / "upcoming_fixture_features.csv"
        ),
        "feature_source": "existing_league_features",
    },
}

SEASON = "2026/27"

POISSON_TAIL_QUANTILE = 0.9999

SAVE_FULL_SCORELINE_DISTRIBUTIONS = True


# ============================================================
# EPL FEATURE BUILDER IMPORT
# ============================================================

def load_epl_feature_builder():

    script_path = (
        ROOT / "scripts" / "generate_upcoming_predictions.py"
    )

    if not script_path.exists():
        raise FileNotFoundError(
            f"Existing EPL feature builder not found: {script_path}"
        )

    spec = importlib.util.spec_from_file_location(
        "existing_epl_prediction_builder",
        script_path,
    )

    if spec is None or spec.loader is None:
        raise ImportError(
            "Could not load existing EPL feature builder."
        )

    module = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(module)

    return module


# ============================================================
# VALIDATION
# ============================================================

def validate_fixture_columns(fixtures, league):

    required = [
        "match_date",
        "home_team",
        "away_team",
    ]

    missing = [
        column
        for column in required
        if column not in fixtures.columns
    ]

    if missing:
        raise ValueError(
            f"{league}: missing fixture columns: {missing}"
        )

    fixtures = fixtures.copy()

    fixtures["match_date"] = pd.to_datetime(
        fixtures["match_date"],
        errors="coerce",
    )

    if fixtures["match_date"].isna().any():
        raise ValueError(
            f"{league}: invalid fixture dates."
        )

    for column in ["home_team", "away_team"]:

        fixtures[column] = (
            fixtures[column]
            .astype("string")
            .str.strip()
        )

        if fixtures[column].isna().any():
            raise ValueError(
                f"{league}: missing team names in {column}."
            )

        if fixtures[column].eq("").any():
            raise ValueError(
                f"{league}: empty team names in {column}."
            )

    if (
        fixtures["home_team"]
        == fixtures["away_team"]
    ).any():
        raise ValueError(
            f"{league}: a team is scheduled against itself."
        )

    if fixtures.duplicated(
        ["match_date", "home_team", "away_team"]
    ).any():
        raise ValueError(
            f"{league}: duplicate fixtures detected."
        )

    return fixtures


def load_metadata(league):

    path = DATA_DIR / league / "metadata.json"

    if not path.exists():
        raise FileNotFoundError(path)

    with open(path, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    features = metadata.get("features")

    if not features:
        raise ValueError(
            f"{league}: metadata has no feature list."
        )

    if len(features) != metadata.get("feature_count"):
        raise ValueError(
            f"{league}: feature count does not match metadata."
        )

    return metadata, features


def load_models(league):

    league_dir = MODEL_DIR / league

    home_path = (
        league_dir / "poisson_regression_home.joblib"
    )

    away_path = (
        league_dir / "poisson_regression_away.joblib"
    )

    if not home_path.exists():
        raise FileNotFoundError(home_path)

    if not away_path.exists():
        raise FileNotFoundError(away_path)

    home_model = joblib.load(home_path)
    away_model = joblib.load(away_path)

    return home_model, away_model


# ============================================================
# FIXTURE FEATURE GENERATION
# ============================================================

def build_epl_features(fixtures, feature_columns):

    print("  Loading existing EPL feature builder...")

    builder = load_epl_feature_builder()

    print("  Loading completed EPL match history...")

    history = builder.load_history()

    latest_date = history["match_date"].max()

    if (
        fixtures["match_date"] <= latest_date
    ).any():
        raise ValueError(
            "EPL fixtures must be after the latest "
            "completed historical match."
        )

    print("  Latest completed match:", latest_date.date())

    print("  Calculating EPL form and Elo features...")

    features = builder.build_fixture_features(
        history,
        fixtures,
        feature_columns,
    )

    return features


def load_other_league_features(
    league,
    fixture_path,
    feature_columns,
):

    if not fixture_path.exists():
        raise FileNotFoundError(fixture_path)

    fixtures = pd.read_csv(fixture_path)

    fixtures = validate_fixture_columns(
        fixtures,
        league,
    )

    missing = [
        column
        for column in feature_columns
        if column not in fixtures.columns
    ]

    if missing:
        raise ValueError(
            f"{league}: missing model features: {missing}"
        )

    features = fixtures[feature_columns].copy()

    return fixtures, features


def prepare_league_inputs(league, config, feature_columns):

    fixture_path = config["fixture_file"]

    if not fixture_path.exists():
        raise FileNotFoundError(fixture_path)

    if league == "epl":

        fixtures = pd.read_csv(fixture_path)

        fixtures = validate_fixture_columns(
            fixtures,
            league,
        )

        features = build_epl_features(
            fixtures,
            feature_columns,
        )

    else:

        fixtures, features = load_other_league_features(
            league,
            fixture_path,
            feature_columns,
        )

    if len(fixtures) != len(features):
        raise ValueError(
            f"{league}: fixture and feature row counts differ."
        )

    if list(features.columns) != feature_columns:
        raise ValueError(
            f"{league}: feature ordering does not match metadata."
        )

    if features.isna().any().any():
        missing_counts = (
            features.isna()
            .sum()
            .loc[lambda values: values > 0]
            .to_dict()
        )

        raise ValueError(
            f"{league}: missing feature values: {missing_counts}"
        )

    return fixtures, features


# ============================================================
# SCORELINE PROBABILITY DISTRIBUTION
# ============================================================

def build_scoreline_distribution(
    expected_home_goals,
    expected_away_goals,
):

    home_max = max(
        8,
        int(
            poisson.ppf(
                POISSON_TAIL_QUANTILE,
                expected_home_goals,
            )
        ),
    )

    away_max = max(
        8,
        int(
            poisson.ppf(
                POISSON_TAIL_QUANTILE,
                expected_away_goals,
            )
        ),
    )

    home_scores = np.arange(home_max + 1)
    away_scores = np.arange(away_max + 1)

    home_probabilities = poisson.pmf(
        home_scores,
        expected_home_goals,
    )

    away_probabilities = poisson.pmf(
        away_scores,
        expected_away_goals,
    )

    matrix = np.outer(
        home_probabilities,
        away_probabilities,
    )

    total = matrix.sum()

    if (
        not np.isfinite(total)
        or total <= 0
    ):
        raise ValueError(
            "Invalid scoreline probability distribution."
        )

    matrix = matrix / total

    return matrix


def summarize_scoreline(matrix):

    home_draw_away = matrix.shape

    home_probability = 0.0
    draw_probability = 0.0
    away_probability = 0.0

    for home_goals in range(home_draw_away[0]):

        for away_goals in range(home_draw_away[1]):

            probability = matrix[
                home_goals,
                away_goals,
            ]

            if home_goals > away_goals:
                home_probability += probability

            elif home_goals == away_goals:
                draw_probability += probability

            else:
                away_probability += probability

    flat_indices = np.argsort(
        matrix.ravel()
    )[::-1]

    top_scores = []

    for index in flat_indices[:3]:

        home_goals, away_goals = np.unravel_index(
            index,
            matrix.shape,
        )

        probability = matrix[
            home_goals,
            away_goals,
        ]

        top_scores.append({
            "score": f"{home_goals}-{away_goals}",
            "probability": float(probability),
        })

    return {
        "home_probability": home_probability,
        "draw_probability": draw_probability,
        "away_probability": away_probability,
        "top_scores": top_scores,
    }


# ============================================================
# PREDICTION GENERATION
# ============================================================

def predict_league(league, config):

    print("\n" + "=" * 70)
    print(f"PROCESSING {config['name'].upper()}")
    print("=" * 70)

    metadata, feature_columns = load_metadata(league)

    print("  Metadata validated.")
    print("  Features:", len(feature_columns))

    fixtures, features = prepare_league_inputs(
        league,
        config,
        feature_columns,
    )

    print("  Fixtures:", len(fixtures))
    print("  Feature validation: PASSED")

    print("  Loading trained Poisson models...")

    home_model, away_model = load_models(league)

    print("  Predicting expected goals...")

    expected_home = np.asarray(
        home_model.predict(features),
        dtype=float,
    )

    expected_away = np.asarray(
        away_model.predict(features),
        dtype=float,
    )

    if (
        not np.isfinite(expected_home).all()
        or not np.isfinite(expected_away).all()
    ):
        raise ValueError(
            f"{league}: model produced non-finite predictions."
        )

    if (
        (expected_home < 0).any()
        or (expected_away < 0).any()
    ):
        raise ValueError(
            f"{league}: model produced negative expected goals."
        )

    # Consistent fixture columns across all five leagues.
    output = fixtures[
        [
            "match_date",
            "home_team",
            "away_team",
        ]
    ].copy()

    output["league"] = config["name"]
    output["season"] = SEASON

    output["expected_home_goals"] = expected_home
    output["expected_away_goals"] = expected_away

    output["goal_model"] = "PoissonRegressor"

    output["model_selection_basis"] = (
        "Validation performance"
    )

    output["historical_training_matches"] = (
        metadata["training_matches"]
    )

    output["validation_matches"] = (
        metadata["validation_matches"]
    )

    scoreline_records = []

    home_probabilities = []
    draw_probabilities = []
    away_probabilities = []

    most_likely_scores = []
    most_likely_probabilities = []

    second_scores = []
    second_probabilities = []

    third_scores = []
    third_probabilities = []

    print("  Building scoreline distributions...")

    for row_index, row in output.iterrows():

        matrix = build_scoreline_distribution(
            expected_home[row_index],
            expected_away[row_index],
        )

        summary = summarize_scoreline(matrix)

        home_probabilities.append(
            summary["home_probability"]
        )

        draw_probabilities.append(
            summary["draw_probability"]
        )

        away_probabilities.append(
            summary["away_probability"]
        )

        top = summary["top_scores"]

        most_likely_scores.append(top[0]["score"])
        most_likely_probabilities.append(top[0]["probability"])

        second_scores.append(top[1]["score"])
        second_probabilities.append(top[1]["probability"])

        third_scores.append(top[2]["score"])
        third_probabilities.append(top[2]["probability"])

        if SAVE_FULL_SCORELINE_DISTRIBUTIONS:

            for home_goals in range(matrix.shape[0]):

                for away_goals in range(matrix.shape[1]):

                    scoreline_records.append({
                        "league": config["name"],
                        "match_date": row["match_date"],
                        "home_team": row["home_team"],
                        "away_team": row["away_team"],
                        "home_goals": home_goals,
                        "away_goals": away_goals,
                        "scoreline": (
                            f"{home_goals}-{away_goals}"
                        ),
                        "probability": matrix[
                            home_goals,
                            away_goals,
                        ],
                    })

    output["home_probability"] = home_probabilities
    output["draw_probability"] = draw_probabilities
    output["away_probability"] = away_probabilities

    output["most_likely_score"] = most_likely_scores

    output["most_likely_score_probability"] = (
        most_likely_probabilities
    )

    output["second_most_likely_score"] = second_scores
    output["second_score_probability"] = second_probabilities

    output["third_most_likely_score"] = third_scores
    output["third_score_probability"] = third_probabilities

    output["home_probability_pct"] = (
        output["home_probability"] * 100
    )

    output["draw_probability_pct"] = (
        output["draw_probability"] * 100
    )

    output["away_probability_pct"] = (
        output["away_probability"] * 100
    )

    output["most_likely_score_probability_pct"] = (
        output["most_likely_score_probability"] * 100
    )

    output = output.sort_values(
        ["match_date", "home_team"]
    ).reset_index(drop=True)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR
        / f"{league}_goal_predictions_2627.csv"
    )

    output.to_csv(
        output_path,
        index=False,
    )

    print("  Predictions saved:", output_path.name)

    print(
        "  Average expected home goals:",
        round(output["expected_home_goals"].mean(), 3),
    )

    print(
        "  Average expected away goals:",
        round(output["expected_away_goals"].mean(), 3),
    )

    print(
        "  Most likely scoreline:",
        output["most_likely_score"].mode().iloc[0],
    )

    scoreline_output = pd.DataFrame(
        scoreline_records
    )

    return output, scoreline_output


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("FIVE-LEAGUE UPCOMING GOAL PREDICTION ENGINE")
    print("=" * 75)

    print("\nUsing independently trained league-specific models.")
    print("Primary model: Poisson Regression.")
    print("Model selection: validation performance.")
    print("Test data is not used for fitting or prediction tuning.")

    all_predictions = []
    all_scorelines = []

    for league, config in LEAGUES.items():

        predictions, scorelines = predict_league(
            league,
            config,
        )

        all_predictions.append(predictions)

        if SAVE_FULL_SCORELINE_DISTRIBUTIONS:
            all_scorelines.append(scorelines)

    combined = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    combined = combined.sort_values(
        ["match_date", "league", "home_team"]
    ).reset_index(drop=True)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    combined_path = (
        OUTPUT_DIR
        / "five_league_goal_predictions_2627.csv"
    )

    combined.to_csv(
        combined_path,
        index=False,
    )

    if SAVE_FULL_SCORELINE_DISTRIBUTIONS:

        combined_scorelines = pd.concat(
            all_scorelines,
            ignore_index=True,
        )

        scoreline_path = (
            OUTPUT_DIR
            / "five_league_scoreline_probabilities_2627.csv"
        )

        combined_scorelines.to_csv(
            scoreline_path,
            index=False,
        )

    else:
        scoreline_path = None

    summary = (
        combined.groupby("league")
        .agg(
            fixtures=("home_team", "count"),
            average_home_goals=(
                "expected_home_goals",
                "mean",
            ),
            average_away_goals=(
                "expected_away_goals",
                "mean",
            ),
        )
        .reset_index()
    )

    summary_path = (
        OUTPUT_DIR
        / "five_league_prediction_summary_2627.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    print("\n" + "=" * 75)
    print("FIVE-LEAGUE PREDICTION SUMMARY")
    print("=" * 75)

    print(
        summary.round(3).to_string(index=False)
    )

    print("\nTotal fixtures:", len(combined))

    print("\nCombined predictions:")
    print(combined_path)

    print("\nPrediction summary:")
    print(summary_path)

    if scoreline_path is not None:
        print("\nFull scoreline probabilities:")
        print(scoreline_path)

    print("\n" + "=" * 75)
    print("GOAL PREDICTION ENGINE COMPLETED SUCCESSFULLY")
    print("=" * 75)

    print(
        "\nThese are statistical estimates, not guaranteed results."
    )


if __name__ == "__main__":
    main()
