
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from soccer_pipeline.features.form_features import build_form_features
from soccer_pipeline.features.elo_features import build_elo_features


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

HISTORY_FILE = ROOT / "data/processed/epl_features.csv"

MODEL_FILE = (
    ROOT / "models/calibrated_market_hybrid_random_forest.joblib"
)

DEFAULT_INPUT_FILE = ROOT / "data/upcoming_fixtures.csv"

DEFAULT_OUTPUT_FILE = (
    ROOT / "data/predictions/upcoming_predictions.csv"
)

CLASSES = ["H", "D", "A"]

ODDS_COLUMNS = [
    "odds_b365_home",
    "odds_b365_draw",
    "odds_b365_away",
]

MARKET_FEATURES = [
    "market_home_probability",
    "market_draw_probability",
    "market_away_probability",
]

HISTORY_COLUMNS = [
    "match_date",
    "home_team",
    "away_team",
    "full_time_home_goals",
    "full_time_away_goals",
    "full_time_result",
]


# ---------------------------------------------------------
# DATA VALIDATION
# ---------------------------------------------------------

def load_history():
    print("Loading historical EPL matches...")

    if not HISTORY_FILE.exists():
        raise FileNotFoundError(HISTORY_FILE)

    data = pd.read_csv(HISTORY_FILE)

    missing = [
        col for col in HISTORY_COLUMNS
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Historical dataset is missing columns: {missing}"
        )

    history = data[HISTORY_COLUMNS].copy()

    history["match_date"] = pd.to_datetime(
        history["match_date"],
        errors="coerce",
    )

    history = history.dropna(
        subset=HISTORY_COLUMNS
    ).copy()

    history["home_team"] = history["home_team"].astype(str).str.strip()
    history["away_team"] = history["away_team"].astype(str).str.strip()
    history["full_time_result"] = (
        history["full_time_result"].astype(str).str.strip()
    )

    history = history.sort_values(
        ["match_date", "home_team", "away_team"]
    ).reset_index(drop=True)

    if history.empty:
        raise ValueError("No valid historical matches found.")

    if history.duplicated(
        ["match_date", "home_team", "away_team"]
    ).any():
        raise ValueError(
            "Duplicate historical fixtures detected."
        )

    print(f"Historical matches loaded: {len(history):,}")
    print(
        "Latest historical match:",
        history["match_date"].max().date(),
    )

    return history


def load_fixtures(input_file):
    print("\nLoading upcoming fixtures...")

    path = Path(input_file)

    if not path.is_absolute():
        path = ROOT / path

    if not path.exists():
        raise FileNotFoundError(
            f"Upcoming fixtures file not found: {path}"
        )

    fixtures = pd.read_csv(path)

    required = [
        "match_date",
        "home_team",
        "away_team",
        *ODDS_COLUMNS,
    ]

    missing = [
        col for col in required
        if col not in fixtures.columns
    ]

    if missing:
        raise ValueError(
            f"Upcoming fixtures file is missing: {missing}"
        )

    fixtures = fixtures[required].copy()

    fixtures["match_date"] = pd.to_datetime(
        fixtures["match_date"],
        errors="coerce",
    )

    if fixtures["match_date"].isna().any():
        raise ValueError("Invalid fixture dates found.")

    for col in ["home_team", "away_team"]:
        fixtures[col] = (
            fixtures[col].astype(str).str.strip()
        )

        if fixtures[col].isna().any() or (
            fixtures[col] == ""
        ).any():
            raise ValueError(
                f"Missing team names in {col}."
            )

    if (fixtures["home_team"] == fixtures["away_team"]).any():
        raise ValueError(
            "A team cannot play against itself."
        )

    if fixtures.duplicated(
        ["match_date", "home_team", "away_team"]
    ).any():
        raise ValueError(
            "Duplicate upcoming fixtures detected."
        )

    odds = fixtures[ODDS_COLUMNS].apply(
        pd.to_numeric,
        errors="coerce",
    )

    if odds.isna().any().any():
        raise ValueError(
            "Missing or invalid Bet365 odds. "
            "All three odds are required."
        )

    if (odds <= 1.0).any().any():
        raise ValueError(
            "All decimal odds must be greater than 1.0."
        )

    fixtures[ODDS_COLUMNS] = odds

    print(f"Upcoming fixtures loaded: {len(fixtures)}")

    return fixtures


# ---------------------------------------------------------
# MARKET PROBABILITIES
# ---------------------------------------------------------

def calculate_market_probabilities(fixtures):
    odds = fixtures[ODDS_COLUMNS].to_numpy(
        dtype=float
    )

    implied = 1.0 / odds

    probabilities = implied / implied.sum(
        axis=1,
        keepdims=True,
    )

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Invalid market probabilities generated."
        )

    return probabilities


# ---------------------------------------------------------
# PRE-MATCH FEATURE ENGINEERING
# ---------------------------------------------------------

def create_fixture_features(history, fixture):
    """
    Calculate features for one upcoming fixture.

    Historical results are used to calculate form and Elo.
    The fixture itself receives dummy scores only because
    the existing feature builders require result columns.

    Its features are calculated before its dummy result is
    applied, so that dummy result never enters the features.
    """

    fixture_row = {
        "match_date": fixture["match_date"],
        "home_team": fixture["home_team"],
        "away_team": fixture["away_team"],

        # Dummy values required by existing feature builders.
        # The fixture is later than all historical matches.
        "full_time_home_goals": 0,
        "full_time_away_goals": 0,
        "full_time_result": "D",
    }

    fixture_df = pd.DataFrame([fixture_row])

    combined = pd.concat(
        [history, fixture_df],
        ignore_index=True,
    )

    # Existing form calculation.
    with_form = build_form_features(
        combined,
        window=5,
    )

    # Existing Elo calculation.
    with_elo = build_elo_features(
        with_form,
        initial_rating=1500.0,
        k_factor=20.0,
        home_advantage=60.0,
    )

    # The upcoming fixture is the final row.
    features = with_elo.iloc[-1].copy()

    features["match_month"] = (
        pd.Timestamp(fixture["match_date"]).month
    )

    features["match_day_of_week"] = (
        pd.Timestamp(fixture["match_date"]).day_of_week
    )

    return features


def prepare_prediction_features(history, fixtures, bundle):
    print("\nCalculating pre-match features...")

    latest_history_date = history["match_date"].max()

    if not (
        fixtures["match_date"] > latest_history_date
    ).all():
        raise ValueError(
            "Every upcoming fixture must be dated after "
            f"the latest historical match ({latest_history_date.date()})."
        )

    historical_teams = set(
        history["home_team"].unique()
    ) | set(
        history["away_team"].unique()
    )

    feature_rows = []

    for index, fixture in fixtures.iterrows():

        if (
            fixture["home_team"] not in historical_teams
            or fixture["away_team"] not in historical_teams
        ):
            unknown = [
                team
                for team in [
                    fixture["home_team"],
                    fixture["away_team"],
                ]
                if team not in historical_teams
            ]

            print(
                f"WARNING: New or unseen team(s) in fixture "
                f"{index + 1}: {unknown}. "
                "Default historical form/Elo will be used "
                "where no history exists."
            )

        row = create_fixture_features(
            history,
            fixture,
        )

        feature_rows.append(row)

        print(
            f"Processed {index + 1}/{len(fixtures)}: "
            f"{fixture['home_team']} vs "
            f"{fixture['away_team']}"
        )

    feature_data = pd.DataFrame(feature_rows)

    feature_columns = bundle["feature_columns"]

    market_probabilities = calculate_market_probabilities(
        fixtures
    )

    for index, column in enumerate(MARKET_FEATURES):
        feature_data[column] = market_probabilities[:, index]

    missing = [
        col for col in feature_columns
        if col not in feature_data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing model features: {missing}"
        )

    X = feature_data[feature_columns].copy()

    if X.isna().any().any():
        missing_features = X.columns[
            X.isna().any()
        ].tolist()

        raise ValueError(
            f"Missing values in prediction features: "
            f"{missing_features}"
        )

    return X, market_probabilities


# ---------------------------------------------------------
# MODEL AND CALIBRATION
# ---------------------------------------------------------

def align_model_probabilities(model, X):
    transformed = bundle_preprocessor.transform(X)

    raw = model.predict_proba(transformed)

    model_classes = list(model.classes_)

    order = [
        model_classes.index(i)
        for i in range(3)
    ]

    probabilities = raw[:, order]

    return probabilities / probabilities.sum(
        axis=1,
        keepdims=True,
    )


def softmax(values):
    values = values - values.max(
        axis=1,
        keepdims=True,
    )

    exp_values = np.exp(values)

    return exp_values / exp_values.sum(
        axis=1,
        keepdims=True,
    )


def apply_temperature(probabilities, temperature):
    logits = np.log(
        np.clip(probabilities, 1e-8, 1.0)
    )

    return softmax(logits / temperature)


def apply_logistic_calibration(calibrator, probabilities):
    log_probabilities = np.log(
        np.clip(probabilities, 1e-8, 1.0)
    )

    raw = calibrator.predict_proba(log_probabilities)

    classes = list(calibrator.classes_)

    order = [
        classes.index(i)
        for i in range(3)
    ]

    calibrated = raw[:, order]

    return calibrated / calibrated.sum(
        axis=1,
        keepdims=True,
    )


# ---------------------------------------------------------
# PREDICTION
# ---------------------------------------------------------

def apply_draw_threshold(probabilities, threshold):
    predictions = np.argmax(
        probabilities,
        axis=1,
    )

    for i in range(len(predictions)):
        if probabilities[i, 1] >= threshold:
            predictions[i] = 1
        elif probabilities[i, 0] >= probabilities[i, 2]:
            predictions[i] = 0
        else:
            predictions[i] = 2

    return np.array(CLASSES)[predictions]


def make_predictions(fixtures, X, market_probabilities, bundle):
    print("\nGenerating predictions...")

    global bundle_preprocessor
    bundle_preprocessor = bundle["preprocessor"]

    model = bundle["model"]

    raw = align_model_probabilities(
        model,
        X,
    )

    temperature = bundle["temperature"]

    temperature_probabilities = apply_temperature(
        raw,
        temperature,
    )

    logistic_probabilities = apply_logistic_calibration(
        bundle["logistic_calibrator"],
        raw,
    )

    threshold = bundle["draw_thresholds"][
        "multiclass_logistic"
    ]["threshold"]

    output = fixtures.copy()

    # Compare calibrated model probabilities against the market.
    model_gaps = (
        logistic_probabilities - market_probabilities
    ) * 100

    output["model_market_home_gap_pp"] = model_gaps[:, 0]
    output["model_market_draw_gap_pp"] = model_gaps[:, 1]
    output["model_market_away_gap_pp"] = model_gaps[:, 2]

    largest_gap_index = np.argmax(
        np.abs(model_gaps),
        axis=1,
    )

    output["largest_disagreement_outcome"] = np.array(
        CLASSES
    )[largest_gap_index]

    output["largest_disagreement_pp"] = np.max(
        np.abs(model_gaps),
        axis=1,
    )

    output["model_market_favourite_disagreement"] = (
        np.argmax(logistic_probabilities, axis=1)
        != np.argmax(market_probabilities, axis=1)
    )

    # Expected return using the supplied decimal bookmaker odds.
    # This is a model estimate, NOT proof of a profitable bet.
    decimal_odds = fixtures[ODDS_COLUMNS].to_numpy(
        dtype=float
    )

    expected_returns = (
        logistic_probabilities * decimal_odds - 1
    ) * 100

    output["expected_value_home_pct"] = expected_returns[:, 0]
    output["expected_value_draw_pct"] = expected_returns[:, 1]
    output["expected_value_away_pct"] = expected_returns[:, 2]

    output["best_model_expected_value_pct"] = np.max(
        expected_returns,
        axis=1,
    )


    # Market-only probabilities.
    output[[
        "market_home_probability",
        "market_draw_probability",
        "market_away_probability",
    ]] = market_probabilities

    # Raw model probabilities.
    output[[
        "raw_home_probability",
        "raw_draw_probability",
        "raw_away_probability",
    ]] = raw

    # Temperature-calibrated probabilities.
    output[[
        "temperature_home_probability",
        "temperature_draw_probability",
        "temperature_away_probability",
    ]] = temperature_probabilities

    # Logistic-calibrated probabilities.
    output[[
        "logistic_home_probability",
        "logistic_draw_probability",
        "logistic_away_probability",
    ]] = logistic_probabilities

    output["market_prediction"] = np.array(CLASSES)[
        np.argmax(market_probabilities, axis=1)
    ]

    output["raw_prediction"] = np.array(CLASSES)[
        np.argmax(raw, axis=1)
    ]

    output["temperature_prediction"] = np.array(CLASSES)[
        np.argmax(temperature_probabilities, axis=1)
    ]

    output["logistic_prediction"] = np.array(CLASSES)[
        np.argmax(logistic_probabilities, axis=1)
    ]

    output["final_prediction"] = apply_draw_threshold(
        logistic_probabilities,
        threshold,
    )

    output["prediction_confidence"] = (
        logistic_probabilities.max(axis=1)
    )

    output["draw_threshold"] = threshold

    return output


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="EPL match prediction engine"
    )

    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT_FILE),
        help="CSV containing upcoming fixtures and Bet365 odds",
    )

    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_FILE),
        help="Destination CSV for predictions",
    )

    args = parser.parse_args()

    print("=" * 65)
    print("EPL SOCCER PREDICTION ENGINE")
    print("=" * 65)

    if not MODEL_FILE.exists():
        raise FileNotFoundError(MODEL_FILE)

    print("\nLoading trained model bundle...")

    bundle = joblib.load(MODEL_FILE)

    required_keys = [
        "preprocessor",
        "model",
        "feature_columns",
        "class_order",
        "temperature",
        "logistic_calibrator",
        "draw_thresholds",
    ]

    missing_keys = [
        key for key in required_keys
        if key not in bundle
    ]

    if missing_keys:
        raise ValueError(
            f"Model bundle is incomplete: {missing_keys}"
        )

    if bundle["class_order"] != CLASSES:
        raise ValueError(
            f"Unexpected model class order: "
            f"{bundle['class_order']}"
        )

    history = load_history()

    fixtures = load_fixtures(args.input)

    X, market_probabilities = prepare_prediction_features(
        history,
        fixtures,
        bundle,
    )

    predictions = make_predictions(
        fixtures,
        X,
        market_probabilities,
        bundle,
    )

    output_path = Path(args.output)

    if not output_path.is_absolute():
        output_path = ROOT / output_path

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    predictions.to_csv(
        output_path,
        index=False,
    )

    print("\n" + "=" * 75)
    print("UPCOMING MATCH PREDICTIONS")
    print("=" * 75)

    display_columns = [
        "match_date",
        "home_team",
        "away_team",
        "market_home_probability",
        "market_draw_probability",
        "market_away_probability",
        "logistic_home_probability",
        "logistic_draw_probability",
        "logistic_away_probability",
        "final_prediction",
        "prediction_confidence",
        "largest_disagreement_outcome",
        "largest_disagreement_pp",
        "model_market_favourite_disagreement",
        "expected_value_home_pct",
        "expected_value_draw_pct",
        "expected_value_away_pct",
        "best_model_expected_value_pct",
    ]

    display = predictions[display_columns].copy()

    probability_columns = [
        col for col in display.columns
        if "probability" in col
    ]

    display[probability_columns] = (
        display[probability_columns] * 100
    ).round(1)

    display["prediction_confidence"] = (
        display["prediction_confidence"] * 100
    ).round(1)

    percentage_columns = [
        "largest_disagreement_pp",
        "expected_value_home_pct",
        "expected_value_draw_pct",
        "expected_value_away_pct",
        "best_model_expected_value_pct",
    ]

    display[percentage_columns] = (
        display[percentage_columns]
    ).round(1)

    print(display.to_string(index=False))

    print("\n" + "=" * 65)
    print("PREDICTION ENGINE COMPLETED")
    print("=" * 65)

    print(f"Fixtures predicted: {len(predictions)}")
    print(f"Output file: {output_path}")

    print(
        "\nNote: Predictions are estimates, not guaranteed outcomes."
    )


if __name__ == "__main__":
    main()
