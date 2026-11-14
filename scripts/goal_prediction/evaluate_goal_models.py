from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from scipy.stats import poisson


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "goal_prediction"

MODEL_DIR = ROOT / "models" / "goal_prediction"

EVALUATION_DIR = MODEL_DIR / "test_evaluation"

LEAGUES = [
    "epl",
    "laliga",
    "bundesliga",
    "serie_a",
    "ligue_1",
]

MODEL_NAMES = [
    "poisson_regression",
    "random_forest",
]

TARGETS = {
    "home": "full_time_home_goals",
    "away": "full_time_away_goals",
}

MAX_GOALS = 10


# ============================================================
# LOAD TEST DATA
# ============================================================

def load_test_data(league):

    league_dir = DATA_DIR / league

    test_file = league_dir / "goal_test.csv"
    train_file = league_dir / "goal_train.csv"
    metadata_file = league_dir / "metadata.json"

    for file_path in [
        test_file,
        train_file,
        metadata_file,
    ]:

        if not file_path.exists():

            raise FileNotFoundError(
                f"Required file not found: {file_path}"
            )

    test = pd.read_csv(test_file)

    # Training data is read ONLY to recover the original
    # numerical/categorical feature classification.
    # No fitting or training takes place here.
    train = pd.read_csv(train_file)

    with open(
        metadata_file,
        "r",
        encoding="utf-8",
    ) as file:

        metadata = json.load(file)

    return test, train, metadata


# ============================================================
# PREPARE TEST FEATURES
# ============================================================

def prepare_test_features(
    test,
    train,
    metadata,
):

    feature_columns = metadata["features"]

    required_columns = (
        feature_columns
        + [
            TARGETS["home"],
            TARGETS["away"],
            "match_date",
            "home_team",
            "away_team",
        ]
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in test.columns
    ]

    if missing_columns:

        raise ValueError(
            "Test dataset is missing columns: "
            f"{missing_columns}"
        )

    X_test = test[feature_columns].copy()

    # Match the original training-time feature classification.
    numerical_columns = [
        column
        for column in feature_columns
        if pd.api.types.is_numeric_dtype(
            train[column]
        )
    ]

    categorical_columns = [
        column
        for column in feature_columns
        if column not in numerical_columns
    ]

    # Clean numerical features.
    for column in numerical_columns:

        X_test[column] = pd.to_numeric(
            X_test[column],
            errors="coerce",
        )

        X_test[column] = X_test[column].replace(
            [np.inf, -np.inf],
            np.nan,
        )

    # Clean categorical features.
    for column in categorical_columns:

        X_test[column] = (
            X_test[column]
            .fillna("UNKNOWN")
            .astype(str)
        )

    return X_test


# ============================================================
# SCORELINE EVALUATION
# ============================================================

def calculate_scoreline_metrics(
    actual_home,
    actual_away,
    predicted_home,
    predicted_away,
):

    scoreline_losses = []

    exact_score_correct = 0

    for index in range(len(actual_home)):

        home_probabilities = poisson.pmf(
            np.arange(MAX_GOALS + 1),
            predicted_home[index],
        )

        away_probabilities = poisson.pmf(
            np.arange(MAX_GOALS + 1),
            predicted_away[index],
        )

        matrix = np.outer(
            home_probabilities,
            away_probabilities,
        )

        matrix_sum = matrix.sum()

        if matrix_sum <= 0:

            raise ValueError(
                "Invalid scoreline probability matrix."
            )

        matrix = matrix / matrix_sum

        actual_h = actual_home[index]

        actual_a = actual_away[index]

        if (
            actual_h <= MAX_GOALS
            and actual_a <= MAX_GOALS
        ):

            actual_probability = matrix[
                actual_h,
                actual_a,
            ]

        else:

            actual_probability = 1e-12

        scoreline_losses.append(
            -np.log(
                max(actual_probability, 1e-12)
            )
        )

        predicted_score = np.unravel_index(
            np.argmax(matrix),
            matrix.shape,
        )

        if (
            predicted_score[0] == actual_h
            and predicted_score[1] == actual_a
        ):

            exact_score_correct += 1

    return {
        "scoreline_log_loss": float(
            np.mean(scoreline_losses)
        ),

        "exact_score_accuracy": float(
            exact_score_correct / len(actual_home)
        ),
    }


# ============================================================
# EVALUATE ONE MODEL
# ============================================================

def evaluate_model(
    test,
    home_predictions,
    away_predictions,
):

    actual_home = test[
        TARGETS["home"]
    ].to_numpy(dtype=int)

    actual_away = test[
        TARGETS["away"]
    ].to_numpy(dtype=int)

    home_mae = np.mean(
        np.abs(
            actual_home - home_predictions
        )
    )

    away_mae = np.mean(
        np.abs(
            actual_away - away_predictions
        )
    )

    combined_mae = np.mean([
        home_mae,
        away_mae,
    ])

    scoreline_metrics = calculate_scoreline_metrics(
        actual_home,
        actual_away,
        home_predictions,
        away_predictions,
    )

    return {
        "home_goals_mae": float(home_mae),

        "away_goals_mae": float(away_mae),

        "combined_goals_mae": float(combined_mae),

        **scoreline_metrics,

        "test_matches": int(len(test)),
    }


# ============================================================
# EVALUATE ONE LEAGUE
# ============================================================

def evaluate_league(league):

    print("\n" + "=" * 70)

    print(
        f"TEST EVALUATION: {league.upper()}"
    )

    print("=" * 70)

    test, train, metadata = load_test_data(
        league
    )

    X_test = prepare_test_features(
        test,
        train,
        metadata,
    )

    print(
        f"Test matches: {len(test):,}"
    )

    print(
        f"Features: {len(metadata['features'])}"
    )

    output_dir = MODEL_DIR / league

    results = {}

    predictions = test[
        [
            "match_date",
            "home_team",
            "away_team",
            TARGETS["home"],
            TARGETS["away"],
        ]
    ].copy()

    # --------------------------------------------------------
    # LOAD AND EVALUATE BOTH MODEL FAMILIES
    # --------------------------------------------------------

    for model_name in MODEL_NAMES:

        print(
            f"\nEvaluating {model_name}..."
        )

        home_model_file = (
            output_dir
            / f"{model_name}_home.joblib"
        )

        away_model_file = (
            output_dir
            / f"{model_name}_away.joblib"
        )

        if not home_model_file.exists():

            raise FileNotFoundError(
                f"Missing model: {home_model_file}"
            )

        if not away_model_file.exists():

            raise FileNotFoundError(
                f"Missing model: {away_model_file}"
            )

        # Load existing models.
        # No fitting or retraining occurs.
        home_model = joblib.load(
            home_model_file
        )

        away_model = joblib.load(
            away_model_file
        )

        home_predictions = np.clip(
            home_model.predict(X_test),
            0.05,
            MAX_GOALS,
        )

        away_predictions = np.clip(
            away_model.predict(X_test),
            0.05,
            MAX_GOALS,
        )

        if (
            not np.isfinite(home_predictions).all()
            or not np.isfinite(away_predictions).all()
        ):

            raise ValueError(
                f"Non-finite predictions from {model_name} "
                f"in {league}."
            )

        metrics = evaluate_model(
            test,
            home_predictions,
            away_predictions,
        )

        results[model_name] = metrics

        predictions[
            f"{model_name}_predicted_home_goals"
        ] = home_predictions

        predictions[
            f"{model_name}_predicted_away_goals"
        ] = away_predictions

        print(
            f"Home goals MAE: "
            f"{metrics['home_goals_mae']:.4f}"
        )

        print(
            f"Away goals MAE: "
            f"{metrics['away_goals_mae']:.4f}"
        )

        print(
            f"Combined MAE: "
            f"{metrics['combined_goals_mae']:.4f}"
        )

        print(
            f"Scoreline log loss: "
            f"{metrics['scoreline_log_loss']:.4f}"
        )

        print(
            f"Exact-score accuracy: "
            f"{metrics['exact_score_accuracy']:.4f}"
        )

    # --------------------------------------------------------
    # SELECT BEST MODEL BY COMBINED MAE
    # --------------------------------------------------------

    best_model = min(
        results,
        key=lambda name: results[name][
            "combined_goals_mae"
        ],
    )

    results["selected_model"] = best_model

    print(
        f"\nSelected model by combined MAE: "
        f"{best_model}"
    )

    # --------------------------------------------------------
    # SAVE LEAGUE RESULTS
    # --------------------------------------------------------

    league_evaluation_dir = (
        EVALUATION_DIR / league
    )

    league_evaluation_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        league_evaluation_dir / "test_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
        )

    predictions.to_csv(
        league_evaluation_dir / "test_predictions.csv",
        index=False,
    )

    comparison = pd.DataFrame({
        name: results[name]
        for name in MODEL_NAMES
    }).T

    comparison.to_csv(
        league_evaluation_dir / "model_comparison.csv"
    )

    print(
        f"\nSaved test evaluation for {league}."
    )

    return results


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)

    print("FIVE-LEAGUE GOAL MODEL TEST EVALUATION")

    print("=" * 70)

    print(
        "\nIMPORTANT: Models will NOT be retrained."
    )

    print(
        "The untouched test datasets will only be evaluated."
    )

    EVALUATION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_results = {}

    for league in LEAGUES:

        all_results[league] = evaluate_league(
            league
        )

    # --------------------------------------------------------
    # SAVE COMBINED RESULTS
    # --------------------------------------------------------

    combined_file = (
        EVALUATION_DIR
        / "all_leagues_test_results.json"
    )

    with open(
        combined_file,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            all_results,
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # BUILD SUMMARY TABLE
    # --------------------------------------------------------

    summary_rows = []

    for league, results in all_results.items():

        for model_name in MODEL_NAMES:

            metrics = results[model_name]

            summary_rows.append({
                "league": league,
                "model": model_name,
                **metrics,
                "selected": (
                    model_name
                    == results["selected_model"]
                ),
            })

    summary = pd.DataFrame(
        summary_rows
    )

    summary.to_csv(
        EVALUATION_DIR
        / "five_league_test_comparison.csv",
        index=False,
    )

    # --------------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 70)

    print("FIVE-LEAGUE TEST EVALUATION COMPLETE")

    print("=" * 70)

    print("\nMODEL SELECTION SUMMARY")

    print("-" * 70)

    for league, results in all_results.items():

        best_model = results["selected_model"]

        best_metrics = results[best_model]

        print(
            f"{league.upper():15} "
            f"{best_model:22} "
            f"MAE: {best_metrics['combined_goals_mae']:.4f}"
        )

    print("\nCombined report:")

    print(combined_file)

    print(
        "\nAll test evaluation files saved successfully."
    )


if __name__ == "__main__":

    main()