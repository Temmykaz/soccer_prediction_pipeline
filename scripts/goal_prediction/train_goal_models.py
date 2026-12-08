from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from scipy.stats import poisson

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "goal_prediction"
MODEL_DIR = ROOT / "models" / "goal_prediction"

LEAGUES = [
    "epl",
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

TARGETS = {
    "home": "full_time_home_goals",
    "away": "full_time_away_goals",
}

RANDOM_STATE = 42

MAX_GOALS = 10

RANDOM_FOREST_PARAMETERS = {
    "n_estimators": 300,
    "max_depth": 15,
    "min_samples_leaf": 5,
    "max_features": 0.8,
    "n_jobs": -1,
    "random_state": RANDOM_STATE,
}

POISSON_PARAMETERS = {
    "alpha": 0.5,
    "max_iter": 1000,
}


# ============================================================
# DATA LOADING
# ============================================================

def load_league_data(league):

    league_dir = DATA_DIR / league

    train_file = league_dir / "goal_train.csv"
    validation_file = league_dir / "goal_validation.csv"
    metadata_file = league_dir / "metadata.json"

    for file_path in [
        train_file,
        validation_file,
        metadata_file,
    ]:

        if not file_path.exists():

            raise FileNotFoundError(
                f"Required file not found: {file_path}"
            )

    train = pd.read_csv(train_file)

    validation = pd.read_csv(validation_file)

    with open(
        metadata_file,
        "r",
        encoding="utf-8",
    ) as file:

        metadata = json.load(file)

    return train, validation, metadata


# ============================================================
# FEATURE PREPARATION
# ============================================================

def prepare_features(train, validation, metadata):

    feature_columns = metadata["features"]

    missing_train = [
        column
        for column in feature_columns
        if column not in train.columns
    ]

    missing_validation = [
        column
        for column in feature_columns
        if column not in validation.columns
    ]

    if missing_train or missing_validation:

        raise ValueError(
            "Feature schema mismatch.\n"
            f"Training missing: {missing_train}\n"
            f"Validation missing: {missing_validation}"
        )

    X_train = train[feature_columns].copy()

    X_validation = validation[feature_columns].copy()

    # Detect numerical features by their actual data types.
    numerical_columns = [
        column
        for column in feature_columns
        if pd.api.types.is_numeric_dtype(
            X_train[column]
        )
    ]

    # All remaining features are categorical.
    categorical_columns = [
        column
        for column in feature_columns
        if column not in numerical_columns
    ]

    # Clean numerical features.
    for column in numerical_columns:

        X_train[column] = pd.to_numeric(
            X_train[column],
            errors="coerce",
        )

        X_validation[column] = pd.to_numeric(
            X_validation[column],
            errors="coerce",
        )

        X_train[column] = X_train[column].replace(
            [np.inf, -np.inf],
            np.nan,
        )

        X_validation[column] = X_validation[column].replace(
            [np.inf, -np.inf],
            np.nan,
        )

    # Clean categorical features.
    for column in categorical_columns:

        X_train[column] = (
            X_train[column]
            .fillna("UNKNOWN")
            .astype(str)
        )

        X_validation[column] = (
            X_validation[column]
            .fillna("UNKNOWN")
            .astype(str)
        )

    return (
        X_train,
        X_validation,
        numerical_columns,
        categorical_columns,
    )

# ============================================================
# PREPROCESSING
# ============================================================


def build_preprocessor(
    numerical_columns,
    categorical_columns,
):

    numerical_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(
            strategy="median",
        ),
    ),
    (
        "scaler",
        StandardScaler(),
    ),
])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent",
            ),
        ),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore",
            ),
        ),
    ])

    transformers = []

    if numerical_columns:

        transformers.append(
            (
                "numerical",
                numerical_pipeline,
                numerical_columns,
            )
        )

    if categorical_columns:

        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_columns,
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


# ============================================================
# MODEL CONSTRUCTION
# ============================================================

def build_models(
    numerical_columns,
    categorical_columns,
):

    models = {}

    models["poisson_regression"] = Pipeline([
        (
            "preprocessor",
            build_preprocessor(
                numerical_columns,
                categorical_columns,
            ),
        ),
        (
            "model",
            PoissonRegressor(
                **POISSON_PARAMETERS,
            ),
        ),
    ])

    models["random_forest"] = Pipeline([
        (
            "preprocessor",
            build_preprocessor(
                numerical_columns,
                categorical_columns,
            ),
        ),
        (
            "model",
            RandomForestRegressor(
                **RANDOM_FOREST_PARAMETERS,
            ),
        ),
    ])

    return models


# ============================================================
# SCORELINE PROBABILITIES
# ============================================================

def calculate_scoreline_metrics(
    actual_home,
    actual_away,
    predicted_home,
    predicted_away,
):

    actual_home = np.asarray(actual_home, dtype=int)

    actual_away = np.asarray(actual_away, dtype=int)

    predicted_home = np.clip(
        predicted_home,
        0.05,
        MAX_GOALS,
    )

    predicted_away = np.clip(
        predicted_away,
        0.05,
        MAX_GOALS,
    )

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
# MODEL EVALUATION
# ============================================================

def evaluate_model(
    validation,
    home_predictions,
    away_predictions,
):

    actual_home = validation[
        TARGETS["home"]
    ].to_numpy()

    actual_away = validation[
        TARGETS["away"]
    ].to_numpy()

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

    exact_score = calculate_scoreline_metrics(
        actual_home,
        actual_away,
        home_predictions,
        away_predictions,
    )

    return {
        "home_goals_mae": float(home_mae),

        "away_goals_mae": float(away_mae),

        "combined_goals_mae": float(combined_mae),

        **exact_score,

        "validation_matches": int(
            len(validation)
        ),
    }


# ============================================================
# TRAIN ONE LEAGUE
# ============================================================

def train_league(league):

    print("\n" + "=" * 70)

    print(
        f"TRAINING {league.upper()} GOAL MODELS"
    )

    print("=" * 70)

    train, validation, metadata = load_league_data(
        league
    )

    (
        X_train,
        X_validation,
        numerical_columns,
        categorical_columns,
    ) = prepare_features(
        train,
        validation,
        metadata,
    )

    print(
        f"Training matches: {len(train):,}"
    )

    print(
        f"Validation matches: {len(validation):,}"
    )

    print(
        f"Numerical features: {len(numerical_columns)}"
    )

    print(
        f"Categorical features: {len(categorical_columns)}"
    )

    output_dir = MODEL_DIR / league

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = {}

    predictions = validation[
        [
            "match_date",
            "home_team",
            "away_team",
            TARGETS["home"],
            TARGETS["away"],
        ]
    ].copy()

    for model_name in [
        "poisson_regression",
        "random_forest",
    ]:

        print(
            f"\nTraining {model_name}..."
        )

        home_model = None
        away_model = None

        try:

            models = build_models(
                numerical_columns,
                categorical_columns,
            )

            home_model = models[model_name]

            away_model = build_models(
                numerical_columns,
                categorical_columns,
            )[model_name]

            home_model.fit(
                X_train,
                train[TARGETS["home"]],
            )

            away_model.fit(
                X_train,
                train[TARGETS["away"]],
            )

            home_predictions = np.clip(
                home_model.predict(X_validation),
                0.05,
                MAX_GOALS,
            )

            away_predictions = np.clip(
                away_model.predict(X_validation),
                0.05,
                MAX_GOALS,
            )

            metrics = evaluate_model(
                validation,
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

            joblib.dump(
                home_model,
                output_dir / f"{model_name}_home.joblib",
            )

            joblib.dump(
                away_model,
                output_dir / f"{model_name}_away.joblib",
            )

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

        except Exception:

            print(
                f"\nERROR training {model_name} "
                f"for {league}."
            )

            raise

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    metrics_file = (
        output_dir / "validation_metrics.json"
    )

    with open(
        metrics_file,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            results,
            file,
            indent=4,
        )

    predictions.to_csv(
        output_dir / "validation_predictions.csv",
        index=False,
    )

    comparison = pd.DataFrame(
        results
    ).T

    comparison.to_csv(
        output_dir / "model_comparison.csv"
    )

    print(
        f"\nSaved models and evaluation for {league}."
    )

    return results


# ============================================================
# MAIN
# ============================================================

def main():

    warnings.filterwarnings(
        "ignore",
        category=FutureWarning,
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_results = {}

    print("=" * 70)

    print(
        "FIVE-LEAGUE GOAL MODEL TRAINING"
    )

    print("=" * 70)

    for league in LEAGUES:

        all_results[league] = train_league(
            league
        )

    comparison_file = (
        MODEL_DIR / "all_leagues_validation_results.json"
    )

    with open(
        comparison_file,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            all_results,
            file,
            indent=4,
        )

    print("\n" + "=" * 70)

    print(
        "ALL FIVE LEAGUES TRAINED SUCCESSFULLY"
    )

    print("=" * 70)

    print(
        f"\nModel directory: {MODEL_DIR}"
    )


if __name__ == "__main__":

    main()
