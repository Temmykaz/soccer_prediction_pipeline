from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_poisson_deviance,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = (
    ROOT / "data" / "goal_prediction"
    / "xg_experiments" / "understat_historical"
)

METADATA_DIR = ROOT / "data" / "goal_prediction"

OUTPUT_DIR = (
    ROOT / "models" / "goal_prediction"
    / "xg_experiments" / "understat_historical"
)

LEAGUES = [
    "epl",
    "laliga",
    "bundesliga",
    "serie_a",
    "ligue_1",
]

VARIANTS = {
    "baseline": [],
    "team_xg": [
        "home_team_xg_for_last5",
        "home_team_xg_against_last5",
        "away_team_xg_for_last5",
        "away_team_xg_against_last5",
    ],
    "team_venue_xg": [
        "home_team_xg_for_last5",
        "home_team_xg_against_last5",
        "away_team_xg_for_last5",
        "away_team_xg_against_last5",
        "home_venue_xg_for_last5",
        "home_venue_xg_against_last5",
        "away_venue_xg_for_last5",
        "away_venue_xg_against_last5",
    ],
}

TARGETS = {
    "home": "full_time_home_goals",
    "away": "full_time_away_goals",
}

FIXTURE_COLUMNS = [
    "match_date",
    "home_team",
    "away_team",
    "full_time_home_goals",
    "full_time_away_goals",
]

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
# DATA LOADING AND VALIDATION
# ============================================================

def load_dataset(variant, league, split):

    path = DATA_DIR / variant / league / split

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    required = FIXTURE_COLUMNS

    missing = [
        column for column in required
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{path}: missing columns {missing}"
        )

    for target in TARGETS.values():
        df[target] = pd.to_numeric(
            df[target], errors="coerce"
        )

        if df[target].isna().any():
            raise ValueError(
                f"Invalid target values in {path}: {target}"
            )

        if (df[target] < 0).any():
            raise ValueError(
                f"Negative goal targets in {path}: {target}"
            )

    return df


def fixture_signature(df):

    result = df[FIXTURE_COLUMNS].copy()

    result["match_date"] = pd.to_datetime(
        result["match_date"], errors="coerce"
    ).dt.strftime("%Y-%m-%d")

    for column in ["home_team", "away_team"]:
        result[column] = (
            result[column].astype(str).str.strip().str.casefold()
        )

    return (
        result.sort_values(FIXTURE_COLUMNS)
        .reset_index(drop=True)
    )


def verify_identical_fixtures(datasets, league, split):

    reference = fixture_signature(
        datasets["baseline"]
    )

    for variant in ["team_xg", "team_venue_xg"]:

        candidate = fixture_signature(
            datasets[variant]
        )

        if not reference.equals(candidate):
            raise ValueError(
                f"Fixture mismatch: {league}/{split}: "
                f"baseline vs {variant}"
            )

    print(
        f"Fixture identity verified: "
        f"{league}/{split} ({len(reference):,})"
    )


def load_feature_columns(league, variant):

    metadata_path = (
        METADATA_DIR / league / "metadata.json"
    )

    if not metadata_path.exists():
        raise FileNotFoundError(metadata_path)

    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8-sig")
    )

    features = list(metadata["features"])

    features.extend(VARIANTS[variant])

    if len(features) != len(set(features)):
        raise ValueError(
            f"Duplicate features: {league}/{variant}"
        )

    return features


# ============================================================
# PREPROCESSING
# ============================================================

def prepare_features(train, validation, feature_columns):

    for label, df in [
        ("training", train),
        ("validation", validation),
    ]:

        missing = [
            column for column in feature_columns
            if column not in df.columns
        ]

        if missing:
            raise ValueError(
                f"{label} dataset missing features: {missing}"
            )

    X_train = train[feature_columns].copy()
    X_validation = validation[feature_columns].copy()

    numerical_columns = [
        column for column in feature_columns
        if pd.api.types.is_numeric_dtype(
            X_train[column]
        )
    ]

    categorical_columns = [
        column for column in feature_columns
        if column not in numerical_columns
    ]

    for column in numerical_columns:

        X_train[column] = pd.to_numeric(
            X_train[column], errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)

        X_validation[column] = pd.to_numeric(
            X_validation[column], errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)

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


def build_preprocessor(numerical_columns, categorical_columns):

    transformers = []

    if numerical_columns:

        numerical_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ])

        transformers.append((
            "numerical",
            numerical_pipeline,
            numerical_columns,
        ))

    if categorical_columns:

        categorical_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore"),
            ),
        ])

        transformers.append((
            "categorical",
            categorical_pipeline,
            categorical_columns,
        ))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


# ============================================================
# MODEL CONSTRUCTION
# ============================================================

def build_model(
    model_name,
    numerical_columns,
    categorical_columns,
):

    preprocessor = build_preprocessor(
        numerical_columns,
        categorical_columns,
    )

    if model_name == "poisson_regression":

        estimator = PoissonRegressor(
            **POISSON_PARAMETERS
        )

    elif model_name == "random_forest":

        estimator = RandomForestRegressor(
            **RANDOM_FOREST_PARAMETERS
        )

    else:
        raise ValueError(model_name)

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", estimator),
    ])


# ============================================================
# EVALUATION
# ============================================================

def evaluate_predictions(actual_home, actual_away,
                         predicted_home, predicted_away):

    actual_home = np.asarray(actual_home, dtype=float)
    actual_away = np.asarray(actual_away, dtype=float)

    predicted_home = np.clip(
        predicted_home, 0.05, MAX_GOALS
    )

    predicted_away = np.clip(
        predicted_away, 0.05, MAX_GOALS
    )

    actual_combined = np.concatenate([
        actual_home, actual_away
    ])

    predicted_combined = np.concatenate([
        predicted_home, predicted_away
    ])

    return {
        "home_goals_mae": float(
            mean_absolute_error(
                actual_home, predicted_home
            )
        ),
        "away_goals_mae": float(
            mean_absolute_error(
                actual_away, predicted_away
            )
        ),
        "combined_goals_mae": float(
            mean_absolute_error(
                actual_combined, predicted_combined
            )
        ),
        "home_goals_rmse": float(
            np.sqrt(mean_squared_error(
                actual_home, predicted_home
            ))
        ),
        "away_goals_rmse": float(
            np.sqrt(mean_squared_error(
                actual_away, predicted_away
            ))
        ),
        "combined_goals_rmse": float(
            np.sqrt(mean_squared_error(
                actual_combined, predicted_combined
            ))
        ),
        "home_poisson_deviance": float(
            mean_poisson_deviance(
                actual_home, predicted_home
            )
        ),
        "away_poisson_deviance": float(
            mean_poisson_deviance(
                actual_away, predicted_away
            )
        ),
        "combined_poisson_deviance": float(
            mean_poisson_deviance(
                actual_combined, predicted_combined
            )
        ),
        "matches": int(len(actual_home)),
    }


def fit_pair_and_predict(
    model_name,
    train,
    evaluation,
    feature_columns,
):

    (
        X_train,
        X_evaluation,
        numerical_columns,
        categorical_columns,
    ) = prepare_features(
        train,
        evaluation,
        feature_columns,
    )

    home_model = build_model(
        model_name,
        numerical_columns,
        categorical_columns,
    )

    away_model = build_model(
        model_name,
        numerical_columns,
        categorical_columns,
    )

    home_model.fit(
        X_train,
        train[TARGETS["home"]].astype(float),
    )

    away_model.fit(
        X_train,
        train[TARGETS["away"]].astype(float),
    )

    predicted_home = np.clip(
        home_model.predict(X_evaluation),
        0.05,
        MAX_GOALS,
    )

    predicted_away = np.clip(
        away_model.predict(X_evaluation),
        0.05,
        MAX_GOALS,
    )

    return (
        home_model,
        away_model,
        predicted_home,
        predicted_away,
    )


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    print("=" * 90)
    print("HISTORICAL UNDERSTAT XG MODEL EXPERIMENT")
    print("=" * 90)

    print("Variants:", list(VARIANTS))
    print("Leagues:", LEAGUES)
    print("Models: Poisson Regression and Random Forest")
    print("Model selection: validation combined-goals MAE")
    print("Final evaluation: untouched test split")

    validation_results = []
    test_results = []

    for league in LEAGUES:

        print("\n" + "=" * 90)
        print("LEAGUE:", league.upper())
        print("=" * 90)

        league_validation_results = []

        for variant in VARIANTS:

            print("\n" + "-" * 75)
            print("VARIANT:", variant)
            print("-" * 75)

            train = load_dataset(
                variant, league, "goal_train.csv"
            )

            validation = load_dataset(
                variant, league, "goal_validation.csv"
            )

            test = load_dataset(
                variant, league, "goal_test.csv"
            )

            verify_identical_fixtures(
                {
                    "baseline": load_dataset(
                        "baseline", league, "goal_train.csv"
                    ),
                    "team_xg": load_dataset(
                        "team_xg", league, "goal_train.csv"
                    ),
                    "team_venue_xg": load_dataset(
                        "team_venue_xg", league, "goal_train.csv"
                    ),
                },
                league,
                "goal_train.csv",
            )

            feature_columns = load_feature_columns(
                league, variant
            )

            print("Training fixtures:", len(train))
            print("Validation fixtures:", len(validation))
            print("Test fixtures:", len(test))
            print("Feature count:", len(feature_columns))

            for model_name in [
                "poisson_regression",
                "random_forest",
            ]:

                print("\nFitting:", model_name)

                (
                    _,
                    _,
                    predicted_home,
                    predicted_away,
                ) = fit_pair_and_predict(
                    model_name,
                    train,
                    validation,
                    feature_columns,
                )

                metrics = evaluate_predictions(
                    validation[TARGETS["home"]],
                    validation[TARGETS["away"]],
                    predicted_home,
                    predicted_away,
                )

                record = {
                    "league": league,
                    "variant": variant,
                    "model": model_name,
                    "split": "validation",
                    "feature_count": len(feature_columns),
                    **metrics,
                }

                validation_results.append(record)
                league_validation_results.append(record)

                print(
                    "Validation combined MAE:",
                    round(metrics["combined_goals_mae"], 5),
                )

                print(
                    "Validation combined RMSE:",
                    round(metrics["combined_goals_rmse"], 5),
                )

        # ----------------------------------------------------
        # SELECT MODEL USING VALIDATION ONLY
        # ----------------------------------------------------

        for variant in VARIANTS:

            candidates = [
                row for row in league_validation_results
                if row["variant"] == variant
            ]

            selected = min(
                candidates,
                key=lambda row: row["combined_goals_mae"],
            )

            selected_model = selected["model"]

            print("\n" + "=" * 75)
            print(
                f"SELECTED: {league} / {variant} / "
                f"{selected_model}"
            )
            print(
                "Validation MAE:",
                round(selected["combined_goals_mae"], 5),
            )
            print("=" * 75)

            # ------------------------------------------------
            # FINAL REFIT: TRAIN + VALIDATION
            # ------------------------------------------------

            train = load_dataset(
                variant, league, "goal_train.csv"
            )

            validation = load_dataset(
                variant, league, "goal_validation.csv"
            )

            test = load_dataset(
                variant, league, "goal_test.csv"
            )

            feature_columns = load_feature_columns(
                league, variant
            )

            combined_train = pd.concat(
                [train, validation],
                ignore_index=True,
            )

            (
                home_model,
                away_model,
                predicted_home,
                predicted_away,
            ) = fit_pair_and_predict(
                selected_model,
                combined_train,
                test,
                feature_columns,
            )

            test_metrics = evaluate_predictions(
                test[TARGETS["home"]],
                test[TARGETS["away"]],
                predicted_home,
                predicted_away,
            )

            test_record = {
                "league": league,
                "variant": variant,
                "selected_model": selected_model,
                "selection_metric": "validation_combined_goals_mae",
                "validation_combined_goals_mae": selected[
                    "combined_goals_mae"
                ],
                "split": "test",
                "feature_count": len(feature_columns),
                **test_metrics,
            }

            test_results.append(test_record)

            # ------------------------------------------------
            # SAVE EXPERIMENTAL MODELS
            # ------------------------------------------------

            output_dir = (
                OUTPUT_DIR / variant / league
            )

            output_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            joblib.dump(
                home_model,
                output_dir / f"{selected_model}_home.joblib",
            )

            joblib.dump(
                away_model,
                output_dir / f"{selected_model}_away.joblib",
            )

            metadata = {
                "league": league,
                "variant": variant,
                "selected_model": selected_model,
                "selection_metric": "validation_combined_goals_mae",
                "features": feature_columns,
                "feature_count": len(feature_columns),
                "training_matches": len(combined_train),
                "test_matches": len(test),
                "targets": TARGETS,
                "random_state": RANDOM_STATE,
                "test_used_for_model_selection": False,
            }

            (output_dir / "experiment_metadata.json").write_text(
                json.dumps(metadata, indent=4),
                encoding="utf-8",
            )

            predictions = test[FIXTURE_COLUMNS].copy()

            predictions["predicted_home_goals"] = predicted_home
            predictions["predicted_away_goals"] = predicted_away

            predictions.to_csv(
                output_dir / "test_predictions.csv",
                index=False,
            )

            (output_dir / "test_metrics.json").write_text(
                json.dumps(test_record, indent=4),
                encoding="utf-8",
            )

            print(
                f"\nTEST RESULTS: {league} / {variant}"
            )
            print("Selected model:", selected_model)
            print(
                "Home MAE:",
                round(test_metrics["home_goals_mae"], 5),
            )
            print(
                "Away MAE:",
                round(test_metrics["away_goals_mae"], 5),
            )
            print(
                "Combined MAE:",
                round(test_metrics["combined_goals_mae"], 5),
            )
            print(
                "Combined RMSE:",
                round(test_metrics["combined_goals_rmse"], 5),
            )
            print(
                "Combined Poisson deviance:",
                round(test_metrics["combined_poisson_deviance"], 5),
            )

    # ========================================================
    # SAVE GLOBAL REPORTS
    # ========================================================

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    validation_df = pd.DataFrame(validation_results)
    test_df = pd.DataFrame(test_results)

    validation_df.to_csv(
        OUTPUT_DIR / "all_validation_results.csv",
        index=False,
    )

    test_df.to_csv(
        OUTPUT_DIR / "all_test_results.csv",
        index=False,
    )

    summary = {
        "experiment": "historical_understat_xg",
        "leagues": LEAGUES,
        "variants": list(VARIANTS),
        "models": [
            "poisson_regression",
            "random_forest",
        ],
        "validation_model_selection": (
            "minimum combined goals MAE"
        ),
        "test_used_for_model_selection": False,
        "validation_runs": len(validation_df),
        "final_test_runs": len(test_df),
        "results_directory": str(OUTPUT_DIR),
    }

    (OUTPUT_DIR / "experiment_summary.json").write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8",
    )

    print("\n" + "=" * 90)
    print("EXPERIMENT COMPLETE")
    print("=" * 90)

    print("\nVALIDATION RESULTS")
    print(
        validation_df[
            [
                "league",
                "variant",
                "model",
                "combined_goals_mae",
            ]
        ].to_string(index=False)
    )

    print("\nFINAL TEST RESULTS")
    print(
        test_df[
            [
                "league",
                "variant",
                "selected_model",
                "combined_goals_mae",
                "combined_goals_rmse",
            ]
        ].to_string(index=False)
    )

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nProduction datasets were not modified.")
    print("Production models were not modified.")
    print("Production inference files were not modified.")


if __name__ == "__main__":
    main()
