
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
)
from sklearn.preprocessing import OneHotEncoder

from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parents[1]

FEATURES_FILE = ROOT / "data/processed/epl_features.csv"
TRAIN_FILE = ROOT / "data/processed/modeling/train.csv"
VALIDATION_FILE = ROOT / "data/processed/modeling/validation.csv"

OUTPUT_DIR = ROOT / "models"
EVALUATION_DIR = OUTPUT_DIR / "evaluation"

CLASSES = ["H", "D", "A"]
SKLEARN_CLASSES = ["A", "D", "H"]

KEYS = ["match_date", "home_team", "away_team"]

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


def get_target_column(data):
    for column in ["full_time_result", "actual_result"]:
        if column in data.columns:
            return column

    raise ValueError(
        "Could not find full_time_result or actual_result in modelling data."
    )


def get_predictor_columns(data):
    columns = []

    for column in data.columns:
        if column in [
            "home_team",
            "away_team",
            "match_month",
            "match_day_of_week",
            "home_team_elo",
            "away_team_elo",
            "elo_difference",
        ]:
            columns.append(column)

        elif column.startswith("home_team_last5_"):
            columns.append(column)

        elif column.startswith("away_team_last5_"):
            columns.append(column)

        elif column.startswith("home_team_home_last5_"):
            columns.append(column)

        elif column.startswith("away_team_away_last5_"):
            columns.append(column)

    if len(columns) != 39:
        raise ValueError(
            f"Expected 39 existing predictors, found {len(columns)}.\n"
            f"Detected predictors: {columns}"
        )

    return columns


def attach_market_probabilities(split, odds_data):
    data = split.copy()

    data["match_date"] = pd.to_datetime(
        data["match_date"]
    ).dt.normalize()

    market = odds_data[KEYS + ODDS_COLUMNS].copy()
    market["match_date"] = pd.to_datetime(
        market["match_date"]
    ).dt.normalize()

    if market.duplicated(KEYS).any():
        raise ValueError("Duplicate fixtures found in historical odds data.")

    data = data.merge(
        market,
        on=KEYS,
        how="left",
        validate="one_to_one",
    )

    odds = data[ODDS_COLUMNS].to_numpy(dtype=float)

    if not np.isfinite(odds).all():
        raise ValueError("Missing or invalid Bet365 odds found.")

    if (odds <= 1.0).any():
        raise ValueError("Bet365 decimal odds must all be greater than 1.")

    implied = 1.0 / odds
    probabilities = implied / implied.sum(axis=1, keepdims=True)

    data[MARKET_FEATURES] = probabilities

    return data


def encode_target(values):
    mapping = {"H": 0, "D": 1, "A": 2}

    unexpected = set(values) - set(mapping)

    if unexpected:
        raise ValueError(f"Unexpected outcome labels: {unexpected}")

    return np.array([mapping[value] for value in values], dtype=int)


def ordered_probabilities(model, X):
    raw = model.predict_proba(X)

    model_classes = list(model.classes_)

    order = [
        model_classes.index(class_number)
        for class_number in range(3)
    ]

    probabilities = raw[:, order]

    return probabilities / probabilities.sum(axis=1, keepdims=True)


def calculate_metrics(name, y_true, probabilities):
    predictions = np.array(CLASSES)[
        np.argmax(probabilities, axis=1)
    ]

    sklearn_probabilities = probabilities[:, [2, 1, 0]]

    actual_one_hot = np.eye(3)[
        [CLASSES.index(value) for value in y_true]
    ]

    return {
        "model": name,
        "matches": int(len(y_true)),
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, predictions)
        ),
        "macro_f1": float(
            f1_score(
                y_true,
                predictions,
                labels=CLASSES,
                average="macro",
            )
        ),
        "log_loss": float(
            log_loss(
                y_true,
                sklearn_probabilities,
                labels=SKLEARN_CLASSES,
            )
        ),
        "multiclass_brier": float(
            np.mean(
                np.sum(
                    (probabilities - actual_one_hot) ** 2,
                    axis=1,
                )
            )
        ),
        "draw_recall": float(
            np.sum(
                (y_true == "D") & (predictions == "D")
            ) / max(np.sum(y_true == "D"), 1)
        ),
        "predicted_draws": int(
            np.sum(predictions == "D")
        ),
        "mean_draw_probability": float(
            probabilities[:, 1].mean()
        ),
    }


def save_predictions(name, validation, probabilities):
    predictions = pd.DataFrame({
        "match_date": validation["match_date"].values,
        "home_team": validation["home_team"].values,
        "away_team": validation["away_team"].values,
        "actual_result": validation["_target"].values,
        f"{name}_home_probability": probabilities[:, 0],
        f"{name}_draw_probability": probabilities[:, 1],
        f"{name}_away_probability": probabilities[:, 2],
    })

    predictions.to_csv(
        EVALUATION_DIR / f"{name}_validation_predictions.csv",
        index=False,
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading modelling data and historical odds...")

    historical = pd.read_csv(FEATURES_FILE)
    train = pd.read_csv(TRAIN_FILE)
    validation = pd.read_csv(VALIDATION_FILE)

    target_column = get_target_column(train)

    if target_column not in validation.columns:
        raise ValueError(
            f"Validation data does not contain {target_column}."
        )

    predictors = get_predictor_columns(train)

    print(f"Training matches: {len(train):,}")
    print(f"Validation matches: {len(validation):,}")
    print(f"Existing predictors: {len(predictors)}")

    train = attach_market_probabilities(train, historical)
    validation = attach_market_probabilities(validation, historical)

    train["_target"] = train[target_column]
    validation["_target"] = validation[target_column]

    y_train = train["_target"].to_numpy()
    y_validation = validation["_target"].to_numpy()

    y_train_encoded = encode_target(y_train)
    y_validation_encoded = encode_target(y_validation)

    feature_columns = predictors + MARKET_FEATURES

    categorical_columns = ["home_team", "away_team"]

    numeric_columns = [
        column
        for column in feature_columns
        if column not in categorical_columns
    ]

    X_train = train[feature_columns]
    X_validation = validation[feature_columns]

    print(f"Total hybrid predictors: {len(feature_columns)}")
    print("Preparing categorical and numerical features...")

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "teams",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                categorical_columns,
            ),
            (
                "numeric",
                "passthrough",
                numeric_columns,
            ),
        ],
        remainder="drop",
        sparse_threshold=0,
    )

    X_train_transformed = preprocessor.fit_transform(X_train)
    X_validation_transformed = preprocessor.transform(X_validation)

    print("Calculating Bet365 market-only baseline...")

    market_probabilities = validation[
        MARKET_FEATURES
    ].to_numpy(dtype=float)

    results = [
        calculate_metrics(
            "Bet365_Market_Only",
            y_validation,
            market_probabilities,
        )
    ]

    print("\nTraining hybrid XGBoost...")

    xgb_model = XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        n_estimators=1500,
        learning_rate=0.025,
        max_depth=3,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=5,
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
        early_stopping_rounds=60,
    )

    xgb_model.fit(
        X_train_transformed,
        y_train_encoded,
        eval_set=[
            (X_validation_transformed, y_validation_encoded)
        ],
        verbose=False,
    )

    xgb_probabilities = ordered_probabilities(
        xgb_model,
        X_validation_transformed,
    )

    results.append(
        calculate_metrics(
            "Hybrid_XGBoost",
            y_validation,
            xgb_probabilities,
        )
    )

    print(f"XGBoost best iteration: {xgb_model.best_iteration}")

    print("\nTraining hybrid Random Forest...")

    rf_model = RandomForestClassifier(
        n_estimators=400,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )

    rf_model.fit(
        X_train_transformed,
        y_train_encoded,
    )

    rf_probabilities = ordered_probabilities(
        rf_model,
        X_validation_transformed,
    )

    results.append(
        calculate_metrics(
            "Hybrid_Random_Forest",
            y_validation,
            rf_probabilities,
        )
    )

    print("\nSaving models and predictions...")

    joblib.dump(
        {
            "preprocessor": preprocessor,
            "model": xgb_model,
            "feature_columns": feature_columns,
            "class_order": CLASSES,
        },
        OUTPUT_DIR / "market_hybrid_xgboost.joblib",
    )

    joblib.dump(
        {
            "preprocessor": preprocessor,
            "model": rf_model,
            "feature_columns": feature_columns,
            "class_order": CLASSES,
        },
        OUTPUT_DIR / "market_hybrid_random_forest.joblib",
    )

    save_predictions(
        "hybrid_xgboost",
        validation,
        xgb_probabilities,
    )

    save_predictions(
        "hybrid_random_forest",
        validation,
        rf_probabilities,
    )

    results_df = pd.DataFrame(results).sort_values(
        "log_loss",
        ascending=True,
    )

    results_df.to_csv(
        EVALUATION_DIR / "market_hybrid_comparison.csv",
        index=False,
    )

    with open(
        OUTPUT_DIR / "market_hybrid_validation_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(results, file, indent=4)

    print("\n" + "=" * 110)
    print("MARKET-ONLY VS HYBRID MODEL RESULTS")
    print("=" * 110)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nProbability checks:")

    for name, probabilities in [
        ("Bet365 market", market_probabilities),
        ("Hybrid XGBoost", xgb_probabilities),
        ("Hybrid Random Forest", rf_probabilities),
    ]:
        sums = probabilities.sum(axis=1)

        print(
            f"{name}: minimum={sums.min():.6f}, "
            f"maximum={sums.max():.6f}"
        )

    print("\nFiles saved:")
    print(OUTPUT_DIR / "market_hybrid_xgboost.joblib")
    print(OUTPUT_DIR / "market_hybrid_random_forest.joblib")
    print(EVALUATION_DIR / "market_hybrid_comparison.csv")


if __name__ == "__main__":
    main()
