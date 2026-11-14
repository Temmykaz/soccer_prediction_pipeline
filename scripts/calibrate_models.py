
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from scipy.optimize import minimize_scalar

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed" / "modeling"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = MODEL_DIR / "evaluation"

TARGET = "full_time_result"
LABELS = ["H", "D", "A"]
LABEL_TO_INT = {"H": 0, "D": 1, "A": 2}

CATEGORICAL_COLUMNS = ["home_team", "away_team"]

RANDOM_STATE = 42


def normalize_probabilities(probabilities):
    probabilities = np.asarray(probabilities, dtype=float)

    if probabilities.ndim != 2:
        raise ValueError("Probabilities must be a 2D array.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Probabilities contain invalid values.")

    probabilities = np.clip(probabilities, 1e-12, None)

    row_sums = probabilities.sum(axis=1, keepdims=True)

    if np.any(row_sums <= 0):
        raise ValueError("Probability row sums must be positive.")

    return probabilities / row_sums


def calculate_metrics(y_true, probabilities):
    probabilities = normalize_probabilities(probabilities)

    predictions = np.argmax(probabilities, axis=1)

    return {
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
                labels=[0, 1, 2],
                average="macro",
                zero_division=0,
            )
        ),
        "log_loss": float(
            log_loss(
                y_true,
                probabilities,
                labels=[0, 1, 2],
            )
        ),
        "draw_precision": float(
            np.sum((predictions == 1) & (y_true == 1))
            / max(np.sum(predictions == 1), 1)
        ),
        "draw_recall": float(
            np.sum((predictions == 1) & (y_true == 1))
            / max(np.sum(y_true == 1), 1)
        ),
        "predicted_draws": int(np.sum(predictions == 1)),
        "mean_home_probability": float(
            probabilities[:, 0].mean()
        ),
        "mean_draw_probability": float(
            probabilities[:, 1].mean()
        ),
        "mean_away_probability": float(
            probabilities[:, 2].mean()
        ),
    }


def temperature_scale(probabilities, temperature):
    probabilities = normalize_probabilities(probabilities)

    log_probabilities = np.log(probabilities)

    scaled = log_probabilities / temperature

    scaled -= scaled.max(axis=1, keepdims=True)

    exponentials = np.exp(scaled)

    return normalize_probabilities(exponentials)


def fit_temperature(probabilities, y_true):
    def objective(log_temperature):
        temperature = np.exp(log_temperature)

        scaled = temperature_scale(
            probabilities,
            temperature,
        )

        return log_loss(
            y_true,
            scaled,
            labels=[0, 1, 2],
        )

    result = minimize_scalar(
        objective,
        bounds=(np.log(0.1), np.log(10.0)),
        method="bounded",
    )

    if not result.success:
        raise RuntimeError("Temperature calibration failed.")

    return float(np.exp(result.x))


def fit_vector_calibrator(probabilities, y_true):
    probabilities = normalize_probabilities(probabilities)

    log_probabilities = np.log(
        np.clip(probabilities, 1e-12, 1.0)
    )

    calibrator = LogisticRegression(
        C=1.0,
        max_iter=2000,
        random_state=RANDOM_STATE,
    )

    calibrator.fit(log_probabilities, y_true)

    if list(calibrator.classes_) != [0, 1, 2]:
        raise ValueError(
            "Calibration data must contain all three outcomes."
        )

    return calibrator


def apply_vector_calibrator(calibrator, probabilities):
    probabilities = normalize_probabilities(probabilities)

    log_probabilities = np.log(
        np.clip(probabilities, 1e-12, 1.0)
    )

    return normalize_probabilities(
        calibrator.predict_proba(log_probabilities)
    )


def chronological_split(train):
    train = train.copy()

    train["match_date"] = pd.to_datetime(
        train["match_date"],
        errors="raise",
    )

    unique_dates = np.sort(
        train["match_date"].unique()
    )

    if len(unique_dates) < 10:
        raise ValueError("Not enough unique dates.")

    split_index = int(len(unique_dates) * 0.80)

    split_date = unique_dates[split_index]

    model_train = train[
        train["match_date"] < split_date
    ].copy()

    calibration = train[
        train["match_date"] >= split_date
    ].copy()

    if model_train.empty or calibration.empty:
        raise ValueError("Chronological split produced an empty set.")

    return model_train, calibration, pd.Timestamp(split_date)


def build_xgboost(feature_columns, numeric_columns):
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "teams",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_COLUMNS,
            ),
            (
                "numeric",
                "passthrough",
                numeric_columns,
            ),
        ]
    )

    model = XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        n_estimators=217,
        learning_rate=0.025,
        max_depth=3,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=5.0,
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    return preprocessor, model


def build_random_forest():
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "teams",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_COLUMNS,
            ),
            (
                "numeric",
                "passthrough",
                NUMERIC_COLUMNS,
            ),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=400,
                    min_samples_leaf=5,
                    class_weight="balanced_subsample",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def evaluate_calibration(
    model_name,
    calibration_probabilities,
    calibration_y,
    validation_probabilities,
    validation_y,
):
    temperature = fit_temperature(
        calibration_probabilities,
        calibration_y,
    )

    vector_calibrator = fit_vector_calibrator(
        calibration_probabilities,
        calibration_y,
    )

    calibrated = {
        "raw": normalize_probabilities(
            validation_probabilities
        ),
        "temperature": temperature_scale(
            validation_probabilities,
            temperature,
        ),
        "multiclass_logistic": apply_vector_calibrator(
            vector_calibrator,
            validation_probabilities,
        ),
    }

    results = {}

    print(f"\n{'=' * 65}")
    print(f"{model_name.upper()} CALIBRATION RESULTS")
    print("=" * 65)

    print(f"Learned temperature: {temperature:.5f}")

    for method, probabilities in calibrated.items():
        metrics = calculate_metrics(
            validation_y,
            probabilities,
        )

        results[method] = metrics

        print(f"\n{method.upper()}")
        print(f"Accuracy:          {metrics['accuracy']:.4f}")
        print(
            f"Balanced accuracy: "
            f"{metrics['balanced_accuracy']:.4f}"
        )
        print(f"Macro F1:          {metrics['macro_f1']:.4f}")
        print(f"Log loss:          {metrics['log_loss']:.4f}")
        print(
            f"Draw precision:    "
            f"{metrics['draw_precision']:.4f}"
        )
        print(
            f"Draw recall:       "
            f"{metrics['draw_recall']:.4f}"
        )
        print(
            f"Predicted draws:   "
            f"{metrics['predicted_draws']}"
        )
        print(
            f"Mean probabilities (H/D/A): "
            f"{metrics['mean_home_probability']:.4f} / "
            f"{metrics['mean_draw_probability']:.4f} / "
            f"{metrics['mean_away_probability']:.4f}"
        )

    return results, calibrated, {
        "temperature": temperature,
        "vector_calibrator": vector_calibrator,
    }


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading chronological modelling datasets...")

    train = pd.read_csv(DATA_DIR / "train.csv")
    validation = pd.read_csv(DATA_DIR / "validation.csv")

    if train.empty or validation.empty:
        raise ValueError("Training or validation data is empty.")

    model_train, calibration, split_date = chronological_split(
        train
    )

    model_train = model_train.reset_index(drop=True)
    calibration = calibration.reset_index(drop=True)

    validation = validation.copy()

    print(f"\nOriginal training matches: {len(train):,}")
    print(f"Model-fitting matches:     {len(model_train):,}")
    print(f"Calibration matches:       {len(calibration):,}")
    print(f"Validation matches:        {len(validation):,}")
    print(f"Calibration starts:        {split_date.date()}")

    feature_columns = [
        column
        for column in train.columns
        if column not in [TARGET, "match_date"]
    ]

    missing = [
        column
        for column in feature_columns + [TARGET]
        if column not in calibration.columns
        or column not in validation.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    numeric_columns = [
        column
        for column in feature_columns
        if column not in CATEGORICAL_COLUMNS
    ]

    global NUMERIC_COLUMNS
    NUMERIC_COLUMNS = numeric_columns

    X_fit = model_train[feature_columns]
    X_calibration = calibration[feature_columns]
    X_validation = validation[feature_columns]

    y_fit = model_train[TARGET].map(LABEL_TO_INT)
    y_calibration = calibration[TARGET].map(LABEL_TO_INT)
    y_validation = validation[TARGET].map(LABEL_TO_INT)

    for name, values in {
        "model training": y_fit,
        "calibration": y_calibration,
        "validation": y_validation,
    }.items():
        if values.isna().any():
            raise ValueError(
                f"Unexpected outcome labels in {name} data."
            )

        if set(values.unique()) != {0, 1, 2}:
            raise ValueError(
                f"{name} data must contain H, D and A."
            )

    y_fit = y_fit.to_numpy(dtype=int)
    y_calibration = y_calibration.to_numpy(dtype=int)
    y_validation = y_validation.to_numpy(dtype=int)

    all_results = {}
    all_prediction_outputs = []

    # -----------------------------------------------------
    # XGBOOST
    # -----------------------------------------------------

    print("\nPreparing XGBoost features...")

    xgb_preprocessor, xgb_model = build_xgboost(
        feature_columns,
        numeric_columns,
    )

    X_fit_xgb = xgb_preprocessor.fit_transform(X_fit)
    X_cal_xgb = xgb_preprocessor.transform(X_calibration)
    X_val_xgb = xgb_preprocessor.transform(X_validation)

    print("\nTraining fresh XGBoost model...")

    xgb_model.fit(X_fit_xgb, y_fit, verbose=False)

    xgb_calibration_probabilities = normalize_probabilities(
        xgb_model.predict_proba(X_cal_xgb)
    )

    xgb_validation_probabilities = normalize_probabilities(
        xgb_model.predict_proba(X_val_xgb)
    )

    xgb_results, xgb_calibrated, xgb_calibrators = (
        evaluate_calibration(
            "xgboost",
            xgb_calibration_probabilities,
            y_calibration,
            xgb_validation_probabilities,
            y_validation,
        )
    )

    all_results["xgboost"] = xgb_results

    joblib.dump(
        {
            "preprocessor": xgb_preprocessor,
            "model": xgb_model,
            "feature_columns": feature_columns,
            "labels": LABELS,
        },
        MODEL_DIR / "calibration_xgboost_base.joblib",
    )

    joblib.dump(
        xgb_calibrators,
        MODEL_DIR / "calibration_xgboost_calibrators.joblib",
    )

    # -----------------------------------------------------
    # ELO RANDOM FOREST
    # -----------------------------------------------------

    print("\nTraining fresh Elo Random Forest model...")

    rf_model = build_random_forest()

    rf_model.fit(X_fit, y_fit)

    rf_calibration_probabilities = normalize_probabilities(
        rf_model.predict_proba(X_calibration)
    )

    rf_validation_probabilities = normalize_probabilities(
        rf_model.predict_proba(X_validation)
    )

    rf_results, rf_calibrated, rf_calibrators = (
        evaluate_calibration(
            "elo_random_forest",
            rf_calibration_probabilities,
            y_calibration,
            rf_validation_probabilities,
            y_validation,
        )
    )

    all_results["elo_random_forest"] = rf_results

    joblib.dump(
        rf_model,
        MODEL_DIR / "calibration_elo_random_forest_base.joblib",
    )

    joblib.dump(
        rf_calibrators,
        MODEL_DIR / "calibration_elo_random_forest_calibrators.joblib",
    )

    # -----------------------------------------------------
    # SAVE VALIDATION PREDICTIONS
    # -----------------------------------------------------

    for model_name, methods in [
        ("xgboost", xgb_calibrated),
        ("elo_random_forest", rf_calibrated),
    ]:
        for method, probabilities in methods.items():
            output = validation[
                ["match_date", "home_team", "away_team", TARGET]
            ].copy()

            output["model"] = model_name
            output["calibration_method"] = method

            for index, label in enumerate(LABELS):
                output[f"probability_{label}"] = (
                    probabilities[:, index]
                )

            output["predicted_result"] = [
                LABELS[index]
                for index in np.argmax(probabilities, axis=1)
            ]

            all_prediction_outputs.append(output)

    predictions_output = pd.concat(
        all_prediction_outputs,
        ignore_index=True,
    )

    predictions_path = (
        OUTPUT_DIR / "calibrated_validation_predictions.csv"
    )

    predictions_output.to_csv(
        predictions_path,
        index=False,
    )

    metrics_path = (
        MODEL_DIR / "calibration_validation_metrics.json"
    )

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(all_results, file, indent=4)

    print("\n" + "=" * 65)
    print("CALIBRATION EXPERIMENT COMPLETED")
    print("=" * 65)

    print(f"Metrics: {metrics_path}")
    print(f"Predictions: {predictions_path}")
    print(f"Models and calibrators saved in: {MODEL_DIR}")


if __name__ == "__main__":
    main()
