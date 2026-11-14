
import json
from pathlib import Path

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
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parents[1]

FEATURES_FILE = ROOT / "data/processed/epl_features.csv"
TRAIN_FILE = ROOT / "data/processed/modeling/train.csv"
VALIDATION_FILE = ROOT / "data/processed/modeling/validation.csv"

OUTPUT_DIR = ROOT / "models"
EVALUATION_DIR = OUTPUT_DIR / "evaluation"

CLASSES = ["H", "D", "A"]
CLASS_TO_NUMBER = {"H": 0, "D": 1, "A": 2}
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

RANDOM_STATE = 42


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
            f"Expected 39 existing predictors, found {len(columns)}."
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
        raise ValueError("Duplicate fixtures found in historical odds.")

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
        raise ValueError("Decimal odds must be greater than 1.")

    implied = 1.0 / odds
    probabilities = implied / implied.sum(axis=1, keepdims=True)

    data[MARKET_FEATURES] = probabilities

    return data


def encode_target(values):
    unexpected = set(values) - set(CLASS_TO_NUMBER)

    if unexpected:
        raise ValueError(f"Unexpected result labels: {unexpected}")

    return np.array(
        [CLASS_TO_NUMBER[value] for value in values],
        dtype=int,
    )


def align_probabilities(model, X):
    raw = model.predict_proba(X)

    order = [
        list(model.classes_).index(number)
        for number in range(3)
    ]

    probabilities = raw[:, order]

    return probabilities / probabilities.sum(
        axis=1, keepdims=True
    )


def softmax(values):
    values = values - np.max(values, axis=1, keepdims=True)
    exponentials = np.exp(values)

    return exponentials / exponentials.sum(
        axis=1, keepdims=True
    )


def temperature_scale(probabilities, temperature):
    logits = np.log(np.clip(probabilities, 1e-8, 1.0))

    return softmax(logits / temperature)


def fit_temperature(probabilities, y_true):
    def objective(temperature):
        calibrated = temperature_scale(
            probabilities,
            temperature,
        )

        return log_loss(
    y_true,
    calibrated,
    labels=[0, 1, 2],
)

    result = minimize_scalar(
        objective,
        bounds=(0.25, 4.0),
        method="bounded",
    )

    if not result.success:
        raise RuntimeError("Temperature calibration failed.")

    return float(result.x)


def fit_logistic_calibrator(probabilities, y_true):
    log_probabilities = np.log(
        np.clip(probabilities, 1e-8, 1.0)
    )

    calibrator = LogisticRegression(
        C=1.0,
        max_iter=2000,
        random_state=RANDOM_STATE,
    )

    calibrator.fit(log_probabilities, y_true)

    return calibrator


def apply_logistic_calibrator(calibrator, probabilities):
    log_probabilities = np.log(
        np.clip(probabilities, 1e-8, 1.0)
    )

    raw = calibrator.predict_proba(log_probabilities)

    order = [
        list(calibrator.classes_).index(number)
        for number in range(3)
    ]

    calibrated = raw[:, order]

    return calibrated / calibrated.sum(
        axis=1, keepdims=True
    )


def apply_draw_threshold(probabilities, threshold):
    predictions = np.argmax(probabilities, axis=1)

    draw_mask = probabilities[:, 1] >= threshold
    predictions[draw_mask] = 1

    # If a draw does not meet the threshold, choose between H and A.
    non_draw_mask = ~draw_mask

    home_is_more_likely = (
        probabilities[:, 0] >= probabilities[:, 2]
    )

    predictions[non_draw_mask] = np.where(
        home_is_more_likely[non_draw_mask],
        0,
        2,
    )

    return predictions


def select_draw_threshold(probabilities, y_true):
    best_threshold = None
    best_score = -1.0

    for threshold in np.arange(0.10, 0.501, 0.005):
        predictions = apply_draw_threshold(
            probabilities,
            float(threshold),
        )

        score = f1_score(
            y_true,
            predictions,
            labels=[0, 1, 2],
            average="macro",
            zero_division=0,
        )

        if score > best_score:
            best_score = score
            best_threshold = float(threshold)

    return best_threshold, float(best_score)


def calculate_metrics(
    name,
    y_true,
    probabilities,
    predictions=None,
):
    if predictions is None:
        predictions = np.argmax(probabilities, axis=1)

    actual_labels = np.array(y_true, dtype=int)
    predicted_labels = np.array(predictions, dtype=int)

    sklearn_probabilities = probabilities[:, [2, 1, 0]]

    actual_one_hot = np.eye(3)[actual_labels]

    return {
        "model": name,
        "matches": int(len(actual_labels)),
        "accuracy": float(
            accuracy_score(actual_labels, predicted_labels)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                actual_labels,
                predicted_labels,
            )
        ),
        "macro_f1": float(
            f1_score(
                actual_labels,
                predicted_labels,
                labels=[0, 1, 2],
                average="macro",
                zero_division=0,
            )
        ),
        "log_loss": float(
            log_loss(
                actual_labels,
                sklearn_probabilities,
                labels=[2, 1, 0],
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
        "draw_precision": float(
            np.sum(
                (actual_labels == 1) & (predicted_labels == 1)
            ) / max(np.sum(predicted_labels == 1), 1)
        ),
        "draw_recall": float(
            np.sum(
                (actual_labels == 1) & (predicted_labels == 1)
            ) / max(np.sum(actual_labels == 1), 1)
        ),
        "predicted_draws": int(
            np.sum(predicted_labels == 1)
        ),
        "mean_draw_probability": float(
            probabilities[:, 1].mean()
        ),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading historical matches and Bet365 odds...")

    historical = pd.read_csv(FEATURES_FILE)
    train = pd.read_csv(TRAIN_FILE)
    validation = pd.read_csv(VALIDATION_FILE)

    if "full_time_result" not in train.columns:
        raise ValueError("Training data lacks full_time_result.")

    if "full_time_result" not in validation.columns:
        raise ValueError("Validation data lacks full_time_result.")

    train["match_date"] = pd.to_datetime(
        train["match_date"]
    ).dt.normalize()

    validation["match_date"] = pd.to_datetime(
        validation["match_date"]
    ).dt.normalize()

    train = train.sort_values(
        ["match_date", "home_team", "away_team"]
    ).reset_index(drop=True)

    validation = validation.sort_values(
        ["match_date", "home_team", "away_team"]
    ).reset_index(drop=True)

    predictors = get_predictor_columns(train)

    train = attach_market_probabilities(train, historical)
    validation = attach_market_probabilities(
        validation, historical
    )

    # Chronological split: early 80% fits the base model;
    # later 20% is reserved for calibration and threshold selection.
    unique_dates = np.sort(train["match_date"].unique())

    split_index = int(len(unique_dates) * 0.80)

    if split_index <= 0 or split_index >= len(unique_dates):
        raise ValueError("Unable to create chronological calibration split.")

    calibration_start = unique_dates[split_index]

    fit_data = train[
        train["match_date"] < calibration_start
    ].copy()

    calibration_data = train[
        train["match_date"] >= calibration_start
    ].copy()

    if fit_data.empty or calibration_data.empty:
        raise ValueError("Model-fitting or calibration split is empty.")

    print("\nCHRONOLOGICAL TRAINING SPLIT")
    print("-" * 65)
    print(
        f"Model-fitting matches: {len(fit_data):,} "
        f"({fit_data['match_date'].min().date()} to "
        f"{fit_data['match_date'].max().date()})"
    )
    print(
        f"Calibration matches:   {len(calibration_data):,} "
        f"({calibration_data['match_date'].min().date()} to "
        f"{calibration_data['match_date'].max().date()})"
    )
    print(
        f"Validation matches:    {len(validation):,} "
        f"({validation['match_date'].min().date()} to "
        f"{validation['match_date'].max().date()})"
    )

    feature_columns = predictors + MARKET_FEATURES

    categorical_columns = ["home_team", "away_team"]

    numeric_columns = [
        column
        for column in feature_columns
        if column not in categorical_columns
    ]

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
            ("numeric", "passthrough", numeric_columns),
        ],
        remainder="drop",
        sparse_threshold=0,
    )

    print("\nPreparing model-fitting features...")

    X_fit = preprocessor.fit_transform(
        fit_data[feature_columns]
    )

    X_calibration = preprocessor.transform(
        calibration_data[feature_columns]
    )

    X_validation = preprocessor.transform(
        validation[feature_columns]
    )

    y_fit = encode_target(
        fit_data["full_time_result"].to_numpy()
    )

    y_calibration = encode_target(
        calibration_data["full_time_result"].to_numpy()
    )

    y_validation = encode_target(
        validation["full_time_result"].to_numpy()
    )

    print("\nTraining chronological Hybrid Random Forest...")

    model = RandomForestClassifier(
        n_estimators=400,
        min_samples_leaf=5,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model.fit(X_fit, y_fit)

    calibration_raw = align_probabilities(
        model, X_calibration
    )

    validation_raw = align_probabilities(
        model, X_validation
    )

    print("\nFitting temperature calibration...")

    temperature = fit_temperature(
        calibration_raw,
        y_calibration,
    )

    validation_temperature = temperature_scale(
        validation_raw,
        temperature,
    )

    print(f"Selected temperature: {temperature:.4f}")

    print("\nFitting multiclass logistic calibration...")

    logistic_calibrator = fit_logistic_calibrator(
        calibration_raw,
        y_calibration,
    )

    validation_logistic = apply_logistic_calibrator(
        logistic_calibrator,
        validation_raw,
    )

    print("\nSelecting draw thresholds using calibration data...")

    threshold_results = {}

    for name, calibration_probabilities in [
        ("raw", calibration_raw),
        ("temperature", temperature_scale(
            calibration_raw, temperature
        )),
        ("multiclass_logistic", apply_logistic_calibrator(
            logistic_calibrator, calibration_raw
        )),
    ]:
        threshold, calibration_macro_f1 = select_draw_threshold(
            calibration_probabilities,
            y_calibration,
        )

        threshold_results[name] = {
            "threshold": threshold,
            "calibration_macro_f1": calibration_macro_f1,
        }

        print(
            f"{name}: threshold={threshold:.3f}, "
            f"calibration macro F1={calibration_macro_f1:.4f}"
        )

    print("\nEvaluating untouched validation data...")

    market_probabilities = validation[
        MARKET_FEATURES
    ].to_numpy(dtype=float)

    results = []

    results.append(
        calculate_metrics(
            "Bet365_Market_Only",
            y_validation,
            market_probabilities,
        )
    )

    probability_sets = {
        "raw": validation_raw,
        "temperature": validation_temperature,
        "multiclass_logistic": validation_logistic,
    }

    for name, probabilities in probability_sets.items():
        results.append(
            calculate_metrics(
                f"Hybrid_RF_{name}",
                y_validation,
                probabilities,
            )
        )

        threshold = threshold_results[name]["threshold"]

        threshold_predictions = apply_draw_threshold(
            probabilities,
            threshold,
        )

        results.append(
            calculate_metrics(
                f"Hybrid_RF_{name}_draw_threshold",
                y_validation,
                probabilities,
                predictions=threshold_predictions,
            )
        )

    results_df = pd.DataFrame(results).sort_values(
        ["log_loss", "macro_f1"],
        ascending=[True, False],
    )

    print("\n" + "=" * 125)
    print("UPGRADED HYBRID RANDOM FOREST: VALIDATION RESULTS")
    print("=" * 125)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    # Save all validation probabilities and threshold-based decisions.
    predictions_output = pd.DataFrame({
        "match_date": validation["match_date"].values,
        "home_team": validation["home_team"].values,
        "away_team": validation["away_team"].values,
        "actual_result": validation["full_time_result"].values,
        "market_home_probability": market_probabilities[:, 0],
        "market_draw_probability": market_probabilities[:, 1],
        "market_away_probability": market_probabilities[:, 2],
    })

    for name, probabilities in probability_sets.items():
        predictions_output[f"{name}_home_probability"] = (
            probabilities[:, 0]
        )
        predictions_output[f"{name}_draw_probability"] = (
            probabilities[:, 1]
        )
        predictions_output[f"{name}_away_probability"] = (
            probabilities[:, 2]
        )

        threshold = threshold_results[name]["threshold"]

        threshold_predictions = apply_draw_threshold(
            probabilities,
            threshold,
        )

        predictions_output[f"{name}_default_prediction"] = (
            np.array(CLASSES)[np.argmax(probabilities, axis=1)]
        )

        predictions_output[f"{name}_threshold_prediction"] = (
            np.array(CLASSES)[threshold_predictions]
        )

    predictions_output.to_csv(
        EVALUATION_DIR / "calibrated_market_hybrid_validation.csv",
        index=False,
    )

    metrics_path = (
        OUTPUT_DIR / "calibrated_market_hybrid_validation_metrics.json"
    )

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(
            {
                "training_fit_matches": int(len(fit_data)),
                "calibration_matches": int(len(calibration_data)),
                "validation_matches": int(len(validation)),
                "calibration_start_date": str(
                    pd.Timestamp(calibration_start).date()
                ),
                "temperature": temperature,
                "draw_thresholds": threshold_results,
                "validation_metrics": results,
            },
            file,
            indent=4,
        )

    model_bundle = {
        "preprocessor": preprocessor,
        "model": model,
        "feature_columns": feature_columns,
        "class_order": CLASSES,
        "temperature": temperature,
        "logistic_calibrator": logistic_calibrator,
        "draw_thresholds": threshold_results,
    }

    joblib.dump(
        model_bundle,
        OUTPUT_DIR / "calibrated_market_hybrid_random_forest.joblib",
    )

    print("\nProbability checks:")

    for name, probabilities in probability_sets.items():
        sums = probabilities.sum(axis=1)

        print(
            f"{name}: min={sums.min():.6f}, "
            f"max={sums.max():.6f}, "
            f"mean draw probability={probabilities[:, 1].mean():.4f}"
        )

    print("\nSaved files:")
    print(
        OUTPUT_DIR
        / "calibrated_market_hybrid_random_forest.joblib"
    )
    print(
        EVALUATION_DIR
        / "calibrated_market_hybrid_validation.csv"
    )
    print(metrics_path)


if __name__ == "__main__":
    main()
