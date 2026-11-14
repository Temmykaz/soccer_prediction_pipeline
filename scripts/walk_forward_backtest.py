"""Chronological walk-forward evaluation of the Bet365 market and hybrid RF model.

The model is retrained at the start of each test season. For every fold,
model fitting, probability calibration, and draw-threshold selection use only
matches played before the test season.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parents[1]
FEATURES_FILE = ROOT / "data/processed/epl_features.csv"
OUTPUT_DIR = ROOT / "models/evaluation"

CLASSES = ["H", "D", "A"]
CLASS_TO_NUMBER = {"H": 0, "D": 1, "A": 2}
KEYS = ["match_date", "home_team", "away_team"]
ODDS_COLUMNS = ["odds_b365_home", "odds_b365_draw", "odds_b365_away"]
MARKET_FEATURES = [
    "market_home_probability",
    "market_draw_probability",
    "market_away_probability",
]

RANDOM_STATE = 42
N_ESTIMATORS = 400
MIN_SAMPLES_LEAF = 5
INITIAL_TRAINING_SEASONS = 8


def get_predictor_columns(data):
    """Return the exact 39 football predictors used by the trained hybrid model."""
    columns = []
    exact_columns = {
        "home_team",
        "away_team",
        "match_month",
        "match_day_of_week",
        "home_team_elo",
        "away_team_elo",
        "elo_difference",
    }
    prefixes = (
        "home_team_last5_",
        "away_team_last5_",
        "home_team_home_last5_",
        "away_team_away_last5_",
    )

    for column in data.columns:
        if column in exact_columns or column.startswith(prefixes):
            columns.append(column)

    if len(columns) != 39:
        raise ValueError(
            f"Expected 39 football predictors, found {len(columns)}.\n"
            f"Detected: {columns}"
        )

    return columns


def prepare_market_probabilities(data):
    result = data.copy()
    odds = result[ODDS_COLUMNS].to_numpy(dtype=float)

    if not np.isfinite(odds).all():
        raise ValueError("Missing or invalid Bet365 opening odds found.")
    if (odds <= 1.0).any():
        raise ValueError("All Bet365 decimal odds must be greater than 1.")

    implied = 1.0 / odds
    probabilities = implied / implied.sum(axis=1, keepdims=True)
    result[MARKET_FEATURES] = probabilities
    return result


def encode_target(values):
    unexpected = set(values) - set(CLASS_TO_NUMBER)
    if unexpected:
        raise ValueError(f"Unexpected match outcomes: {unexpected}")
    return np.asarray([CLASS_TO_NUMBER[value] for value in values], dtype=int)


def align_probabilities(model, X):
    """Return predict_proba columns in our fixed H, D, A numeric order."""
    raw = model.predict_proba(X)
    model_classes = list(model.classes_)
    if set(model_classes) != {0, 1, 2}:
        raise ValueError(f"Model is missing one or more outcome classes: {model_classes}")
    order = [model_classes.index(number) for number in range(3)]
    probabilities = raw[:, order]
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def softmax(values):
    values = values - np.max(values, axis=1, keepdims=True)
    exponentials = np.exp(values)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def temperature_scale(probabilities, temperature):
    logits = np.log(np.clip(probabilities, 1e-8, 1.0))
    return softmax(logits / temperature)


def multiclass_log_loss(y_true, probabilities):
    """Compute log loss directly in H/D/A order, avoiding sklearn column-order ambiguity."""
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.shape != (len(y_true), 3):
        raise ValueError("Probability matrix must have three columns in H, D, A order.")
    selected = probabilities[np.arange(len(y_true)), y_true]
    return float(-np.mean(np.log(np.clip(selected, 1e-15, 1.0))))


def fit_temperature(probabilities, y_true):
    def objective(temperature):
        calibrated = temperature_scale(probabilities, temperature)
        return multiclass_log_loss(y_true, calibrated)

    result = minimize_scalar(objective, bounds=(0.25, 4.0), method="bounded")
    if not result.success:
        raise RuntimeError("Temperature calibration failed.")
    return float(result.x)


def fit_logistic_calibrator(probabilities, y_true):
    if len(np.unique(y_true)) != 3:
        raise ValueError("Calibration period must contain home wins, draws, and away wins.")

    log_probabilities = np.log(np.clip(probabilities, 1e-8, 1.0))
    calibrator = LogisticRegression(
        C=1.0,
        max_iter=2000,
        random_state=RANDOM_STATE,
    )
    calibrator.fit(log_probabilities, y_true)
    return calibrator


def apply_logistic_calibrator(calibrator, probabilities):
    log_probabilities = np.log(np.clip(probabilities, 1e-8, 1.0))
    raw = calibrator.predict_proba(log_probabilities)
    calibrator_classes = list(calibrator.classes_)
    if set(calibrator_classes) != {0, 1, 2}:
        raise ValueError(
            f"Logistic calibrator is missing one or more outcome classes: {calibrator_classes}"
        )
    order = [calibrator_classes.index(number) for number in range(3)]
    calibrated = raw[:, order]
    return calibrated / calibrated.sum(axis=1, keepdims=True)


def apply_draw_threshold(probabilities, threshold):
    """Predict a draw when P(D) reaches threshold; otherwise choose H or A."""
    predictions = np.argmax(probabilities, axis=1)
    draw_mask = probabilities[:, 1] >= threshold
    non_draw_mask = ~draw_mask
    home_is_more_likely = probabilities[:, 0] >= probabilities[:, 2]
    predictions[draw_mask] = 1
    predictions[non_draw_mask] = np.where(
        home_is_more_likely[non_draw_mask], 0, 2
    )
    return predictions


def select_draw_threshold(probabilities, y_true):
    best_threshold = None
    best_score = -1.0

    for threshold in np.arange(0.10, 0.501, 0.005):
        predictions = apply_draw_threshold(probabilities, float(threshold))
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


def calculate_metrics(name, y_true, probabilities, predictions=None):
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    if predictions is None:
        predictions = np.argmax(probabilities, axis=1)
    predictions = np.asarray(predictions, dtype=int)

    actual_draws = int(np.sum(y_true == 1))
    predicted_draws = int(np.sum(predictions == 1))
    actual_one_hot = np.eye(3)[y_true]

    return {
        "model": name,
        "matches": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "macro_f1": float(
            f1_score(
                y_true,
                predictions,
                labels=[0, 1, 2],
                average="macro",
                zero_division=0,
            )
        ),
        "log_loss": multiclass_log_loss(y_true, probabilities),
        "multiclass_brier": float(
            np.mean(np.sum((probabilities - actual_one_hot) ** 2, axis=1))
        ),
        "draw_precision": float(
            np.sum((y_true == 1) & (predictions == 1)) / max(predicted_draws, 1)
        ),
        "draw_recall": float(
            np.sum((y_true == 1) & (predictions == 1)) / max(actual_draws, 1)
        ),
        "predicted_draws": predicted_draws,
        "mean_draw_probability": float(probabilities[:, 1].mean()),
    }


def add_season_column(data):
    data = data.copy()
    dates = pd.to_datetime(data["match_date"], errors="coerce")
    if dates.isna().any():
        raise ValueError("Some matches have invalid match dates.")

    data["match_date"] = dates.dt.normalize()
    # English football seasons start in August.
    data["_season_start_year"] = dates.dt.year - (dates.dt.month < 8).astype(int)
    return data


def prepare_data():
    print("Loading historical EPL data...")
    if not FEATURES_FILE.exists():
        raise FileNotFoundError(f"Could not find historical feature file: {FEATURES_FILE}")

    historical = pd.read_csv(FEATURES_FILE)

    required_columns = KEYS + ODDS_COLUMNS + ["full_time_result"]
    missing = [column for column in required_columns if column not in historical.columns]
    if missing:
        raise ValueError(f"Historical data is missing columns: {missing}")

    # These two columns were created in the modelling split files, not in
    # epl_features.csv. Create them BEFORE detecting the 39 predictors.
    historical["match_date"] = pd.to_datetime(historical["match_date"], errors="coerce")
    if historical["match_date"].isna().any():
        raise ValueError("Some matches have invalid match dates.")
    historical["match_month"] = historical["match_date"].dt.month
    historical["match_day_of_week"] = historical["match_date"].dt.day_of_week

    predictors = get_predictor_columns(historical)

    # Preserve column order while removing home_team/away_team duplicates,
    # because they appear in both KEYS and predictors.
    selected_columns = list(
        dict.fromkeys(KEYS + predictors + ODDS_COLUMNS + ["full_time_result"])
    )
    data = historical[selected_columns].copy()
    data = add_season_column(data)

    if data.duplicated(KEYS).any():
        duplicate_count = int(data.duplicated(KEYS).sum())
        raise ValueError(f"Duplicate match records found: {duplicate_count}")

    data = prepare_market_probabilities(data)

    if data["full_time_result"].isna().any():
        raise ValueError("Missing match outcome labels found.")

    data = data.sort_values(KEYS).reset_index(drop=True)
    feature_columns = predictors + MARKET_FEATURES

    if data[feature_columns].isna().any().any():
        missing_counts = data[feature_columns].isna().sum()
        raise ValueError(
            "Missing model features detected:\n"
            f"{missing_counts[missing_counts > 0]}"
        )

    print(f"Historical matches loaded: {len(data):,}")
    print(f"Date range: {data['match_date'].min().date()} to {data['match_date'].max().date()}")
    return data, predictors, feature_columns


def run_fold(data, test_year, feature_columns):
    season_label = f"{test_year}-{str(test_year + 1)[-2:]}"
    print("\n" + "=" * 85)
    print(f"WALK-FORWARD TEST: {season_label}")
    print("=" * 85)

    past = data[data["_season_start_year"] < test_year].copy()
    test = data[data["_season_start_year"] == test_year].copy()
    if past.empty or test.empty:
        raise ValueError(f"Insufficient historical or test data for {season_label}.")

    unique_dates = np.sort(past["match_date"].unique())
    split_index = int(len(unique_dates) * 0.80)
    if split_index <= 0 or split_index >= len(unique_dates):
        raise ValueError(f"Unable to split training history for {season_label}.")

    calibration_start = unique_dates[split_index]
    fit_data = past[past["match_date"] < calibration_start].copy()
    calibration_data = past[past["match_date"] >= calibration_start].copy()
    if fit_data.empty or calibration_data.empty:
        raise ValueError("Model-fitting or calibration data is empty.")

    print(f"Past matches available: {len(past):,}")
    print(f"Model-fitting matches:  {len(fit_data):,}")
    print(f"Calibration matches:    {len(calibration_data):,}")
    print(f"Test matches:           {len(test):,}")
    print(f"Calibration period ends: {calibration_data['match_date'].max().date()}")
    print(
        f"Test period: {test['match_date'].min().date()} to "
        f"{test['match_date'].max().date()}"
    )

    y_fit = encode_target(fit_data["full_time_result"].to_numpy())
    y_calibration = encode_target(calibration_data["full_time_result"].to_numpy())
    y_test = encode_target(test["full_time_result"].to_numpy())

    if len(np.unique(y_fit)) != 3:
        raise ValueError("Model-fitting data does not contain all three outcomes.")
    if len(np.unique(y_calibration)) != 3:
        raise ValueError("Calibration data does not contain all three outcomes.")

    categorical_columns = ["home_team", "away_team"]
    numeric_columns = [column for column in feature_columns if column not in categorical_columns]

    # Fit preprocessing only on the model-fitting period.
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "teams",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_columns,
            ),
            ("numeric", "passthrough", numeric_columns),
        ],
        remainder="drop",
        sparse_threshold=0,
    )

    X_fit = preprocessor.fit_transform(fit_data[feature_columns])
    X_calibration = preprocessor.transform(calibration_data[feature_columns])
    X_test = preprocessor.transform(test[feature_columns])

    print("\nTraining Random Forest...")
    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_fit, y_fit)

    calibration_raw = align_probabilities(model, X_calibration)
    test_raw = align_probabilities(model, X_test)

    print("Fitting temperature calibration...")
    temperature = fit_temperature(calibration_raw, y_calibration)
    test_temperature = temperature_scale(test_raw, temperature)
    print(f"Selected temperature: {temperature:.4f}")

    print("Fitting logistic calibration...")
    logistic_calibrator = fit_logistic_calibrator(calibration_raw, y_calibration)
    test_logistic = apply_logistic_calibrator(logistic_calibrator, test_raw)
    calibration_logistic = apply_logistic_calibrator(
        logistic_calibrator, calibration_raw
    )

    print("Selecting draw threshold...")
    draw_threshold, calibration_macro_f1 = select_draw_threshold(
        calibration_logistic, y_calibration
    )
    threshold_predictions = apply_draw_threshold(test_logistic, draw_threshold)
    print(f"Selected draw threshold: {draw_threshold:.3f}")
    print(f"Calibration macro F1: {calibration_macro_f1:.4f}")

    market_probabilities = test[MARKET_FEATURES].to_numpy(dtype=float)
    prediction_output = pd.DataFrame(
        {
            "season": season_label,
            "match_date": test["match_date"].values,
            "home_team": test["home_team"].values,
            "away_team": test["away_team"].values,
            "actual_result": test["full_time_result"].values,
            "model_training_matches": len(fit_data),
            "calibration_matches": len(calibration_data),
            "draw_threshold": draw_threshold,
            "market_home_probability": market_probabilities[:, 0],
            "market_draw_probability": market_probabilities[:, 1],
            "market_away_probability": market_probabilities[:, 2],
            "raw_home_probability": test_raw[:, 0],
            "raw_draw_probability": test_raw[:, 1],
            "raw_away_probability": test_raw[:, 2],
            "temperature_home_probability": test_temperature[:, 0],
            "temperature_draw_probability": test_temperature[:, 1],
            "temperature_away_probability": test_temperature[:, 2],
            "logistic_home_probability": test_logistic[:, 0],
            "logistic_draw_probability": test_logistic[:, 1],
            "logistic_away_probability": test_logistic[:, 2],
            "market_prediction": np.asarray(CLASSES)[np.argmax(market_probabilities, axis=1)],
            "raw_prediction": np.asarray(CLASSES)[np.argmax(test_raw, axis=1)],
            "temperature_prediction": np.asarray(CLASSES)[np.argmax(test_temperature, axis=1)],
            "logistic_prediction": np.asarray(CLASSES)[np.argmax(test_logistic, axis=1)],
            "logistic_threshold_prediction": np.asarray(CLASSES)[threshold_predictions],
        }
    )

    probability_sets = [
        ("Bet365_Market", market_probabilities),
        ("Hybrid_RF_Raw", test_raw),
        ("Hybrid_RF_Temperature", test_temperature),
        ("Hybrid_RF_Logistic", test_logistic),
    ]
    fold_results = [
        calculate_metrics(name, y_test, probabilities)
        for name, probabilities in probability_sets
    ]
    fold_results.append(
        calculate_metrics(
            "Hybrid_RF_Logistic_Draw_Threshold",
            y_test,
            test_logistic,
            predictions=threshold_predictions,
        )
    )

    print("\nSEASON RESULTS")
    results_df = pd.DataFrame(fold_results)
    print(
        results_df[
            ["model", "accuracy", "balanced_accuracy", "macro_f1", "log_loss", "multiclass_brier"]
        ].to_string(index=False, float_format=lambda value: f"{value:.4f}")
    )

    summary = {
        "season": season_label,
        "season_start_year": int(test_year),
        "training_matches": int(len(past)),
        "model_fitting_matches": int(len(fit_data)),
        "calibration_matches": int(len(calibration_data)),
        "test_matches": int(len(test)),
        "model_fitting_start": str(fit_data["match_date"].min().date()),
        "model_fitting_end": str(fit_data["match_date"].max().date()),
        "calibration_start": str(calibration_data["match_date"].min().date()),
        "calibration_end": str(calibration_data["match_date"].max().date()),
        "test_start": str(test["match_date"].min().date()),
        "test_end": str(test["match_date"].max().date()),
        "temperature": float(temperature),
        "draw_threshold": float(draw_threshold),
        "calibration_macro_f1": float(calibration_macro_f1),
    }
    return prediction_output, fold_results, summary


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data, predictors, feature_columns = prepare_data()

    seasons = sorted(int(value) for value in data["_season_start_year"].unique())
    print("\n" + "=" * 85)
    print("CHRONOLOGICAL WALK-FORWARD BACKTEST")
    print("=" * 85)
    print(f"Historical matches: {len(data):,}")
    print(f"Football predictors: {len(predictors)}")
    print(f"Hybrid predictors: {len(feature_columns)}")
    print(f"Available seasons: {len(seasons)}")
    print(f"Initial training seasons: {INITIAL_TRAINING_SEASONS}")

    if len(seasons) <= INITIAL_TRAINING_SEASONS:
        raise ValueError("Not enough seasons for walk-forward testing.")

    test_seasons = seasons[INITIAL_TRAINING_SEASONS:]
    first_test_year = test_seasons[0]
    print(f"First test season: {first_test_year}-{str(first_test_year + 1)[-2:]}")

    all_predictions = []
    all_fold_metrics = []
    fold_summaries = []

    for test_year in test_seasons:
        predictions, metrics, summary = run_fold(data, test_year, feature_columns)
        all_predictions.append(predictions)
        all_fold_metrics.extend(
            {"season": summary["season"], **metric} for metric in metrics
        )
        fold_summaries.append(summary)

    predictions_df = pd.concat(all_predictions, ignore_index=True)
    fold_metrics_df = pd.DataFrame(all_fold_metrics)
    fold_summary_df = pd.DataFrame(fold_summaries)

    print("\n" + "=" * 100)
    print("OVERALL WALK-FORWARD RESULTS")
    print("=" * 100)

    y_true = encode_target(predictions_df["actual_result"].to_numpy())
    model_probability_columns = {
        "Bet365_Market": [
            "market_home_probability", "market_draw_probability", "market_away_probability"
        ],
        "Hybrid_RF_Raw": [
            "raw_home_probability", "raw_draw_probability", "raw_away_probability"
        ],
        "Hybrid_RF_Temperature": [
            "temperature_home_probability", "temperature_draw_probability", "temperature_away_probability"
        ],
        "Hybrid_RF_Logistic": [
            "logistic_home_probability", "logistic_draw_probability", "logistic_away_probability"
        ],
    }

    overall_results = []
    for name, columns in model_probability_columns.items():
        probabilities = predictions_df[columns].to_numpy(dtype=float)
        overall_results.append(calculate_metrics(name, y_true, probabilities))

    logistic_probabilities = predictions_df[
        ["logistic_home_probability", "logistic_draw_probability", "logistic_away_probability"]
    ].to_numpy(dtype=float)
    threshold_predictions = encode_target(
        predictions_df["logistic_threshold_prediction"].to_numpy()
    )
    overall_results.append(
        calculate_metrics(
            "Hybrid_RF_Logistic_Draw_Threshold",
            y_true,
            logistic_probabilities,
            predictions=threshold_predictions,
        )
    )

    overall_df = pd.DataFrame(overall_results).sort_values("log_loss", ascending=True)
    print(overall_df.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    output_files = {
        "predictions": OUTPUT_DIR / "walk_forward_predictions.csv",
        "season_metrics": OUTPUT_DIR / "walk_forward_season_metrics.csv",
        "fold_summary": OUTPUT_DIR / "walk_forward_fold_summary.csv",
        "overall_metrics": OUTPUT_DIR / "walk_forward_overall_metrics.csv",
        "json": OUTPUT_DIR / "walk_forward_results.json",
    }

    predictions_df.to_csv(output_files["predictions"], index=False)
    fold_metrics_df.to_csv(output_files["season_metrics"], index=False)
    fold_summary_df.to_csv(output_files["fold_summary"], index=False)
    overall_df.to_csv(output_files["overall_metrics"], index=False)

    with open(output_files["json"], "w", encoding="utf-8") as file:
        json.dump(
            {
                "initial_training_seasons": INITIAL_TRAINING_SEASONS,
                "tested_seasons": [str(year) for year in test_seasons],
                "total_test_matches": int(len(predictions_df)),
                "overall_metrics": overall_results,
                "season_summaries": fold_summaries,
            },
            file,
            indent=4,
        )

    print("\n" + "=" * 85)
    print("WALK-FORWARD BACKTEST COMPLETED")
    print("=" * 85)
    print(f"Total tested matches: {len(predictions_df):,}")
    print(f"Seasons evaluated: {len(test_seasons)}")
    print("\nFiles saved:")
    for path in output_files.values():
        print(path)


if __name__ == "__main__":
    main()
