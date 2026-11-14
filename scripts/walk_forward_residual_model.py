"""
Walk-forward evaluation of a market-anchored residual multinomial model.

The bookmaker's no-vig probabilities are used as fixed logit offsets.
A regularized model learns small class-specific corrections from football
features. Regularization is selected on a chronological calibration period;
the final test season is never used for fitting or selection.

Run from the project root:
    python scripts/walk_forward_residual_model.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
)
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
FEATURES_FILE = ROOT / "data" / "processed" / "epl_features.csv"
OUTPUT_DIR = ROOT / "models" / "evaluation"

CLASSES = ["H", "D", "A"]
CLASS_TO_NUMBER = {"H": 0, "D": 1, "A": 2}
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
INITIAL_TRAINING_SEASONS = 8

# Larger values shrink the football-driven corrections more strongly.
ALPHA_GRID = [0.01,  0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
MAX_ITER = 1000
EPSILON = 1e-12


def get_predictor_columns(data):
    """Return the same 39 football predictors used by the hybrid model."""
    wanted = {
        "home_team",
        "away_team",
        "match_month",
        "match_day_of_week",
        "home_team_elo",
        "away_team_elo",
        "elo_difference",
    }
    columns = [
        col for col in data.columns
        if col in wanted
        or col.startswith("home_team_last5_")
        or col.startswith("away_team_last5_")
        or col.startswith("home_team_home_last5_")
        or col.startswith("away_team_away_last5_")
    ]
    if len(columns) != 39:
        raise ValueError(
            f"Expected 39 football predictors, found {len(columns)}. "
            f"Detected: {columns}"
        )
    return columns


def add_season_column(data):
    data = data.copy()
    dates = pd.to_datetime(data["match_date"], errors="coerce")
    if dates.isna().any():
        raise ValueError("Invalid match dates found in historical data.")
    data["match_date"] = dates.dt.normalize()
    data["_season_start_year"] = (
        dates.dt.year - (dates.dt.month < 8).astype(int)
    )
    return data


def encode_target(values):
    unexpected = set(values) - set(CLASS_TO_NUMBER)
    if unexpected:
        raise ValueError(f"Unexpected match outcomes: {unexpected}")
    return np.asarray([CLASS_TO_NUMBER[v] for v in values], dtype=int)


def softmax(logits):
    logits = logits - np.max(logits, axis=1, keepdims=True)
    exp_values = np.exp(logits)
    return exp_values / exp_values.sum(axis=1, keepdims=True)


def market_probabilities(data):
    odds = data[ODDS_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(odds).all():
        raise ValueError("Missing or invalid Bet365 opening odds.")
    if (odds <= 1.0).any():
        raise ValueError("Bet365 decimal odds must all exceed 1.0.")
    implied = 1.0 / odds
    return implied / implied.sum(axis=1, keepdims=True)


def prepare_data():
    print("Loading historical EPL data...")
    historical = pd.read_csv(FEATURES_FILE)

    required = KEYS + ODDS_COLUMNS + ["full_time_result"]
    missing = [c for c in required if c not in historical.columns]
    if missing:
        raise ValueError(f"Historical data is missing columns: {missing}")

    # Important: create calendar predictors BEFORE detecting predictors.
    historical["match_date"] = pd.to_datetime(
        historical["match_date"], errors="coerce"
    )
    if historical["match_date"].isna().any():
        raise ValueError("Invalid match dates found.")
    historical["match_month"] = historical["match_date"].dt.month
    historical["match_day_of_week"] = historical["match_date"].dt.day_of_week

    predictors = get_predictor_columns(historical)
    selected = list(dict.fromkeys(
        KEYS + predictors + ODDS_COLUMNS + ["full_time_result"]
    ))
    data = historical[selected].copy()
    data = add_season_column(data)

    if data.duplicated(KEYS).any():
        raise ValueError("Duplicate match records found.")
    if data["full_time_result"].isna().any():
        raise ValueError("Missing full-time result labels found.")

    data = data.sort_values(KEYS).reset_index(drop=True)
    data[MARKET_FEATURES] = market_probabilities(data)

    if data[predictors].isna().any().any():
        counts = data[predictors].isna().sum()
        raise ValueError(
            "Missing football predictors:\n"
            + str(counts[counts > 0])
        )

    print(f"Historical matches loaded: {len(data):,}")
    print(
        f"Date range: {data['match_date'].min().date()} to "
        f"{data['match_date'].max().date()}"
    )
    return data, predictors


def build_preprocessor(predictors):
    categorical = ["home_team", "away_team"]
    numeric = [c for c in predictors if c not in categorical]
    return ColumnTransformer(
        transformers=[
            (
                "teams",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                categorical,
            ),
            ("numeric", StandardScaler(), numeric),
        ],
        remainder="drop",
        sparse_threshold=0,
    )


class MarketResidualSoftmax:
    """
    Multinomial logistic correction with fixed market-logit offset.

    P(outcome) = softmax(log(P_market) + X @ B + intercept)
    The football model cannot replace the market baseline; it can only
    learn regularized adjustments to its logits.
    """

    def __init__(self, alpha=1.0, max_iter=1000):
        self.alpha = float(alpha)
        self.max_iter = int(max_iter)
        self.coef_ = None
        self.n_features_in_ = None
        self.optimization_result_ = None

    def fit(self, X, market_p, y):
        X = np.asarray(X, dtype=float)
        market_p = np.asarray(market_p, dtype=float)
        y = np.asarray(y, dtype=int)

        if X.ndim != 2 or market_p.shape != (len(X), 3):
            raise ValueError("Unexpected feature or market probability shape.")
        if len(np.unique(y)) != 3:
            raise ValueError("Training data must contain H, D and A outcomes.")

        offset = np.log(np.clip(market_p, EPSILON, 1.0))
        design = np.column_stack([np.ones(len(X)), X])
        n_features = design.shape[1]
        y_onehot = np.eye(3)[y]

        # Initialize at zero: the starting model is exactly the market.
        initial = np.zeros((n_features, 3), dtype=float).ravel()

        # Do not penalize the intercept; regularize feature corrections.
        penalty_mask = np.ones((n_features, 3), dtype=float)
        penalty_mask[0, :] = 0.0
        penalty_mask = penalty_mask.ravel()

        def objective(flat_params):
            beta = flat_params.reshape(n_features, 3)
            probabilities = softmax(offset + design @ beta)
            nll = -np.sum(
                y_onehot * np.log(np.clip(probabilities, EPSILON, 1.0))
            ) / len(y)
            penalty = 0.5 * self.alpha * np.sum(
                penalty_mask * flat_params ** 2
            ) / len(y)
            gradient_logits = (probabilities - y_onehot) / len(y)
            gradient_beta = design.T @ gradient_logits
            gradient = gradient_beta.ravel()
            gradient += (
                self.alpha * penalty_mask * flat_params / len(y)
            )
            return nll + penalty, gradient

        result = minimize(
            objective,
            initial,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": self.max_iter, "ftol": 1e-10},
        )
        if not result.success and not np.isfinite(result.fun):
            raise RuntimeError(
                f"Residual model optimization failed: {result.message}"
            )

        self.coef_ = result.x.reshape(n_features, 3)
        self.n_features_in_ = X.shape[1]
        self.optimization_result_ = result
        return self

    def predict_proba(self, X, market_p):
        X = np.asarray(X, dtype=float)
        market_p = np.asarray(market_p, dtype=float)
        if self.coef_ is None:
            raise RuntimeError("Model has not been fitted.")
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Unexpected number of transformed features.")
        design = np.column_stack([np.ones(len(X)), X])
        offset = np.log(np.clip(market_p, EPSILON, 1.0))
        return softmax(offset + design @ self.coef_)


def metric_row(name, y_true, probabilities):
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    predictions = np.argmax(probabilities, axis=1)
    sklearn_probs = probabilities[:, [2, 1, 0]]
    return {
        "model": name,
        "matches": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, predictions)
        ),
        "macro_f1": float(
            f1_score(
                y_true, predictions, labels=[0, 1, 2],
                average="macro", zero_division=0
            )
        ),
        "log_loss": float(
            log_loss(y_true, sklearn_probs, labels=[2, 1, 0])
        ),
        "multiclass_brier": float(
            np.mean(np.sum((probabilities - np.eye(3)[y_true]) ** 2, axis=1))
        ),
        "draw_precision": float(
            np.sum((y_true == 1) & (predictions == 1))
            / max(np.sum(predictions == 1), 1)
        ),
        "draw_recall": float(
            np.sum((y_true == 1) & (predictions == 1))
            / max(np.sum(y_true == 1), 1)
        ),
        "predicted_draws": int(np.sum(predictions == 1)),
        "mean_draw_probability": float(probabilities[:, 1].mean()),
    }


def choose_alpha(X_cal, market_cal, y_cal, alpha_grid):
    """
    Select shrinkage strength using only the chronological calibration block.
    The market is included as the alpha=very-large limiting benchmark.
    """
    rows = []
    best_alpha = None
    best_loss = float("inf")

    for alpha in alpha_grid:
        model = MarketResidualSoftmax(alpha=alpha, max_iter=MAX_ITER)
        model.fit(X_cal["fit"], market_cal["fit"], y_cal["fit"])
        probabilities = model.predict_proba(
            X_cal["cal"], market_cal["cal"]
        )
        loss = log_loss(
            y_cal["cal"], probabilities[:, [2, 1, 0]], labels=[2, 1, 0]
        )
        rows.append({"alpha": float(alpha), "calibration_log_loss": float(loss)})
        if loss < best_loss:
            best_loss = float(loss)
            best_alpha = float(alpha)

    # If none of the candidate corrections beats the market on calibration,
    # choose the market-only limit rather than forcing a harmful adjustment.
    market_loss = log_loss(
        y_cal["cal"],
        market_cal["cal"][:, [2, 1, 0]],
        labels=[2, 1, 0],
    )
    if market_loss <= best_loss:
        best_alpha = None

    return best_alpha, rows, float(market_loss)


def run_fold(data, test_year, predictors):
    season_label = f"{test_year}-{str(test_year + 1)[-2:]}"
    print("\n" + "=" * 82)
    print(f"WALK-FORWARD RESIDUAL TEST: {season_label}")
    print("=" * 82)

    past = data[data["_season_start_year"] < test_year].copy()
    test = data[data["_season_start_year"] == test_year].copy()
    if past.empty or test.empty:
        raise ValueError(f"Empty training or test data for {season_label}.")

    unique_dates = np.sort(past["match_date"].unique())
    split_index = int(len(unique_dates) * 0.80)
    if split_index <= 0 or split_index >= len(unique_dates):
        raise ValueError(f"Cannot split calibration period for {season_label}.")

    calibration_start = unique_dates[split_index]
    fit_data = past[past["match_date"] < calibration_start].copy()
    calibration_data = past[past["match_date"] >= calibration_start].copy()

    y_fit = encode_target(fit_data["full_time_result"].to_numpy())
    y_cal = encode_target(calibration_data["full_time_result"].to_numpy())
    y_test = encode_target(test["full_time_result"].to_numpy())

    preprocessor = build_preprocessor(predictors)
    X_fit = preprocessor.fit_transform(fit_data[predictors])
    X_cal = preprocessor.transform(calibration_data[predictors])
    X_test = preprocessor.transform(test[predictors])

    market_fit = fit_data[MARKET_FEATURES].to_numpy(dtype=float)
    market_cal = calibration_data[MARKET_FEATURES].to_numpy(dtype=float)
    market_test = test[MARKET_FEATURES].to_numpy(dtype=float)

    # Hyperparameter selection is chronological and isolated from test data.
    alpha, alpha_trials, calibration_market_loss = choose_alpha(
        {
            "fit": X_fit,
            "cal": X_cal,
        },
        {
            "fit": market_fit,
            "cal": market_cal,
        },
        {
            "fit": y_fit,
            "cal": y_cal,
        },
        ALPHA_GRID,
    )

    if alpha is None:
        print(
            "Calibration selection: market-only (no candidate correction "
            "improved calibration log loss)."
        )
        test_residual = market_test.copy()
        selected_alpha = None
    else:
        print(f"Selected regularization alpha: {alpha:g}")
        model = MarketResidualSoftmax(alpha=alpha, max_iter=MAX_ITER)
        model.fit(X_fit, market_fit, y_fit)
        test_residual = model.predict_proba(X_test, market_test)
        selected_alpha = float(alpha)

    print(f"Calibration market log loss: {calibration_market_loss:.4f}")
    print(f"Past matches: {len(past):,} | Test matches: {len(test):,}")

    predictions = pd.DataFrame({
        "season": season_label,
        "match_date": test["match_date"].values,
        "home_team": test["home_team"].values,
        "away_team": test["away_team"].values,
        "actual_result": test["full_time_result"].values,
        "market_home_probability": market_test[:, 0],
        "market_draw_probability": market_test[:, 1],
        "market_away_probability": market_test[:, 2],
        "residual_home_probability": test_residual[:, 0],
        "residual_draw_probability": test_residual[:, 1],
        "residual_away_probability": test_residual[:, 2],
        "market_prediction": np.asarray(CLASSES)[np.argmax(market_test, axis=1)],
        "residual_prediction": np.asarray(CLASSES)[np.argmax(test_residual, axis=1)],
        "selected_alpha": selected_alpha,
        "model_fit_matches": len(fit_data),
        "calibration_matches": len(calibration_data),
    })

    metrics = [
        metric_row("Bet365_Market", y_test, market_test),
        metric_row("Market_Anchored_Residual", y_test, test_residual),
    ]
    print("\nSEASON RESULTS")
    print(pd.DataFrame(metrics).to_string(
        index=False, float_format=lambda x: f"{x:.4f}"
    ))

    summary = {
        "season": season_label,
        "season_start_year": int(test_year),
        "past_matches": int(len(past)),
        "model_fit_matches": int(len(fit_data)),
        "calibration_matches": int(len(calibration_data)),
        "test_matches": int(len(test)),
        "calibration_start": str(calibration_data["match_date"].min().date()),
        "calibration_end": str(calibration_data["match_date"].max().date()),
        "test_start": str(test["match_date"].min().date()),
        "test_end": str(test["match_date"].max().date()),
        "selected_alpha": selected_alpha,
        "calibration_market_log_loss": calibration_market_loss,
        "alpha_trials": alpha_trials,
    }
    return predictions, metrics, summary


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data, predictors = prepare_data()
    seasons = sorted(data["_season_start_year"].unique())

    if len(seasons) <= INITIAL_TRAINING_SEASONS:
        raise ValueError("Not enough seasons for walk-forward evaluation.")

    test_seasons = seasons[INITIAL_TRAINING_SEASONS:]
    print("\n" + "=" * 82)
    print("MARKET-ANCHORED RESIDUAL WALK-FORWARD BACKTEST")
    print("=" * 82)
    print(f"Football predictors: {len(predictors)}")
    print(f"Initial training seasons: {INITIAL_TRAINING_SEASONS}")
    print(f"Test seasons: {len(test_seasons)}")
    print(f"Regularization candidates: {ALPHA_GRID}")

    all_predictions = []
    all_metrics = []
    summaries = []

    for year in test_seasons:
        pred, metrics, summary = run_fold(data, int(year), predictors)
        all_predictions.append(pred)
        summaries.append(summary)
        for row in metrics:
            all_metrics.append({"season": summary["season"], **row})

    predictions_df = pd.concat(all_predictions, ignore_index=True)
    season_metrics_df = pd.DataFrame(all_metrics)
    summary_df = pd.DataFrame(summaries)

    y_all = encode_target(predictions_df["actual_result"].to_numpy())
    market_all = predictions_df[
        [
            "market_home_probability",
            "market_draw_probability",
            "market_away_probability",
        ]
    ].to_numpy(dtype=float)
    residual_all = predictions_df[
        [
            "residual_home_probability",
            "residual_draw_probability",
            "residual_away_probability",
        ]
    ].to_numpy(dtype=float)

    overall = pd.DataFrame([
        metric_row("Bet365_Market", y_all, market_all),
        metric_row("Market_Anchored_Residual", y_all, residual_all),
    ])

    print("\n" + "=" * 92)
    print("OVERALL WALK-FORWARD RESULTS")
    print("=" * 92)
    print(overall.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    paths = {
        "predictions": OUTPUT_DIR / "walk_forward_residual_predictions.csv",
        "season_metrics": OUTPUT_DIR / "walk_forward_residual_season_metrics.csv",
        "fold_summary": OUTPUT_DIR / "walk_forward_residual_fold_summary.csv",
        "overall_metrics": OUTPUT_DIR / "walk_forward_residual_overall_metrics.csv",
        "results_json": OUTPUT_DIR / "walk_forward_residual_results.json",
    }
    predictions_df.to_csv(paths["predictions"], index=False)
    season_metrics_df.to_csv(paths["season_metrics"], index=False)
    summary_df.to_csv(paths["fold_summary"], index=False)
    overall.to_csv(paths["overall_metrics"], index=False)

    with open(paths["results_json"], "w", encoding="utf-8") as handle:
        json.dump(
            {
                "initial_training_seasons": INITIAL_TRAINING_SEASONS,
                "tested_seasons": [int(y) for y in test_seasons],
                "total_test_matches": int(len(predictions_df)),
                "alpha_grid": ALPHA_GRID,
                "overall_metrics": overall.to_dict(orient="records"),
                "season_summaries": summaries,
            },
            handle,
            indent=4,
        )

    print("\nBACKTEST COMPLETED")
    print(f"Total test matches: {len(predictions_df):,}")
    print("Files saved:")
    for path in paths.values():
        print(path)


if __name__ == "__main__":
    main()
