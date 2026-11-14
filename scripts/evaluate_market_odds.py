
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[1]

FEATURES_FILE = ROOT / "data/processed/epl_features.csv"
XGB_FILE = ROOT / "models/evaluation/xgboost_validation_predictions.csv"
ELO_FILE = (
    ROOT / "data/processed/modeling/"
    "elo_random_forest_validation_probabilities.csv"
)
POISSON_FILE = ROOT / "models/evaluation/poisson_validation_predictions.csv"

OUTPUT_DIR = ROOT / "models/evaluation"

KEYS = ["match_date", "home_team", "away_team"]
CLASSES = ["H", "D", "A"]
SKLEARN_CLASSES = ["A", "D", "H"]

BOOKMAKERS = {
    "Bet365": ("odds_b365_home", "odds_b365_draw", "odds_b365_away"),
    "Betway": ("BWH", "BWD", "BWA"),
    "William_Hill": ("WHH", "WHD", "WHA"),
    "Interwetten": ("IWH", "IWD", "IWA"),
    "Victor_Chandler": ("VCH", "VCD", "VCA"),
    "Pinnacle": ("PSH", "PSD", "PSA"),
}


def load_csv(path):
    if not path.is_file():
        raise FileNotFoundError(f"Required file not found: {path}")

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError(f"File is empty: {path}")

    df["match_date"] = pd.to_datetime(
        df["match_date"], errors="coerce"
    ).dt.strftime("%Y-%m-%d")

    if df["match_date"].isna().any():
        raise ValueError(f"Invalid dates in {path}")

    for column in ["home_team", "away_team"]:
        df[column] = df[column].astype(str).str.strip()

    if df.duplicated(KEYS).any():
        raise ValueError(f"Duplicate fixtures in {path}")

    return df


def normalize_probabilities(probabilities):
    probabilities = np.asarray(probabilities, dtype=float)

    if probabilities.ndim != 2 or probabilities.shape[1] != 3:
        raise ValueError("Expected three probability columns.")

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite probabilities found.")

    if (probabilities < 0).any():
        raise ValueError("Negative probabilities found.")

    row_sums = probabilities.sum(axis=1)

    if (row_sums <= 0).any():
        raise ValueError("Probability row sums must be positive.")

    probabilities = probabilities / row_sums[:, None]

    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-10):
        raise ValueError("Probability normalization failed.")

    return probabilities


def odds_to_probabilities(frame, columns):
    odds = frame[list(columns)].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=float)

    valid = (
        np.isfinite(odds).all(axis=1)
        & (odds > 1.0).all(axis=1)
    )

    probabilities = np.full((len(frame), 3), np.nan)

    if valid.any():
        inverse_odds = 1.0 / odds[valid]
        probabilities[valid] = (
            inverse_odds / inverse_odds.sum(axis=1, keepdims=True)
        )

    return probabilities, valid


def calculate_metrics(name, actual, probabilities, coverage=None):
    probabilities = normalize_probabilities(probabilities)

    predictions = np.array(CLASSES)[
        np.argmax(probabilities, axis=1)
    ]

    actual_one_hot = np.column_stack([
        actual == "H",
        actual == "D",
        actual == "A",
    ]).astype(float)

    multiclass_brier = np.mean(
        np.sum((probabilities - actual_one_hot) ** 2, axis=1)
    )

    # sklearn expects alphabetical order: A, D, H.
    # Our internal probability order is H, D, A.
    sklearn_probabilities = probabilities[:, [2, 1, 0]]

    return {
        "model": name,
        "matches": len(actual),
        "coverage_percent": coverage,
        "accuracy": accuracy_score(actual, predictions),
        "balanced_accuracy": balanced_accuracy_score(
            actual, predictions
        ),
        "macro_f1": f1_score(
            actual,
            predictions,
            labels=CLASSES,
            average="macro",
            zero_division=0,
        ),
        "log_loss": log_loss(
            actual,
            sklearn_probabilities,
            labels=SKLEARN_CLASSES,
        ),
        "multiclass_brier": multiclass_brier,
        "draw_precision": precision_score(
            actual == "D",
            predictions == "D",
            zero_division=0,
        ),
        "draw_recall": recall_score(
            actual == "D",
            predictions == "D",
            zero_division=0,
        ),
        "predicted_draws": int((predictions == "D").sum()),
        "mean_draw_probability": probabilities[:, 1].mean(),
    }


def main():
    print("Loading validation predictions and historical odds...")

    xgb = load_csv(XGB_FILE)
    elo = load_csv(ELO_FILE)
    poisson = load_csv(POISSON_FILE)
    features = load_csv(FEATURES_FILE)

    data = xgb[
        KEYS + [
            "full_time_result",
            "probability_H",
            "probability_D",
            "probability_A",
        ]
    ].copy()

    data = data.rename(columns={
        "probability_H": "xgb_H",
        "probability_D": "xgb_D",
        "probability_A": "xgb_A",
    })

    # Join Elo Random Forest probabilities.
    elo_part = elo[
        KEYS + [
            "full_time_result",
            "probability_H",
            "probability_D",
            "probability_A",
        ]
    ].copy()

    data = data.merge(
        elo_part,
        on=KEYS,
        how="left",
        validate="one_to_one",
        suffixes=("", "_elo"),
    )

    if data["full_time_result_elo"].isna().any():
        raise ValueError("Some Elo fixtures did not match XGBoost.")

    if not (
        data["full_time_result"] == data["full_time_result_elo"]
    ).all():
        raise ValueError("Elo and XGBoost outcomes disagree.")

    data = data.rename(columns={
        "probability_H": "elo_H",
        "probability_D": "elo_D",
        "probability_A": "elo_A",
    })

    data = data.drop(columns=["full_time_result_elo"])

    # Join Poisson probabilities.
    poisson_part = poisson[
        KEYS + [
            "actual_result",
            "home_win_probability",
            "draw_probability",
            "away_win_probability",
        ]
    ].copy()

    data = data.merge(
        poisson_part,
        on=KEYS,
        how="left",
        validate="one_to_one",
    )

    if data["actual_result"].isna().any():
        raise ValueError("Some Poisson fixtures did not match.")

    if not (
        data["full_time_result"] == data["actual_result"]
    ).all():
        raise ValueError("Poisson and XGBoost outcomes disagree.")

    data = data.rename(columns={
        "home_win_probability": "poisson_H",
        "draw_probability": "poisson_D",
        "away_win_probability": "poisson_A",
    })

    data = data.drop(columns=["actual_result"])

    # Join bookmaker odds.
    odds_columns = sorted({
        column
        for columns in BOOKMAKERS.values()
        for column in columns
    })

    missing_columns = sorted(
        set(odds_columns) - set(features.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing bookmaker columns: {missing_columns}"
        )

    odds_part = features[KEYS + odds_columns].copy()

    data = data.merge(
        odds_part,
        on=KEYS,
        how="left",
        validate="one_to_one",
    )

    if len(data) != len(xgb):
        raise ValueError("Validation fixture count changed.")

    actual = data["full_time_result"].to_numpy()

    if not set(actual).issubset(set(CLASSES)):
        raise ValueError("Unexpected outcome labels.")

    print(f"Aligned validation matches: {len(data):,}")

    results = []
    prediction_output = data[KEYS + ["full_time_result"]].copy()

    bookmaker_probability_arrays = []

    for bookmaker, columns in BOOKMAKERS.items():
        probabilities, valid = odds_to_probabilities(data, columns)

        count = int(valid.sum())
        coverage = 100 * count / len(data)

        print(
            f"{bookmaker:20s} "
            f"valid odds: {count:4d}/{len(data)} "
            f"({coverage:.1f}%)"
        )

        prediction_output[
            [f"{bookmaker}_H", f"{bookmaker}_D", f"{bookmaker}_A"]
        ] = probabilities

        if count:
            results.append(
                calculate_metrics(
                    bookmaker,
                    actual[valid],
                    probabilities[valid],
                    coverage,
                )
            )

        bookmaker_probability_arrays.append(probabilities)

    # Equal-weight consensus of available bookmakers.
    stacked = np.stack(bookmaker_probability_arrays, axis=0)

    available = np.isfinite(stacked).all(axis=2)
    bookmaker_count = available.sum(axis=0)

    probability_sum = np.nansum(stacked, axis=0)

    consensus = np.divide(
        probability_sum,
        bookmaker_count[:, None],
        out=np.full_like(probability_sum, np.nan),
        where=bookmaker_count[:, None] > 0,
    )

    # Use fixtures with at least two bookmakers.
    consensus_valid = bookmaker_count >= 2

    if not consensus_valid.all():
        print(
            "Warning: excluding fixtures with fewer than "
            "two available bookmakers from consensus evaluation."
        )

    consensus = normalize_probabilities(
        consensus[consensus_valid]
    )

    prediction_output["available_bookmakers"] = bookmaker_count

    prediction_output[
        ["consensus_H", "consensus_D", "consensus_A"]
    ] = np.nan

    prediction_output.loc[
        consensus_valid,
        ["consensus_H", "consensus_D", "consensus_A"],
    ] = consensus

    results.append(
        calculate_metrics(
            "Multi_bookmaker_consensus",
            actual[consensus_valid],
            consensus,
            100 * consensus_valid.mean(),
        )
    )

    # Evaluate machine-learning models.
    model_probabilities = {
        "Elo_Random_Forest": ["elo_H", "elo_D", "elo_A"],
        "XGBoost": ["xgb_H", "xgb_D", "xgb_A"],
        "Poisson": ["poisson_H", "poisson_D", "poisson_A"],
    }

    for model_name, columns in model_probabilities.items():
        probabilities = normalize_probabilities(
            data[columns].to_numpy(dtype=float)
        )

        prediction_output[
            [f"{model_name}_H", f"{model_name}_D", f"{model_name}_A"]
        ] = probabilities

        results.append(
            calculate_metrics(
                model_name,
                actual,
                probabilities,
                100.0,
            )
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    metrics = pd.DataFrame(results).sort_values(
        "log_loss", ascending=True
    )

    metrics_path = OUTPUT_DIR / "market_odds_comparison.csv"
    predictions_path = (
        OUTPUT_DIR / "market_odds_validation_predictions.csv"
    )

    metrics.to_csv(metrics_path, index=False)
    prediction_output.to_csv(predictions_path, index=False)

    print("\n" + "=" * 105)
    print("CORRECTED BOOKMAKER MARKET VS MACHINE LEARNING")
    print("=" * 105)

    display_columns = [
        "model",
        "matches",
        "coverage_percent",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "log_loss",
        "multiclass_brier",
        "draw_recall",
        "predicted_draws",
    ]

    print(
        metrics[display_columns].round(4).to_string(index=False)
    )

    print("\nAVERAGE BOOKMAKER COVERAGE PER MATCH")
    print(f"{bookmaker_count.mean():.2f} bookmakers")

    print("\nPROBABILITY CHECK")
    for model_name, columns in model_probabilities.items():
        row_sums = data[columns].sum(axis=1)
        print(
            f"{model_name}: "
            f"minimum row sum={row_sums.min():.6f}, "
            f"maximum row sum={row_sums.max():.6f}"
        )

    print("\nFiles saved:")
    print(metrics_path)
    print(predictions_path)


if __name__ == "__main__":
    main()
