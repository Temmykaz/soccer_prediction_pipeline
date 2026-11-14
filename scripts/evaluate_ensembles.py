
from pathlib import Path
from itertools import product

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


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "modeling"
EVALUATION_DIR = PROJECT_ROOT / "models" / "evaluation"

FILES = {
    "elo_rf": DATA_DIR / "elo_random_forest_validation_probabilities.csv",
    "xgboost": EVALUATION_DIR / "xgboost_validation_predictions.csv",
    "poisson": EVALUATION_DIR / "poisson_validation_predictions.csv",
}

CLASS_ORDER = ["H", "D", "A"]

MATCH_KEYS = ["match_date", "home_team", "away_team"]

PROBABILITY_COLUMNS = {
    "elo_rf": [
        "probability_H",
        "probability_D",
        "probability_A",
    ],
    "xgboost": [
        "probability_H",
        "probability_D",
        "probability_A",
    ],
    "poisson": [
        "home_win_probability",
        "draw_probability",
        "away_win_probability",
    ],
}


def load_predictions():
    datasets = {}

    for name, path in FILES.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing file: {path}")

        df = pd.read_csv(path)

        required = MATCH_KEYS + PROBABILITY_COLUMNS[name]

        if name == "elo_rf":
            required.append("full_time_result")
        elif name == "xgboost":
            required.append("full_time_result")
        else:
            required.append("actual_result")

        missing = [column for column in required if column not in df]

        if missing:
            raise ValueError(f"{name} is missing columns: {missing}")

        if df.duplicated(MATCH_KEYS).any():
            raise ValueError(f"Duplicate matches found in {name}")

        actual_column = (
            "actual_result" if name == "poisson" else "full_time_result"
        )

        output = df[MATCH_KEYS].copy()
        output[f"{name}_actual"] = df[actual_column].values

        for outcome, column in zip(
            CLASS_ORDER,
            PROBABILITY_COLUMNS[name],
        ):
            output[f"{name}_{outcome}"] = df[column].values

        datasets[name] = output

    # Use Elo RF as the reference validation fixture list.
    combined = datasets["elo_rf"].copy()

    for name in ["xgboost", "poisson"]:
        other = datasets[name]

        combined = combined.merge(
            other,
            on=MATCH_KEYS,
            how="inner",
            validate="one_to_one",
        )

    if len(combined) != 819:
        raise ValueError(
            f"Expected 819 shared matches, found {len(combined)}"
        )

    actual_columns = [
        "elo_rf_actual",
        "xgboost_actual",
        "poisson_actual",
    ]

    for column in actual_columns:
        if not combined[column].equals(combined[actual_columns[0]]):
            raise ValueError(
                f"Actual results do not match across files: {column}"
            )

    combined["actual_result"] = combined["elo_rf_actual"]

    return combined


def get_probabilities(df, model):
    return df[
        [f"{model}_H", f"{model}_D", f"{model}_A"]
    ].to_numpy()


def calculate_metrics(y_true, probabilities):
    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite probabilities detected.")

    if (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("Probabilities outside the range [0, 1].")

    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("Probabilities do not sum to 1.")

    predictions = np.array(CLASS_ORDER)[
        np.argmax(probabilities, axis=1)
    ]

    # sklearn expects lexicographical class order: A, D, H.
    log_loss_probabilities = probabilities[:, [2, 1, 0]]

    draw_precision = precision_score(
        y_true,
        predictions,
        labels=["D"],
        average="micro",
        zero_division=0,
    )

    draw_recall = recall_score(
        y_true,
        predictions,
        labels=["D"],
        average="micro",
        zero_division=0,
    )

    actual_one_hot = np.column_stack([
        (y_true == outcome).astype(int)
        for outcome in CLASS_ORDER
    ])

    brier = np.mean(
        np.sum((probabilities - actual_one_hot) ** 2, axis=1)
    )

    return {
        "accuracy": accuracy_score(y_true, predictions),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, predictions
        ),
        "macro_f1": f1_score(
            y_true,
            predictions,
            labels=CLASS_ORDER,
            average="macro",
            zero_division=0,
        ),
        "log_loss": log_loss(
            y_true,
            log_loss_probabilities,
            labels=["A", "D", "H"],
        ),
        "brier_score": brier,
        "draw_precision": draw_precision,
        "draw_recall": draw_recall,
        "predicted_draws": int((predictions == "D").sum()),
    }


def main():
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading and aligning model predictions...")

    df = load_predictions()
    y_true = df["actual_result"].to_numpy()

    print(f"Shared validation matches: {len(df)}")

    probability_sets = {
        name: get_probabilities(df, name)
        for name in ["elo_rf", "xgboost", "poisson"]
    }

    results = []

    # Evaluate individual models.
    for name, probabilities in probability_sets.items():
        metrics = calculate_metrics(y_true, probabilities)
        metrics["model"] = name
        metrics["weights"] = name
        results.append(metrics)

    # Equal-weight ensemble.
    equal_probabilities = np.mean(
        list(probability_sets.values()),
        axis=0,
    )

    equal_metrics = calculate_metrics(y_true, equal_probabilities)
    equal_metrics["model"] = "equal_weight_ensemble"
    equal_metrics["weights"] = "1/3 each"
    results.append(equal_metrics)

    # Explore combinations in 10% weight increments.
    # All weights are chosen using validation data only.
    weight_combinations = []

    for a, b, c in product(range(11), repeat=3):
        if a + b + c == 10:
            weight_combinations.append(
                (a / 10, b / 10, c / 10)
            )

    for w_elo, w_xgb, w_poisson in weight_combinations:
        probabilities = (
            w_elo * probability_sets["elo_rf"]
            + w_xgb * probability_sets["xgboost"]
            + w_poisson * probability_sets["poisson"]
        )

        metrics = calculate_metrics(y_true, probabilities)

        metrics["model"] = "weighted_ensemble"
        metrics["weights"] = (
            f"Elo={w_elo:.1f}, "
            f"XGB={w_xgb:.1f}, "
            f"Poisson={w_poisson:.1f}"
        )

        results.append(metrics)

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        ["log_loss", "brier_score"],
        ascending=True,
    )

    results_path = EVALUATION_DIR / "ensemble_weight_search.csv"
    results_df.to_csv(results_path, index=False)

    # Save the best validation log-loss combination.
    best = results_df.iloc[0]

    best_weights = [
        float(part.split("=")[1])
        for part in best["weights"].split(", ")
    ]

    best_probabilities = (
        best_weights[0] * probability_sets["elo_rf"]
        + best_weights[1] * probability_sets["xgboost"]
        + best_weights[2] * probability_sets["poisson"]
    )

    predictions_output = df[MATCH_KEYS + ["actual_result"]].copy()

    for index, outcome in enumerate(CLASS_ORDER):
        predictions_output[f"ensemble_probability_{outcome}"] = (
            best_probabilities[:, index]
        )

    predictions_output["ensemble_prediction"] = np.array(CLASS_ORDER)[
        np.argmax(best_probabilities, axis=1)
    ]

    predictions_path = (
        EVALUATION_DIR / "best_ensemble_validation_predictions.csv"
    )

    predictions_output.to_csv(predictions_path, index=False)

    print("\n" + "=" * 85)
    print("INDIVIDUAL MODEL AND EQUAL-WEIGHT RESULTS")
    print("=" * 85)

    display_columns = [
        "model",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "log_loss",
        "brier_score",
        "draw_precision",
        "draw_recall",
        "predicted_draws",
    ]

    individual = results_df[
        results_df["model"].isin(
            [
                "elo_rf",
                "xgboost",
                "poisson",
                "equal_weight_ensemble",
            ]
        )
    ]

    print(
        individual[display_columns]
        .sort_values("log_loss")
        .round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 85)
    print("TOP 10 WEIGHTED ENSEMBLES BY LOG LOSS")
    print("=" * 85)

    weighted = results_df[
        results_df["model"] == "weighted_ensemble"
    ]

    print(
        weighted.head(10)[
            ["weights", *display_columns[1:]]
        ].round(4).to_string(index=False)
    )

    print("\n" + "=" * 85)
    print("TOP 10 WEIGHTED ENSEMBLES BY MACRO F1")
    print("=" * 85)

    print(
        weighted.sort_values(
            ["macro_f1", "log_loss"],
            ascending=[False, True],
        ).head(10)[
            ["weights", *display_columns[1:]]
        ].round(4).to_string(index=False)
    )

    print("\n" + "=" * 85)
    print("BEST VALIDATION LOG-LOSS COMBINATION")
    print("=" * 85)

    print("Weights:", best["weights"])

    for metric in display_columns[1:]:
        print(f"{metric}: {best[metric]:.4f}")

    print("\nSaved files:")
    print(results_path)
    print(predictions_path)

    print("\nEnsemble experiment completed.")


if __name__ == "__main__":
    main()
