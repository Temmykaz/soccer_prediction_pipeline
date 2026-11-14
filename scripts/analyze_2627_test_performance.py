
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT
    / "data/processed/modeling_independent/"
    "final_test_predictions.csv"
)

OUTPUT_FILE = (
    ROOT
    / "data/processed/modeling_independent/"
    "2627_test_performance.csv"
)

CLASSES = ["H", "D", "A"]


def main():
    print("=" * 65)
    print("2026/27 SEASON TEST PERFORMANCE")
    print("=" * 65)

    df = pd.read_csv(INPUT_FILE)

    df["match_date"] = pd.to_datetime(df["match_date"])

    # Select matches from the 2026/27 season.
    season = df[
        df["match_date"] >= "2026-08-01"
    ].copy()

    if season.empty:
        raise ValueError("No 2026/27 matches found.")

    probability_columns = [
        "probability_H",
        "probability_D",
        "probability_A",
    ]

    required = [
        "full_time_result",
        "predicted_result",
        *probability_columns,
    ]

    missing = [
        column for column in required
        if column not in season.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    y_true = season["full_time_result"]
    predictions = season["predicted_result"]

    probabilities = season[
        probability_columns
    ].to_numpy()

    if not set(y_true.unique()).issubset(CLASSES):
        raise ValueError("Unexpected actual result labels.")

    metrics = {
        "matches": len(season),
        "accuracy": accuracy_score(y_true, predictions),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, predictions
        ),
        "macro_f1": f1_score(
            y_true,
            predictions,
            labels=CLASSES,
            average="macro",
            zero_division=0,
        ),
        "log_loss": log_loss(
            y_true,
            probabilities[:, [2, 1, 0]],
            labels=["A", "D", "H"],
        ),
        "brier_score": np.mean(
            np.sum(
                (
                    probabilities
                    - pd.get_dummies(
                        pd.Categorical(
                            y_true,
                            categories=CLASSES,
                        )
                    ).to_numpy()
                ) ** 2,
                axis=1,
            )
        ),
    }

    print("\nSEASON PERIOD")
    print("Matches:", metrics["matches"])
    print("From:", season["match_date"].min().date())
    print("To:", season["match_date"].max().date())

    print("\nACTUAL RESULTS")
    print(y_true.value_counts().reindex(CLASSES, fill_value=0))

    print("\nMODEL METRICS")

    for name, value in metrics.items():
        if name != "matches":
            print(f"{name}: {value:.4f}")

    print("\nCONFUSION MATRIX (H, D, A)")
    print(confusion_matrix(
        y_true,
        predictions,
        labels=CLASSES,
    ))

    print("\nCLASSIFICATION REPORT")
    print(classification_report(
        y_true,
        predictions,
        labels=CLASSES,
        zero_division=0,
    ))

    print("\nAVERAGE PREDICTED PROBABILITIES")
    for index, label in enumerate(CLASSES):
        print(
            f"{label}: "
            f"{probabilities[:, index].mean():.4f}"
        )

    season.to_csv(OUTPUT_FILE, index=False)

    print("\nSeason analysis saved to:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
