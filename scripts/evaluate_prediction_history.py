from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    classification_report,
)


HISTORY_FILE = Path("data/predictions/prediction_history.csv")
OUTPUT_DIR = Path("models/evaluation")

CLASSES = ["H", "D", "A"]

PROBABILITY_COLUMNS = {
    "Market": [
        "market_home_probability",
        "market_draw_probability",
        "market_away_probability",
    ],
    "Hybrid model": [
        "logistic_home_probability",
        "logistic_draw_probability",
        "logistic_away_probability",
    ],
}


def multiclass_brier_score(y_true, probabilities):
    actual = np.column_stack([
        (y_true == outcome).astype(int)
        for outcome in CLASSES
    ])

    return np.mean(np.sum((probabilities - actual) ** 2, axis=1))


def evaluate_probabilities(name, y_true, probabilities):
    predictions = np.array(CLASSES)[np.argmax(probabilities, axis=1)]

    print(f"\n{'=' * 65}")
    print(name.upper())
    print("=" * 65)

    print(f"Accuracy:          {accuracy_score(y_true, predictions):.4f}")
    print(f"Balanced accuracy: {balanced_accuracy_score(y_true, predictions):.4f}")
    print(f"Macro F1:          {f1_score(y_true, predictions, labels=CLASSES, average='macro', zero_division=0):.4f}")
    print(f"Log loss:          {log_loss(y_true, probabilities, labels=CLASSES):.4f}")
    print(f"Brier score:       {multiclass_brier_score(y_true, probabilities):.4f}")

    print("\nConfusion matrix (actual rows, predicted columns):")
    print(pd.DataFrame(
        confusion_matrix(y_true, predictions, labels=CLASSES),
        index=[f"Actual {c}" for c in CLASSES],
        columns=[f"Predicted {c}" for c in CLASSES],
    ))

    print("\nClassification report:")
    print(classification_report(
        y_true,
        predictions,
        labels=CLASSES,
        zero_division=0,
    ))

    return {
        "model": name,
        "accuracy": accuracy_score(y_true, predictions),
        "balanced_accuracy": balanced_accuracy_score(y_true, predictions),
        "macro_f1": f1_score(
            y_true, predictions, labels=CLASSES,
            average="macro", zero_division=0
        ),
        "log_loss": log_loss(y_true, probabilities, labels=CLASSES),
        "brier_score": multiclass_brier_score(y_true, probabilities),
        "matches": len(y_true),
    }


def main():
    print("=" * 65)
    print("SOCCER PREDICTION PERFORMANCE EVALUATION")
    print("=" * 65)

    if not HISTORY_FILE.exists():
        raise FileNotFoundError(f"Missing prediction history: {HISTORY_FILE}")

    history = pd.read_csv(HISTORY_FILE)

    settled = history[
        history["settlement_status"].eq("SETTLED")
    ].copy()

    print(f"\nRecorded predictions: {len(history)}")
    print(f"Settled predictions:  {len(settled)}")
    print(f"Pending predictions:   {len(history) - len(settled)}")

    if settled.empty:
        print(
            "\nNo completed predictions are available yet.\n"
            "Evaluation will become possible after matches are settled."
        )
        return

    if settled["actual_result"].isna().any():
        raise ValueError("Settled predictions contain missing actual results.")

    y_true = settled["actual_result"].astype(str).to_numpy()

    if not set(y_true).issubset(set(CLASSES)):
        raise ValueError("Unexpected actual result labels found.")

    summaries = []

    for name, columns in PROBABILITY_COLUMNS.items():
        missing = [c for c in columns if c not in settled.columns]

        if missing:
            raise ValueError(f"{name} is missing probability columns: {missing}")

        probabilities = settled[columns].to_numpy(dtype=float)

        if not np.isfinite(probabilities).all():
            raise ValueError(f"{name} contains invalid probability values.")

        if (probabilities < 0).any() or (probabilities > 1).any():
            raise ValueError(
                f"{name} probabilities must be between 0 and 1."
            )

        if not np.allclose(probabilities.sum(axis=1), 1.0, atol=0.01):
            raise ValueError(
                f"{name} probabilities do not sum to approximately 1."
            )

        summaries.append(
            evaluate_probabilities(name, y_true, probabilities)
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary = pd.DataFrame(summaries)
    output_file = OUTPUT_DIR / "prediction_history_metrics.csv"
    summary.to_csv(output_file, index=False)

    print("\n" + "=" * 65)
    print("MODEL COMPARISON")
    print("=" * 65)
    print(summary.round(4).to_string(index=False))
    print(f"\nMetrics saved to: {output_file.resolve()}")


if __name__ == "__main__":
    main()
