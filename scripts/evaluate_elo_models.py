
from pathlib import Path
import json

import joblib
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

DATA_DIR = ROOT / "data" / "processed" / "modeling"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = MODEL_DIR / "evaluation"

TARGET = "full_time_result"
LABELS = ["H", "D", "A"]

MODEL_FILES = {
    "original_logistic_regression": "logistic_regression.joblib",
    "original_random_forest": "random_forest.joblib",
    "elo_logistic_regression": "elo_logistic_regression.joblib",
    "elo_random_forest": "elo_random_forest.joblib",
}


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading untouched test dataset...")
    test = pd.read_csv(DATA_DIR / "test.csv")

    y_true = test[TARGET].to_numpy()

    all_metrics = {}
    all_predictions = {}

    for name, filename in MODEL_FILES.items():
        print(f"\nLoading {name}...")

        model = joblib.load(MODEL_DIR / filename)

        feature_columns = list(model.feature_names_in_)

        missing = [
            column for column in feature_columns
            if column not in test.columns
        ]

        if missing:
            raise ValueError(
                f"{name} requires missing features: {missing}"
            )

        X_test = test[feature_columns]

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)

        metrics = {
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
                    labels=LABELS,
                    average="macro",
                    zero_division=0,
                )
            ),
            "log_loss": float(
                log_loss(
                    y_true,
                    probabilities,
                    labels=model.classes_,
                )
            ),
            "confusion_matrix": confusion_matrix(
                y_true,
                predictions,
                labels=LABELS,
            ).tolist(),
            "classification_report": classification_report(
                y_true,
                predictions,
                labels=LABELS,
                output_dict=True,
                zero_division=0,
            ),
        }

        all_metrics[name] = metrics
        all_predictions[name] = predictions

        print(f"Predictors: {len(feature_columns)}")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(
            f"Balanced accuracy: "
            f"{metrics['balanced_accuracy']:.4f}"
        )
        print(f"Macro F1: {metrics['macro_f1']:.4f}")
        print(f"Log loss: {metrics['log_loss']:.4f}")

        print("\nClassification report:")

        print(
            classification_report(
                y_true,
                predictions,
                labels=LABELS,
                zero_division=0,
            )
        )

        print("Confusion matrix (rows=actual, columns=predicted):")
        print(metrics["confusion_matrix"])

    # Save all four models' test predictions.
    prediction_output = test[
        ["match_date", "home_team", "away_team", TARGET]
    ].copy()

    for name, predictions in all_predictions.items():
        prediction_output[f"{name}_prediction"] = predictions

    prediction_path = (
        OUTPUT_DIR / "elo_comparison_test_predictions.csv"
    )

    prediction_output.to_csv(
        prediction_path,
        index=False,
    )

    # Save final metrics.
    metrics_path = (
        OUTPUT_DIR / "elo_comparison_test_metrics.json"
    )

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(all_metrics, file, indent=4)

    print("\n" + "=" * 70)
    print("FINAL UNSEEN TEST COMPARISON")
    print("=" * 70)

    for name, metrics in all_metrics.items():
        print(
            f"{name}: "
            f"Accuracy={metrics['accuracy']:.4f}, "
            f"Balanced Accuracy={metrics['balanced_accuracy']:.4f}, "
            f"Macro F1={metrics['macro_f1']:.4f}, "
            f"Log Loss={metrics['log_loss']:.4f}"
        )

    print("\nEvaluation completed.")
    print(f"Metrics saved to: {metrics_path}")
    print(f"Predictions saved to: {prediction_path}")


if __name__ == "__main__":
    main()
