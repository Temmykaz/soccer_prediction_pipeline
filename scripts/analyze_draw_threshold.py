
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed" / "modeling"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = MODEL_DIR / "evaluation"

LABELS = ["H", "D", "A"]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading validation dataset...")

    validation = pd.read_csv(DATA_DIR / "validation.csv")

    y_true = validation["full_time_result"].to_numpy()

    print("Loading Random Forest model...")

    model = joblib.load(MODEL_DIR / "random_forest.joblib")

    feature_columns = list(model.feature_names_in_)
    X_validation = validation[feature_columns]

    probabilities = model.predict_proba(X_validation)
    classes = list(model.classes_)

    draw_index = classes.index("D")
    home_index = classes.index("H")
    away_index = classes.index("A")

    non_draw_indices = [home_index, away_index]

    # Standard model predictions.
    baseline_predictions = model.predict(X_validation)

    baseline_f1 = f1_score(
        y_true,
        baseline_predictions,
        labels=LABELS,
        average="macro",
        zero_division=0,
    )

    print(f"\nBaseline Macro F1: {baseline_f1:.4f}")

    results = []

    thresholds = np.arange(0.20, 0.501, 0.025)

    for threshold in thresholds:

        # Select the most likely non-draw outcome.
        non_draw_choice = np.argmax(
            probabilities[:, non_draw_indices],
            axis=1,
        )

        predictions = np.array(
            ["H", "A"]
        )[non_draw_choice]

        # Predict a draw whenever its probability
        # reaches the selected threshold.
        predictions[
            probabilities[:, draw_index] >= threshold
        ] = "D"

        macro_f1 = f1_score(
            y_true,
            predictions,
            labels=LABELS,
            average="macro",
            zero_division=0,
        )

        accuracy = accuracy_score(y_true, predictions)

        balanced_accuracy = balanced_accuracy_score(
            y_true,
            predictions,
        )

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

        results.append({
            "draw_threshold": round(float(threshold), 3),
            "accuracy": accuracy,
            "balanced_accuracy": balanced_accuracy,
            "macro_f1": macro_f1,
            "draw_precision": draw_precision,
            "draw_recall": draw_recall,
        })

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "macro_f1",
        ascending=False,
    )

    output_path = OUTPUT_DIR / "draw_threshold_results.csv"

    results_df.to_csv(output_path, index=False)

    print("\n" + "=" * 75)
    print("DRAW THRESHOLD RESULTS")
    print("=" * 75)

    print(
        results_df.to_string(
            index=False,
            formatters={
                "accuracy": "{:.4f}".format,
                "balanced_accuracy": "{:.4f}".format,
                "macro_f1": "{:.4f}".format,
                "draw_precision": "{:.4f}".format,
                "draw_recall": "{:.4f}".format,
            },
        )
    )

    best = results_df.iloc[0]

    print("\nBest threshold:")
    print(f"Draw threshold: {best['draw_threshold']:.3f}")
    print(f"Macro F1:       {best['macro_f1']:.4f}")
    print(f"Accuracy:       {best['accuracy']:.4f}")
    print(f"Draw precision: {best['draw_precision']:.4f}")
    print(f"Draw recall:    {best['draw_recall']:.4f}")

    # Show the confusion matrix for the best threshold.
    threshold = best["draw_threshold"]

    non_draw_choice = np.argmax(
        probabilities[:, non_draw_indices],
        axis=1,
    )

    best_predictions = np.array(
        ["H", "A"]
    )[non_draw_choice]

    best_predictions[
        probabilities[:, draw_index] >= threshold
    ] = "D"

    matrix = confusion_matrix(
        y_true,
        best_predictions,
        labels=LABELS,
    )

    print("\nBest-threshold confusion matrix:")
    print("Rows = actual; columns = predicted")
    print(matrix.tolist())

    print(f"\nResults saved to: {output_path}")
    print("\nExperiment completed.")


if __name__ == "__main__":
    main()
