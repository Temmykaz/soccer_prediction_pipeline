
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed" / "modeling"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = MODEL_DIR / "evaluation"

LABELS = ["H", "D", "A"]
DRAW_THRESHOLD = 0.350


def main():
    print("Loading test dataset...")

    test = pd.read_csv(DATA_DIR / "test.csv")
    y_true = test["full_time_result"].to_numpy()

    print("Loading Random Forest model...")

    model = joblib.load(MODEL_DIR / "random_forest.joblib")

    feature_columns = list(model.feature_names_in_)
    X_test = test[feature_columns]

    probabilities = model.predict_proba(X_test)
    classes = list(model.classes_)

    draw_index = classes.index("D")
    home_index = classes.index("H")
    away_index = classes.index("A")

    # Original Random Forest predictions.
    standard_predictions = model.predict(X_test)

    # Apply the fixed threshold selected on validation data.
    non_draw_indices = [home_index, away_index]

    non_draw_choice = np.argmax(
        probabilities[:, non_draw_indices],
        axis=1,
    )

    threshold_predictions = np.array(
        ["H", "A"]
    )[non_draw_choice]

    threshold_predictions[
        probabilities[:, draw_index] >= DRAW_THRESHOLD
    ] = "D"

    print("\n" + "=" * 70)
    print("FINAL TEST SET COMPARISON")
    print("=" * 70)

    for name, predictions in [
        ("Standard Random Forest", standard_predictions),
        ("Random Forest with draw threshold", threshold_predictions),
    ]:
        print(f"\n{name}")

        print(
            f"Accuracy:           "
            f"{accuracy_score(y_true, predictions):.4f}"
        )

        print(
            f"Balanced accuracy:  "
            f"{balanced_accuracy_score(y_true, predictions):.4f}"
        )

        print(
            f"Macro F1:           "
            f"{f1_score(y_true, predictions, labels=LABELS, average='macro', zero_division=0):.4f}"
        )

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

        print(
            confusion_matrix(
                y_true,
                predictions,
                labels=LABELS,
            )
        )

    # Save both sets of predictions for auditing.
    output = test[
        ["match_date", "home_team", "away_team", "full_time_result"]
    ].copy()

    output["standard_prediction"] = standard_predictions
    output["threshold_prediction"] = threshold_predictions
    output["draw_probability"] = probabilities[:, draw_index]

    output_path = OUTPUT_DIR / "draw_threshold_test_predictions.csv"

    output.to_csv(output_path, index=False)

    print(f"\nPredictions saved to: {output_path}")
    print("\nFinal test comparison completed.")


if __name__ == "__main__":
    main()
