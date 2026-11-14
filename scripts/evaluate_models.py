
import json
from pathlib import Path

import joblib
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

TEST_FILE = ROOT / "data" / "processed" / "modeling" / "test.csv"
MODEL_DIR = ROOT / "models"

OUTPUT_DIR = MODEL_DIR / "evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAMES = [
    "logistic_regression",
    "random_forest",
]

LABEL_ORDER = ["H", "D", "A"]


def main():
    print("Loading test dataset...")

    test_data = pd.read_csv(TEST_FILE)

    y_test = test_data["full_time_result"]

    print(f"Test matches: {len(test_data)}")

    all_results = {}

    for model_name in MODEL_NAMES:
        print(f"\nEvaluating {model_name}...")

        model_path = MODEL_DIR / f"{model_name}.joblib"
        model = joblib.load(model_path)

        feature_columns = list(model.feature_names_in_)

        missing_columns = [
            col for col in feature_columns
            if col not in test_data.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing predictor columns: {missing_columns}"
            )

        X_test = test_data[feature_columns]

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)

        accuracy = accuracy_score(y_test, predictions)
        balanced_accuracy = balanced_accuracy_score(
            y_test, predictions
        )
        macro_f1 = f1_score(
            y_test,
            predictions,
            labels=LABEL_ORDER,
            average="macro",
            zero_division=0,
        )

        model_classes = list(model.classes_)

        loss = log_loss(
            y_test,
            probabilities,
            labels=model_classes,
        )

        report = classification_report(
            y_test,
            predictions,
            labels=LABEL_ORDER,
            target_names=LABEL_ORDER,
            output_dict=True,
            zero_division=0,
        )

        matrix = confusion_matrix(
            y_test,
            predictions,
            labels=LABEL_ORDER,
        )

        print("\n" + "=" * 55)
        print(model_name.upper())
        print("=" * 55)

        print(f"Accuracy:          {accuracy:.4f}")
        print(f"Balanced accuracy: {balanced_accuracy:.4f}")
        print(f"Macro F1:          {macro_f1:.4f}")
        print(f"Log loss:          {loss:.4f}")

        print("\nClassification report:")
        print(
            classification_report(
                y_test,
                predictions,
                labels=LABEL_ORDER,
                target_names=LABEL_ORDER,
                zero_division=0,
            )
        )

        print("Confusion matrix (rows=actual, columns=predicted):")
        print(matrix.tolist())

        all_results[model_name] = {
            "accuracy": float(accuracy),
            "balanced_accuracy": float(balanced_accuracy),
            "macro_f1": float(macro_f1),
            "log_loss": float(loss),
            "classification_report": report,
            "confusion_matrix": matrix.tolist(),
            "labels": LABEL_ORDER,
        }

        prediction_data = test_data[
            ["match_date", "home_team", "away_team"]
        ].copy()

        prediction_data["actual_result"] = y_test
        prediction_data["predicted_result"] = predictions

        for index, class_name in enumerate(model_classes):
            prediction_data[
                f"probability_{class_name}"
            ] = probabilities[:, index]

        prediction_file = (
            OUTPUT_DIR / f"{model_name}_test_predictions.csv"
        )

        prediction_data.to_csv(
            prediction_file,
            index=False,
        )

        print(f"Predictions saved: {prediction_file}")

    results_file = OUTPUT_DIR / "test_metrics.json"

    with open(results_file, "w", encoding="utf-8") as file:
        json.dump(all_results, file, indent=4)

    print("\n" + "=" * 55)
    print("FINAL TEST MODEL COMPARISON")
    print("=" * 55)

    for name, result in all_results.items():
        print(
            f"{name}: "
            f"Accuracy={result['accuracy']:.4f}, "
            f"Balanced Accuracy={result['balanced_accuracy']:.4f}, "
            f"Macro F1={result['macro_f1']:.4f}, "
            f"Log Loss={result['log_loss']:.4f}"
        )

    print(f"\nEvaluation completed.")
    print(f"Results saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
