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

DATA_DIR = ROOT / "data/processed/modeling_independent"
MODEL_PATH = ROOT / "models/football_only_random_forest.joblib"

TRAIN_FILE = DATA_DIR / "train.csv"
TEST_FILE = DATA_DIR / "test.csv"

OUTPUT_FILE = DATA_DIR / "final_test_predictions.csv"
METRICS_FILE = ROOT / "models/football_only_final_test_metrics.json"

CLASS_LABELS = ["H", "D", "A"]
SKLEARN_LABELS = ["A", "D", "H"]


def aligned_probabilities(model, X):
    raw = model.predict_proba(X)

    aligned = np.zeros(
        (len(X), len(CLASS_LABELS)),
        dtype=float,
    )

    for index, label in enumerate(model.classes_):
        aligned[:, CLASS_LABELS.index(label)] = raw[:, index]

    return aligned


def calculate_metrics(y_true, predictions, probabilities):
    # Convert H/D/A columns into sklearn's A/D/H ordering.
    ordered_probabilities = probabilities[:, [2, 1, 0]]

    return {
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
                labels=CLASS_LABELS,
                average="macro",
                zero_division=0,
            )
        ),
        "log_loss": float(
            log_loss(
                y_true,
                ordered_probabilities,
                labels=SKLEARN_LABELS,
            )
        ),
        "multiclass_brier_score": float(
            np.mean(
                np.sum(
                    (
                        probabilities
                        - pd.get_dummies(
                            pd.Categorical(
                                y_true,
                                categories=CLASS_LABELS,
                            )
                        ).to_numpy()
                    ) ** 2,
                    axis=1,
                )
            )
        ),
        "confusion_matrix": confusion_matrix(
            y_true,
            predictions,
            labels=CLASS_LABELS,
        ).tolist(),
    }


def main():
    print("=" * 65)
    print("FINAL OUT-OF-TIME MODEL EVALUATION")
    print("=" * 65)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    bundle = joblib.load(MODEL_PATH)

    model = bundle["model"]
    feature_columns = bundle["feature_columns"]

    train = pd.read_csv(TRAIN_FILE)
    test = pd.read_csv(TEST_FILE)

    if test.empty:
        raise ValueError("Final test dataset is empty.")

    missing = [
        column for column in feature_columns + ["full_time_result"]
        if column not in test.columns
    ]

    if missing:
        raise ValueError(f"Missing test columns: {missing}")

    X_test = test[feature_columns]
    y_test = test["full_time_result"]

    if not set(y_test.unique()).issubset(CLASS_LABELS):
        raise ValueError("Unexpected test outcome labels.")

    predictions = model.predict(X_test)
    probabilities = aligned_probabilities(model, X_test)

    model_metrics = calculate_metrics(
        y_test,
        predictions,
        probabilities,
    )

    # Baseline: training-set outcome frequencies.
    training_priors = (
        train["full_time_result"]
        .value_counts(normalize=True)
        .reindex(CLASS_LABELS, fill_value=0)
        .to_numpy()
    )

    baseline_probabilities = np.tile(
        training_priors,
        (len(test), 1),
    )

    baseline_predictions = np.array(
        [CLASS_LABELS[index] for index in
         np.argmax(baseline_probabilities, axis=1)]
    )

    baseline_metrics = calculate_metrics(
        y_test,
        baseline_predictions,
        baseline_probabilities,
    )

    print("\nTEST PERIOD")
    print("Matches:", len(test))
    print("From:", test["match_date"].min())
    print("To:", test["match_date"].max())

    print("\nActual outcome distribution:")
    print(y_test.value_counts().reindex(CLASS_LABELS))

    for name, metrics in [
        ("Random Forest", model_metrics),
        ("Training-frequency baseline", baseline_metrics),
    ]:
        print("\n" + "-" * 55)
        print(name)
        print("-" * 55)

        for metric in [
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "log_loss",
            "multiclass_brier_score",
        ]:
            print(f"{metric}: {metrics[metric]:.4f}")

        print("\nConfusion matrix (H, D, A):")
        print(metrics["confusion_matrix"])

    print("\nRandom Forest classification report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=CLASS_LABELS,
            zero_division=0,
        )
    )

    output = test[
        ["match_date", "home_team", "away_team", "full_time_result"]
    ].copy()

    output["predicted_result"] = predictions

    for index, label in enumerate(CLASS_LABELS):
        output[f"probability_{label}"] = probabilities[:, index]

    output.to_csv(OUTPUT_FILE, index=False)

    results = {
        "model": "football_only_random_forest",
        "test_matches": len(test),
        "test_start": str(test["match_date"].min()),
        "test_end": str(test["match_date"].max()),
        "class_order": CLASS_LABELS,
        "random_forest": model_metrics,
        "training_frequency_baseline": baseline_metrics,
    }

    with open(METRICS_FILE, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print("\nEvaluation completed.")
    print("Predictions saved to:", OUTPUT_FILE)
    print("Metrics saved to:", METRICS_FILE)


if __name__ == "__main__":
    main()