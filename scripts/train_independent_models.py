from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data/processed/modeling_independent"
MODEL_DIR = ROOT / "models"

TARGET = "full_time_result"

CLASS_LABELS = ["H", "D", "A"]

CATEGORICAL_COLUMNS = [
    "home_team",
    "away_team",
]

ELO_COLUMNS = [
    "home_team_elo",
    "away_team_elo",
    "elo_difference",
]


def build_preprocessor(numeric_columns, scale_numeric=True):
    numeric_transformer = (
        StandardScaler() if scale_numeric else "passthrough"
    )

    return ColumnTransformer(
        transformers=[
            (
                "teams",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_COLUMNS,
            ),
            (
                "numeric",
                numeric_transformer,
                numeric_columns,
            ),
        ]
    )


def get_aligned_probabilities(model, X):
    raw_probabilities = model.predict_proba(X)

    aligned = np.zeros(
        (len(X), len(CLASS_LABELS)),
        dtype=float,
    )

    for index, label in enumerate(model.classes_):
        target_index = CLASS_LABELS.index(label)
        aligned[:, target_index] = raw_probabilities[:, index]

    return aligned


def evaluate_model(name, model, X, y):
    predictions = model.predict(X)

    probabilities = get_aligned_probabilities(model, X)

    metrics = {
        "accuracy": float(
            accuracy_score(y, predictions)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y, predictions)
        ),
        "macro_f1": float(
            f1_score(
                y,
                predictions,
                labels=CLASS_LABELS,
                average="macro",
                zero_division=0,
            )
        ),
        "log_loss": float(
            log_loss(
                y,
                probabilities[:, [2, 1, 0]],
                labels=["A", "D", "H"],
            )
        ),
        "confusion_matrix": confusion_matrix(
            y,
            predictions,
            labels=CLASS_LABELS,
        ).tolist(),
    }

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    for metric in [
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "log_loss",
    ]:
        print(f"{metric}: {metrics[metric]:.4f}")

    print("\nClassification report:")

    print(
        classification_report(
            y,
            predictions,
            labels=CLASS_LABELS,
            zero_division=0,
        )
    )

    print("Confusion matrix (actual rows, predicted columns):")
    print(metrics["confusion_matrix"])

    return metrics, predictions, probabilities


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("MARKET-INDEPENDENT MODEL TRAINING")
    print("=" * 60)

    train = pd.read_csv(DATA_DIR / "train.csv")
    validation = pd.read_csv(DATA_DIR / "validation.csv")

    if train.empty or validation.empty:
        raise ValueError("Training or validation data is empty.")

    excluded = {
        "match_date",
        TARGET,
    }

    feature_columns = [
        column
        for column in train.columns
        if column not in excluded
    ]

    if len(feature_columns) != 39:
        raise ValueError(
            f"Expected 39 predictors, found {len(feature_columns)}"
        )

    forbidden_columns = [
        column for column in feature_columns
        if "market" in column.lower() or "odds" in column.lower()
    ]

    if forbidden_columns:
        raise ValueError(
            f"Market-related predictors detected: {forbidden_columns}"
        )

    for column in feature_columns + [TARGET]:
        if column not in validation.columns:
            raise ValueError(
                f"Validation dataset missing column: {column}"
            )

    if not set(train[TARGET].unique()).issubset(CLASS_LABELS):
        raise ValueError("Unexpected training outcome labels.")

    if not set(validation[TARGET].unique()).issubset(CLASS_LABELS):
        raise ValueError("Unexpected validation outcome labels.")

    numeric_columns = [
        column for column in feature_columns
        if column not in CATEGORICAL_COLUMNS
    ]

    X_train = train[feature_columns]
    y_train = train[TARGET]

    X_validation = validation[feature_columns]
    y_validation = validation[TARGET]

    print("\nTraining matches:", len(train))
    print("Validation matches:", len(validation))
    print("Predictors:", len(feature_columns))
    print("Numeric predictors:", len(numeric_columns))
    print("Categorical predictors:", len(CATEGORICAL_COLUMNS))

    print("\nTraining outcome distribution:")
    print(y_train.value_counts())

    models = {
        "football_only_logistic_regression": Pipeline(
            steps=[
                (
                    "preprocessor",
                    build_preprocessor(numeric_columns),
                ),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),

        "football_only_random_forest": Pipeline(
            steps=[
                (
                    "preprocessor",
                    build_preprocessor(
                        numeric_columns,
                        scale_numeric=False,
                    ),
                ),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=400,
                        min_samples_leaf=5,
                        class_weight="balanced_subsample",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    all_metrics = {}
    prediction_output = validation[
        ["match_date", "home_team", "away_team", TARGET]
    ].copy()

    for name, model in models.items():
        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        metrics, predictions, probabilities = evaluate_model(
            name,
            model,
            X_validation,
            y_validation,
        )

        all_metrics[name] = metrics

        prediction_output[f"{name}_prediction"] = predictions

        for index, label in enumerate(CLASS_LABELS):
            prediction_output[
                f"{name}_probability_{label}"
            ] = probabilities[:, index]

        model_path = MODEL_DIR / f"{name}.joblib"

        joblib.dump(
            {
                "model": model,
                "feature_columns": feature_columns,
                "class_order": CLASS_LABELS,
            },
            model_path,
        )

        print("\nSaved model:", model_path)

    prediction_path = (
        DATA_DIR / "validation_predictions.csv"
    )

    prediction_output.to_csv(
        prediction_path,
        index=False,
    )

    metrics_path = (
        MODEL_DIR / "football_only_validation_metrics.json"
    )

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(all_metrics, file, indent=4)

    print("\n" + "=" * 60)
    print("VALIDATION MODEL COMPARISON")
    print("=" * 60)

    for name, metrics in all_metrics.items():
        print(
            f"\n{name}\n"
            f"Accuracy: {metrics['accuracy']:.4f}\n"
            f"Balanced accuracy: {metrics['balanced_accuracy']:.4f}\n"
            f"Macro F1: {metrics['macro_f1']:.4f}\n"
            f"Log loss: {metrics['log_loss']:.4f}"
        )

    print("\nTraining completed.")
    print("Models saved in:", MODEL_DIR)
    print("Metrics saved to:", metrics_path)
    print("Predictions saved to:", prediction_path)

    print(
        "\nThe final test dataset has NOT been loaded or evaluated."
    )


if __name__ == "__main__":
    main()
