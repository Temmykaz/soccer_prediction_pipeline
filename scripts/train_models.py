
from pathlib import Path
import json

import joblib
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
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "modeling"
MODEL_DIR = PROJECT_ROOT / "models"

TARGET = "full_time_result"
CATEGORICAL_COLUMNS = ["home_team", "away_team"]
CLASS_LABELS = ["H", "D", "A"]


def load_datasets():
    print("Loading modelling datasets...")

    train = pd.read_csv(DATA_DIR / "train.csv")
    validation = pd.read_csv(DATA_DIR / "validation.csv")

    return train, validation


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


def evaluate_model(name, model, X_validation, y_validation):
    predictions = model.predict(X_validation)

    metrics = {
        "accuracy": float(
            accuracy_score(y_validation, predictions)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_validation, predictions)
        ),
        "macro_f1": float(
            f1_score(
                y_validation,
                predictions,
                labels=CLASS_LABELS,
                average="macro",
                zero_division=0,
            )
        ),
        "confusion_matrix": confusion_matrix(
            y_validation,
            predictions,
            labels=CLASS_LABELS,
        ).tolist(),
    }

    print(f"\n{'=' * 55}")
    print(name)
    print("=" * 55)

    print(f"Accuracy:          {metrics['accuracy']:.4f}")
    print(f"Balanced accuracy: {metrics['balanced_accuracy']:.4f}")
    print(f"Macro F1:          {metrics['macro_f1']:.4f}")

    print("\nClassification report:")
    print(
        classification_report(
            y_validation,
            predictions,
            labels=CLASS_LABELS,
            zero_division=0,
        )
    )

    print("Confusion matrix (rows=actual, columns=predicted):")
    print(metrics["confusion_matrix"])

    return metrics, predictions


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    train, validation = load_datasets()

    # Identify predictor columns.
    excluded_columns = [TARGET, "match_date"]
    feature_columns = [
        column
        for column in train.columns
        if column not in excluded_columns
    ]

    required_columns = CATEGORICAL_COLUMNS + [TARGET]

    for column in required_columns:
        if column not in train.columns:
            raise ValueError(f"Missing required column: {column}")

        if column not in validation.columns:
            raise ValueError(
                f"Validation dataset is missing: {column}"
            )

    for column in feature_columns:
        if column not in validation.columns:
            raise ValueError(
                f"Validation dataset is missing predictor: {column}"
            )

    numeric_columns = [
        column
        for column in feature_columns
        if column not in CATEGORICAL_COLUMNS
    ]

    X_train = train[feature_columns]
    y_train = train[TARGET]

    X_validation = validation[feature_columns]
    y_validation = validation[TARGET]

    print(f"\nTraining matches: {len(train)}")
    print(f"Validation matches: {len(validation)}")
    print(f"Predictors: {len(feature_columns)}")
    print(f"Training outcome distribution: {y_train.value_counts().to_dict()}")

    # Model 1: Logistic Regression
    logistic_model = Pipeline(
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
    )

    # Model 2: Random Forest
    random_forest_model = Pipeline(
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
    )

    models = {
        "logistic_regression": logistic_model,
        "random_forest": random_forest_model,
    }

    all_metrics = {}
    all_predictions = {}

    for name, model in models.items():
        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        metrics, predictions = evaluate_model(
            name,
            model,
            X_validation,
            y_validation,
        )

        all_metrics[name] = metrics
        all_predictions[name] = predictions

        model_path = MODEL_DIR / f"{name}.joblib"
        joblib.dump(model, model_path)

        print(f"Saved model: {model_path}")

    # Save validation predictions for later analysis.
    prediction_output = validation[
        ["match_date", "home_team", "away_team", TARGET]
    ].copy()

    prediction_output["logistic_regression_prediction"] = (
        all_predictions["logistic_regression"]
    )

    prediction_output["random_forest_prediction"] = (
        all_predictions["random_forest"]
    )

    prediction_path = (
        DATA_DIR / "validation_predictions.csv"
    )
    prediction_output.to_csv(prediction_path, index=False)

    # Save evaluation metrics.
    metrics_path = MODEL_DIR / "validation_metrics.json"

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(all_metrics, file, indent=4)

    print("\n" + "=" * 55)
    print("MODEL COMPARISON")
    print("=" * 55)

    for name, metrics in all_metrics.items():
        print(
            f"{name}: "
            f"Accuracy={metrics['accuracy']:.4f}, "
            f"Balanced Accuracy={metrics['balanced_accuracy']:.4f}, "
            f"Macro F1={metrics['macro_f1']:.4f}"
        )

    best_model = max(
        all_metrics,
        key=lambda name: all_metrics[name]["macro_f1"],
    )

    print(f"\nBest validation Macro F1: {best_model}")
    print("\nTraining and validation evaluation completed.")
    print(f"Models saved in: {MODEL_DIR}")


if __name__ == "__main__":
    main()
