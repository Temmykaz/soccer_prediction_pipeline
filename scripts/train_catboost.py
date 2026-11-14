
from pathlib import Path
import json

import joblib
import pandas as pd

from catboost import CatBoostClassifier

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

LABEL_TO_INT = {"H": 0, "D": 1, "A": 2}
INT_TO_LABEL = {0: "H", 1: "D", 2: "A"}

CATEGORICAL_COLUMNS = ["home_team", "away_team"]

ELO_FEATURES = [
    "home_team_elo",
    "away_team_elo",
    "elo_difference",
]


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading modelling datasets...")

    train = pd.read_csv(DATA_DIR / "train.csv")
    validation = pd.read_csv(DATA_DIR / "validation.csv")

    if train.empty or validation.empty:
        raise ValueError("Training or validation data is empty.")

    excluded = [TARGET, "match_date"]

    feature_columns = [
        column for column in train.columns
        if column not in excluded
    ]

    for column in ELO_FEATURES:
        if column not in feature_columns:
            raise ValueError(f"Missing Elo feature: {column}")

    missing_validation = [
        column for column in feature_columns + [TARGET]
        if column not in validation.columns
    ]

    if missing_validation:
        raise ValueError(
            f"Validation data is missing: {missing_validation}"
        )

    missing_categories = [
        column for column in CATEGORICAL_COLUMNS
        if column not in feature_columns
    ]

    if missing_categories:
        raise ValueError(
            f"Missing categorical features: {missing_categories}"
        )

    X_train = train[feature_columns].copy()
    X_validation = validation[feature_columns].copy()

    # CatBoost expects categorical values as strings.
    for column in CATEGORICAL_COLUMNS:
        if X_train[column].isna().any():
            raise ValueError(
                f"Missing categorical values in training: {column}"
            )

        if X_validation[column].isna().any():
            raise ValueError(
                f"Missing categorical values in validation: {column}"
            )

        X_train[column] = X_train[column].astype(str)
        X_validation[column] = X_validation[column].astype(str)

    y_train = train[TARGET].map(LABEL_TO_INT)
    y_validation = validation[TARGET].map(LABEL_TO_INT)

    if y_train.isna().any() or y_validation.isna().any():
        raise ValueError("Unexpected target labels found.")

    y_train = y_train.astype(int)
    y_validation = y_validation.astype(int)

    print(f"Training matches: {len(train):,}")
    print(f"Validation matches: {len(validation):,}")
    print(f"Predictors: {len(feature_columns)}")
    print(f"Elo predictors: {len(ELO_FEATURES)}")
    print(f"Categorical predictors: {CATEGORICAL_COLUMNS}")

    print("\nTraining CatBoost...")

    model = CatBoostClassifier(
        loss_function="MultiClass",
        eval_metric="MultiClass",
        iterations=1500,
        learning_rate=0.025,
        depth=5,
        l2_leaf_reg=5.0,
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
        thread_count=-1,
    )

    model.fit(
        X_train,
        y_train,
        cat_features=CATEGORICAL_COLUMNS,
        eval_set=(X_validation, y_validation),
        early_stopping_rounds=60,
        use_best_model=True,
        verbose=False,
    )

    predictions_encoded = model.predict(
        X_validation
    ).reshape(-1)

    probabilities = model.predict_proba(X_validation)

    predictions = [
        INT_TO_LABEL[int(value)]
        for value in predictions_encoded
    ]

    y_true = validation[TARGET].to_numpy()

    best_iteration = model.get_best_iteration()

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
                y_validation,
                probabilities,
                labels=[0, 1, 2],
            )
        ),
        "best_iteration": int(best_iteration),
        "confusion_matrix": confusion_matrix(
            y_true,
            predictions,
            labels=LABELS,
        ).tolist(),
    }

    print("\n" + "=" * 55)
    print("CATBOOST VALIDATION RESULTS")
    print("=" * 55)

    print(f"Accuracy:          {metrics['accuracy']:.4f}")
    print(
        f"Balanced accuracy: "
        f"{metrics['balanced_accuracy']:.4f}"
    )
    print(f"Macro F1:          {metrics['macro_f1']:.4f}")
    print(f"Log loss:          {metrics['log_loss']:.4f}")
    print(f"Best iteration:    {metrics['best_iteration']}")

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

    # Save model and metadata together.
    artifact = {
        "model": model,
        "feature_columns": feature_columns,
        "categorical_columns": CATEGORICAL_COLUMNS,
        "labels": LABELS,
        "label_to_int": LABEL_TO_INT,
        "int_to_label": INT_TO_LABEL,
    }

    model_path = MODEL_DIR / "catboost_elo.joblib"
    joblib.dump(artifact, model_path)

    # Save validation predictions.
    prediction_output = validation[
        ["match_date", "home_team", "away_team", TARGET]
    ].copy()

    prediction_output["catboost_prediction"] = predictions

    for index, label in enumerate(LABELS):
        prediction_output[f"probability_{label}"] = (
            probabilities[:, index]
        )

    prediction_path = (
        OUTPUT_DIR / "catboost_validation_predictions.csv"
    )

    prediction_output.to_csv(prediction_path, index=False)

    # Save metrics.
    metrics_path = MODEL_DIR / "catboost_validation_metrics.json"

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("\nCatBoost training completed.")
    print(f"Saved model: {model_path}")
    print(f"Saved metrics: {metrics_path}")
    print(f"Saved predictions: {prediction_path}")


if __name__ == "__main__":
    main()
