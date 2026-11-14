
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "modeling"
MODEL_DIR = PROJECT_ROOT / "models"

MODEL_PATH = MODEL_DIR / "elo_random_forest.joblib"
TRAIN_PATH = DATA_DIR / "train.csv"
VALIDATION_PATH = DATA_DIR / "validation.csv"

OUTPUT_PATH = (
    DATA_DIR / "elo_random_forest_validation_probabilities.csv"
)

TARGET = "full_time_result"
CLASS_LABELS = ["H", "D", "A"]


def main():
    print("Loading existing Elo Random Forest...")

    for path in [MODEL_PATH, TRAIN_PATH, VALIDATION_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    model = joblib.load(MODEL_PATH)

    train = pd.read_csv(TRAIN_PATH)
    validation = pd.read_csv(VALIDATION_PATH)

    feature_columns = [
        column
        for column in train.columns
        if column not in [TARGET, "match_date"]
    ]

    missing = [
        column for column in feature_columns
        if column not in validation.columns
    ]

    if missing:
        raise ValueError(f"Missing validation features: {missing}")

    X_validation = validation[feature_columns]

    print(f"Validation matches: {len(validation):,}")
    print(f"Predictors: {len(feature_columns)}")

    print("\nExtracting probabilities...")

    raw_probabilities = model.predict_proba(X_validation)

    model_classes = list(model.classes_)

    if set(model_classes) != set(CLASS_LABELS):
        raise ValueError(
            f"Unexpected model classes: {model_classes}"
        )

    probabilities = pd.DataFrame(
        raw_probabilities,
        columns=model_classes,
    )

    # Explicitly arrange probability columns as H, D, A.
    probabilities = probabilities[CLASS_LABELS]

    output = validation[
        ["match_date", "home_team", "away_team", TARGET]
    ].copy()

    output["probability_H"] = probabilities["H"].to_numpy()
    output["probability_D"] = probabilities["D"].to_numpy()
    output["probability_A"] = probabilities["A"].to_numpy()

    output["elo_random_forest_prediction"] = (
        probabilities.idxmax(axis=1).to_numpy()
    )

    if not np.allclose(
        output[
            ["probability_H", "probability_D", "probability_A"]
        ].sum(axis=1),
        1.0,
        atol=1e-6,
    ):
        raise ValueError("Probabilities do not sum to 1.")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(OUTPUT_PATH, index=False)

    print("\n" + "=" * 60)
    print("ELO RANDOM FOREST PROBABILITY EXTRACTION")
    print("=" * 60)

    print("\nAverage predicted probabilities:")
    print(
        output[
            ["probability_H", "probability_D", "probability_A"]
        ].mean().round(4)
    )

    print("\nPredicted outcome counts:")
    print(output["elo_random_forest_prediction"].value_counts())

    print("\nActual outcome counts:")
    print(output[TARGET].value_counts())

    print("\nFirst five predictions:")
    print(output.head().to_string(index=False))

    print(f"\nSaved probabilities to:\n{OUTPUT_PATH}")
    print("\nProbability extraction completed successfully.")


if __name__ == "__main__":
    main()
