
from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = (
    ROOT
    / "data/processed/epl_features_with_2627_validation.csv"
)

REFERENCE_FILE = (
    ROOT
    / "data/processed/modeling_independent/train.csv"
)

MODEL_DIR = ROOT / "models"

MODEL_FILE = (
    MODEL_DIR / "football_only_random_forest_deployment.joblib"
)

METADATA_FILE = (
    MODEL_DIR / "football_only_deployment_metadata.json"
)

TARGET = "full_time_result"

CLASS_LABELS = ["H", "D", "A"]

CATEGORICAL_COLUMNS = [
    "home_team",
    "away_team",
]


def main():

    print("=" * 65)
    print("FOOTBALL-ONLY DEPLOYMENT MODEL")
    print("=" * 65)

    if not DATA_FILE.exists():
        raise FileNotFoundError(DATA_FILE)

    if not REFERENCE_FILE.exists():
        raise FileNotFoundError(REFERENCE_FILE)

    print("\nLoading completed match history...")

    data = pd.read_csv(DATA_FILE)

    reference = pd.read_csv(REFERENCE_FILE)

    if data.empty:
        raise ValueError("Historical dataset is empty.")

    if reference.empty:
        raise ValueError("Reference training dataset is empty.")
        # Generate calendar features from the match date.
    data["match_date"] = pd.to_datetime(
        data["match_date"],
        errors="coerce",
    )

    if data["match_date"].isna().any():
        raise ValueError("Invalid match dates found.")

    data["match_month"] = data["match_date"].dt.month
    data["match_day_of_week"] = data["match_date"].dt.dayofweek
    # Recover the exact 39 feature names and ordering
    # used by the validated independent model.
    excluded = {
        "match_date",
        TARGET,
    }

    feature_columns = [
        column
        for column in reference.columns
        if column not in excluded
    ]

    if len(feature_columns) != 39:
        raise ValueError(
            f"Expected 39 features, found {len(feature_columns)}"
        )

    missing = [
        column for column in feature_columns + [TARGET, "match_date"]
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Combined dataset is missing columns: {missing}"
        )

    forbidden = [
        column for column in feature_columns
        if "market" in column.lower()
        or "odds" in column.lower()
    ]

    if forbidden:
        raise ValueError(
            f"Market-related features detected: {forbidden}"
        )

    data["match_date"] = pd.to_datetime(
        data["match_date"],
        errors="coerce",
    )

    if data["match_date"].isna().any():
        raise ValueError("Invalid dates found.")

    if data[feature_columns + [TARGET]].isna().any().any():
        missing_counts = (
            data[feature_columns + [TARGET]]
            .isna()
            .sum()
        )

        raise ValueError(
            "Missing values detected:\n"
            + missing_counts[missing_counts > 0].to_string()
        )

    if not set(data[TARGET].unique()).issubset(CLASS_LABELS):
        raise ValueError("Unexpected match result labels.")

    if set(data[TARGET].unique()) != set(CLASS_LABELS):
        raise ValueError(
            "All three outcome classes H, D and A must be present."
        )

    # Preserve the exact feature order from the validated model.
    X = data[feature_columns].copy()
    y = data[TARGET].copy()

    numeric_columns = [
        column
        for column in feature_columns
        if column not in CATEGORICAL_COLUMNS
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "teams",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_COLUMNS,
            ),
            (
                "numeric",
                "passthrough",
                numeric_columns,
            ),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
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

    print("\nDataset information")
    print("-" * 45)

    print("Completed matches:", len(data))
    print("First match:", data["match_date"].min().date())
    print("Latest match:", data["match_date"].max().date())
    print("Features:", len(feature_columns))

    print("\nOutcome distribution:")
    print(y.value_counts().reindex(CLASS_LABELS))

    print("\nTraining deployment model...")

    model.fit(X, y)

    # Confirm all three outcome probabilities are available.
    classifier = model.named_steps["classifier"]

    if set(classifier.classes_) != set(CLASS_LABELS):
        raise ValueError(
            f"Unexpected model classes: {classifier.classes_}"
        )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    bundle = {
        "model": model,
        "feature_columns": feature_columns,
        "class_order": CLASS_LABELS,
        "model_type": "football_only_random_forest",
        "training_rows": len(data),
        "training_start": str(
            data["match_date"].min().date()
        ),
        "training_end": str(
            data["match_date"].max().date()
        ),
    }

    joblib.dump(bundle, MODEL_FILE)

    metadata = {
        "model_type": "football_only_random_forest",
        "training_rows": int(len(data)),
        "training_start": str(
            data["match_date"].min().date()
        ),
        "training_end": str(
            data["match_date"].max().date()
        ),
        "feature_count": len(feature_columns),
        "features": feature_columns,
        "class_order": CLASS_LABELS,
        "model_parameters": {
            "n_estimators": 400,
            "min_samples_leaf": 5,
            "class_weight": "balanced_subsample",
            "random_state": 42,
        },
        "market_features_used": False,
    }

    with open(
        METADATA_FILE,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, indent=4)

    # Verify that the saved model can be loaded.
    loaded = joblib.load(MODEL_FILE)

    if loaded["feature_columns"] != feature_columns:
        raise ValueError("Saved feature order does not match.")

    test_probabilities = loaded["model"].predict_proba(
        X.iloc[:3]
    )

    if test_probabilities.shape != (3, 3):
        raise ValueError(
            "Unexpected probability output shape."
        )

    print("\n" + "=" * 65)
    print("DEPLOYMENT MODEL CREATED SUCCESSFULLY")
    print("=" * 65)

    print("Training matches:", len(data))
    print("Predictors:", len(feature_columns))
    print("Outcome classes:", loaded["class_order"])
    print("Model:", MODEL_FILE)
    print("Metadata:", METADATA_FILE)

    print("\nModel loading verification: PASSED")
    print("Probability output verification: PASSED")

    print(
        "\nNote: These are deployment training results, "
        "not independent test metrics."
    )


if __name__ == "__main__":
    main()

