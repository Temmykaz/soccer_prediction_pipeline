
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
)
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parents[2]

LEAGUES = {
    "laliga": "La Liga",
    "bundesliga": "Bundesliga",
    "serie_a": "Serie A",
    "ligue_1": "Ligue 1",
    "championship": "EFL Championship",
    "eredivisie": "Eredivisie",
    "primeira_liga": "Primeira Liga",
    "pro_league": "Belgian Pro League",
    "super_lig": "Super Lig",
    "scottish_premiership": "Scottish Premiership",
}

TARGET = "target"

EXCLUDED_COLUMNS = {
    TARGET,
    "match_date",
    "season",
    "home_team",
    "away_team",
    "full_time_home_goals",
    "full_time_away_goals",
}


def chronological_split(df):
    df = df.sort_values("match_date").reset_index(drop=True)

    n = len(df)

    train_end = int(n * 0.70)
    validation_end = int(n * 0.85)

    return (
        df.iloc[:train_end].copy(),
        df.iloc[train_end:validation_end].copy(),
        df.iloc[validation_end:].copy(),
    )


def calculate_brier_score(y_true, probabilities, classes):
    actual = np.zeros_like(probabilities, dtype=float)

    class_to_index = {
        label: index
        for index, label in enumerate(classes)
    }

    for row, label in enumerate(y_true):
        actual[row, class_to_index[label]] = 1.0

    return float(
        np.mean(np.sum((probabilities - actual) ** 2, axis=1))
    )


def train_one_league(slug, display_name):
    print("\n" + "=" * 65)
    print(f"TRAINING: {display_name}")
    print("=" * 65)

    feature_path = (
        ROOT / "data" / "leagues" / slug
        / "processed" / "match_features.csv"
    )

    if not feature_path.exists():
        raise FileNotFoundError(feature_path)

    df = pd.read_csv(feature_path)

    required = {"match_date", TARGET}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"{display_name}: missing columns: {sorted(missing)}"
        )

    df["match_date"] = pd.to_datetime(
        df["match_date"], errors="coerce"
    )

    df[TARGET] = (
        df[TARGET].astype(str).str.strip().str.upper()
    )

    df = df.dropna(subset=["match_date", TARGET])

    df = df[df[TARGET].isin(["H", "D", "A"])].copy()

    df = df.sort_values("match_date").reset_index(drop=True)

    if len(df) < 500:
        raise ValueError(
            f"Insufficient usable matches: {len(df)}"
        )

    feature_columns = [
        column
        for column in df.columns
        if column not in EXCLUDED_COLUMNS
    ]

    X = df[feature_columns].apply(
        pd.to_numeric, errors="coerce"
    )

    # Remove columns with no usable numeric values.
    feature_columns = [
        column
        for column in feature_columns
        if X[column].notna().any()
    ]

    X = X[feature_columns]

    if not feature_columns:
        raise ValueError("No usable numeric features found.")

    train_df, validation_df, test_df = chronological_split(df)

    X_train = X.iloc[train_df.index]
    X_validation = X.iloc[validation_df.index]
    X_test = X.iloc[test_df.index]

    y_train = train_df[TARGET]
    y_validation = validation_df[TARGET]
    y_test = test_df[TARGET]

    if set(y_train) != {"H", "D", "A"}:
        raise ValueError(
            "Training split must contain H, D and A classes."
        )

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(
            n_estimators=500,
            max_depth=12,
            min_samples_split=10,
            min_samples_leaf=5,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        )),
    ])

    model.fit(X_train, y_train)

    classes = model.named_steps["classifier"].classes_

    def evaluate(features, actual):
        probabilities = model.predict_proba(features)
        predictions = model.predict(features)

        return {
            "accuracy": float(
                accuracy_score(actual, predictions)
            ),
            "balanced_accuracy": float(
                balanced_accuracy_score(actual, predictions)
            ),
            "macro_f1": float(
                f1_score(
                    actual,
                    predictions,
                    average="macro",
                    zero_division=0,
                )
            ),
            "log_loss": float(
                log_loss(
                    actual,
                    probabilities,
                    labels=classes,
                )
            ),
            "multiclass_brier_score": calculate_brier_score(
                actual,
                probabilities,
                classes,
            ),
        }

    validation_metrics = evaluate(
        X_validation, y_validation
    )

    test_metrics = evaluate(X_test, y_test)

    output_dir = ROOT / "models" / "leagues" / slug
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / "random_forest_model.joblib"
    metrics_path = output_dir / "model_metrics.json"

    metadata = {
        "league": display_name,
        "model_type": "RandomForestClassifier",
        "target_column": TARGET,
        "classes": [str(value) for value in classes],
        "feature_columns": feature_columns,
        "excluded_columns": sorted(EXCLUDED_COLUMNS),
        "total_matches": int(len(df)),
        "training_matches": int(len(train_df)),
        "validation_matches": int(len(validation_df)),
        "test_matches": int(len(test_df)),
        "training_start": str(
            train_df["match_date"].min().date()
        ),
        "training_end": str(
            train_df["match_date"].max().date()
        ),
        "validation_start": str(
            validation_df["match_date"].min().date()
        ),
        "validation_end": str(
            validation_df["match_date"].max().date()
        ),
        "test_start": str(
            test_df["match_date"].min().date()
        ),
        "test_end": str(
            test_df["match_date"].max().date()
        ),
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
    }

    joblib.dump(model, model_path)

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print(f"Total matches: {len(df)}")
    print(f"Features used: {len(feature_columns)}")
    print(f"Training matches: {len(train_df)}")
    print(f"Validation matches: {len(validation_df)}")
    print(f"Test matches: {len(test_df)}")

    print("\nFINAL TEST METRICS")

    for metric, value in test_metrics.items():
        print(f"{metric}: {value:.4f}")

    print(f"\nModel saved: {model_path}")
    print(f"Metrics saved: {metrics_path}")

    return {
        "league": display_name,
        **test_metrics,
        "test_matches": len(test_df),
    }


def main():
    print("INDEPENDENT MULTI-LEAGUE MODEL TRAINING")
    print("Existing EPL files will not be modified.")

    results = []

    for slug, display_name in LEAGUES.items():
        try:
            result = train_one_league(slug, display_name)
            results.append(result)
            print(f"\n{display_name}: SUCCESS")

        except Exception as error:
            print(f"\n{display_name}: FAILED")
            print(f"Reason: {error}")

    if results:
        summary_dir = ROOT / "models" / "leagues"
        summary_dir.mkdir(parents=True, exist_ok=True)

        summary_path = (
            summary_dir / "league_training_summary.csv"
        )

        pd.DataFrame(results).to_csv(
            summary_path, index=False
        )

        print("\n" + "=" * 65)
        print("MULTI-LEAGUE TRAINING SUMMARY")
        print("=" * 65)

        print(
            pd.DataFrame(results).to_string(index=False)
        )

        print(f"\nSummary saved: {summary_path}")

    if len(results) != len(LEAGUES):
        raise SystemExit(
            f"Training incomplete: {len(results)} "
            f"of {len(LEAGUES)} leagues succeeded."
        )

    print("\nALL FOUR LEAGUE MODELS TRAINED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
