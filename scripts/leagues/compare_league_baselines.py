from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
)

ROOT = Path(__file__).resolve().parents[2]

LEAGUES = [
    "laliga",
    "bundesliga",
    "serie_a",
    "ligue_1",
]

TARGET = "target"


def brier_score(y_true, probabilities, classes):
    actual = np.zeros_like(probabilities, dtype=float)
    class_map = {label: i for i, label in enumerate(classes)}

    for row, label in enumerate(y_true):
        actual[row, class_map[label]] = 1.0

    return float(
        np.mean(np.sum((probabilities - actual) ** 2, axis=1))
    )


def evaluate(y_true, predictions, probabilities, classes):
    return {
        "accuracy": accuracy_score(y_true, predictions),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, predictions
        ),
        "macro_f1": f1_score(
            y_true, predictions,
            labels=classes,
            average="macro",
            zero_division=0,
        ),
        "log_loss": log_loss(
            y_true, probabilities, labels=classes
        ),
        "brier": brier_score(
            y_true, probabilities, classes
        ),
    }


def compare_league(slug):
    print("\n" + "=" * 70)
    print(slug.upper())
    print("=" * 70)

    data_path = (
        ROOT / "data" / "leagues" / slug
        / "processed" / "match_features.csv"
    )

    model_dir = ROOT / "models" / "leagues" / slug

    model_path = model_dir / "random_forest_model.joblib"
    metadata_path = model_dir / "model_metrics.json"

    df = pd.read_csv(data_path)

    df["match_date"] = pd.to_datetime(
        df["match_date"], errors="coerce"
    )

    df[TARGET] = (
        df[TARGET].astype(str).str.strip().str.upper()
    )

    df = df.dropna(subset=["match_date", TARGET])
    df = df[df[TARGET].isin(["H", "D", "A"])]

    df = df.sort_values("match_date").reset_index(drop=True)

    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    feature_columns = metadata["feature_columns"]

    X = df[feature_columns].apply(
        pd.to_numeric, errors="coerce"
    )

    n = len(df)
    train_end = int(n * 0.70)
    validation_end = int(n * 0.85)

    train_df = df.iloc[:train_end]
    test_df = df.iloc[validation_end:]

    X_test = X.iloc[validation_end:]
    y_train = train_df[TARGET]
    y_test = test_df[TARGET]

    classes = np.array(["A", "D", "H"])

    model = joblib.load(model_path)

    model_probabilities = model.predict_proba(X_test)
    model_classes = model.named_steps["classifier"].classes_

    # Reorder probabilities to A, D, H.
    class_positions = [
        list(model_classes).index(label)
        for label in classes
    ]

    model_probabilities = model_probabilities[:, class_positions]

    model_predictions = classes[
        np.argmax(model_probabilities, axis=1)
    ]

    # Baseline 1: most frequent training outcome.
    majority_class = y_train.value_counts().idxmax()

    majority_predictions = np.full(
        len(y_test), majority_class
    )

    majority_probabilities = np.zeros(
        (len(y_test), len(classes))
    )

    majority_probabilities[
        :, list(classes).index(majority_class)
    ] = 1.0

    # Baseline 2: training-period outcome frequencies.
    frequencies = (
        y_train.value_counts(normalize=True)
        .reindex(classes, fill_value=0)
        .to_numpy()
    )

    frequency_probabilities = np.tile(
        frequencies, (len(y_test), 1)
    )

    frequency_predictions = classes[
        np.argmax(frequency_probabilities, axis=1)
    ]

    results = {
        "Random Forest": evaluate(
            y_test,
            model_predictions,
            model_probabilities,
            classes,
        ),
        "Majority baseline": evaluate(
            y_test,
            majority_predictions,
            majority_probabilities,
            classes,
        ),
        "Historical-frequency baseline": evaluate(
            y_test,
            frequency_predictions,
            frequency_probabilities,
            classes,
        ),
    }

    print(f"Training matches: {len(y_train)}")
    print(f"Test matches: {len(y_test)}")
    print(f"Training majority class: {majority_class}")

    print("\nTRAINING CLASS FREQUENCIES")

    for label, frequency in zip(classes, frequencies):
        print(f"{label}: {frequency:.2%}")

    print("\nTEST CLASS DISTRIBUTION")

    print(
        y_test.value_counts(normalize=True)
        .reindex(classes, fill_value=0)
        .round(4)
    )

    print("\nMODEL VS BASELINES")

    table = pd.DataFrame(results).T
    print(table.round(4).to_string())

    return {
        "league": slug,
        "model_accuracy": results["Random Forest"]["accuracy"],
        "majority_accuracy": results["Majority baseline"]["accuracy"],
        "frequency_accuracy": results["Historical-frequency baseline"]["accuracy"],
        "model_log_loss": results["Random Forest"]["log_loss"],
        "frequency_log_loss": results["Historical-frequency baseline"]["log_loss"],
        "model_brier": results["Random Forest"]["brier"],
        "frequency_brier": results["Historical-frequency baseline"]["brier"],
    }


def main():
    all_results = []

    for league in LEAGUES:
        try:
            all_results.append(compare_league(league))
        except Exception as error:
            print(f"\nERROR in {league}: {error}")

    if all_results:
        output = (
            ROOT / "models" / "leagues"
            / "baseline_comparison.csv"
        )

        pd.DataFrame(all_results).to_csv(
            output, index=False
        )

        print("\n" + "=" * 70)
        print("FINAL BASELINE COMPARISON")
        print("=" * 70)

        print(
            pd.DataFrame(all_results)
            .round(4)
            .to_string(index=False)
        )

        print(f"\nSaved: {output}")

    if len(all_results) != len(LEAGUES):
        raise SystemExit(
            "Some league comparisons failed."
        )


if __name__ == "__main__":
    main()