
from pathlib import Path

import joblib
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "modeling"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = MODEL_DIR / "evaluation"

MODEL_PATH = MODEL_DIR / "random_forest.joblib"
VALIDATION_PATH = DATA_DIR / "validation.csv"

TARGET = "full_time_result"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading validation dataset...")
    validation = pd.read_csv(VALIDATION_PATH)

    print("Loading Random Forest model...")
    model = joblib.load(MODEL_PATH)

    feature_columns = list(model.feature_names_in_)

    X_validation = validation[feature_columns]
    y_validation = validation[TARGET]

    print(f"Validation matches: {len(validation)}")
    print(f"Features: {len(feature_columns)}")

    print("\nCalculating permutation importance...")
    print("This may take a little time.")

    results = permutation_importance(
        model,
        X_validation,
        y_validation,
        scoring="f1_macro",
        n_repeats=10,
        random_state=42,
        n_jobs=-1,
    )

    importance_df = pd.DataFrame({
        "feature": feature_columns,
        "importance_mean": results.importances_mean,
        "importance_std": results.importances_std,
    })

    importance_df = importance_df.sort_values(
        "importance_mean",
        ascending=False,
    )

    output_path = (
        OUTPUT_DIR / "random_forest_feature_importance.csv"
    )

    importance_df.to_csv(output_path, index=False)

    print("\n" + "=" * 60)
    print("RANDOM FOREST FEATURE IMPORTANCE")
    print("=" * 60)

    print(
        importance_df.head(20).to_string(index=False)
    )

    print(f"\nFull results saved to: {output_path}")

    baseline_predictions = model.predict(X_validation)

    baseline_f1 = f1_score(
        y_validation,
        baseline_predictions,
        average="macro",
    )

    print(f"\nBaseline validation Macro F1: {baseline_f1:.4f}")

    print("\nAnalysis completed.")


if __name__ == "__main__":
    main()
