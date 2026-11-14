
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss


PREDICTIONS_FILE = Path(
    "models/evaluation/poisson_validation_predictions.csv"
)

OUTCOMES = ["H", "D", "A"]

PROBABILITY_COLUMNS = {
    "H": "home_win_probability",
    "D": "draw_probability",
    "A": "away_win_probability",
}

DRAW_BINS = [0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 1.0]


def main():
    if not PREDICTIONS_FILE.exists():
        raise FileNotFoundError(
            f"Predictions file not found: {PREDICTIONS_FILE}"
        )

    df = pd.read_csv(PREDICTIONS_FILE)

    required = ["actual_result", *PROBABILITY_COLUMNS.values()]
    missing = [column for column in required if column not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df.dropna(subset=required).copy()

    invalid = set(df["actual_result"].unique()) - set(OUTCOMES)
    if invalid:
        raise ValueError(f"Unexpected outcomes: {invalid}")

    probability_matrix = df[
        [PROBABILITY_COLUMNS[o] for o in OUTCOMES]
    ].to_numpy()

    if not np.allclose(probability_matrix.sum(axis=1), 1.0, atol=0.01):
        raise ValueError("Some predicted probabilities do not sum to 1.")

    print("\n" + "=" * 65)
    print("POISSON MODEL — PROBABILITY CALIBRATION")
    print("=" * 65)

    print(f"\nValidation matches: {len(df)}")

    print("\n1. OUTCOME FREQUENCIES")
    print("-" * 65)

    for outcome in OUTCOMES:
        actual = (df["actual_result"] == outcome).mean()
        predicted = df[PROBABILITY_COLUMNS[outcome]].mean()

        print(
            f"{outcome}: actual={actual:.4f} "
            f"| predicted={predicted:.4f} "
            f"| difference={predicted - actual:+.4f}"
        )

    print("\n2. DRAW PROBABILITY BINS")
    print("-" * 65)

    df["draw_probability_bin"] = pd.cut(
        df["draw_probability"],
        bins=DRAW_BINS,
        include_lowest=True,
    )

    draw_table = (
        df.groupby("draw_probability_bin", observed=False)
        .agg(
            matches=("actual_result", "size"),
            average_draw_probability=("draw_probability", "mean"),
            actual_draw_frequency=(
                "actual_result",
                lambda values: (values == "D").mean(),
            ),
        )
    )

    print(draw_table.round(4).to_string())

    print("\n3. PROBABILITY BY ACTUAL RESULT")
    print("-" * 65)

    for outcome in OUTCOMES:
        subset = df[df["actual_result"] == outcome]

        print(
            f"Actual {outcome}: "
            f"mean P(H)={subset['home_win_probability'].mean():.4f}, "
            f"mean P(D)={subset['draw_probability'].mean():.4f}, "
            f"mean P(A)={subset['away_win_probability'].mean():.4f}"
        )

    print("\n4. MULTICLASS BRIER SCORE")
    print("-" * 65)

    actual_one_hot = np.column_stack([
        (df["actual_result"] == outcome).astype(int)
        for outcome in OUTCOMES
    ])

    brier = np.mean(
        np.sum((probability_matrix - actual_one_hot) ** 2, axis=1)
    )

    print(f"Model Brier score: {brier:.4f}")

    base_probabilities = np.tile(
        df["actual_result"].value_counts(normalize=True)
        .reindex(OUTCOMES)
        .to_numpy(),
        (len(df), 1),
    )

    baseline_brier = np.mean(
        np.sum((base_probabilities - actual_one_hot) ** 2, axis=1)
    )

    print(f"Frequency baseline Brier: {baseline_brier:.4f}")

    print("\n5. LOG LOSS")
    print("-" * 65)

    print(
        "Model log loss:",
        round(
            log_loss(
                df["actual_result"],
                probability_matrix,
                labels=OUTCOMES,
            ),
            4,
        ),
    )

    print("\n6. DRAW PREDICTION COUNTS")
    print("-" * 65)

    predicted = np.array(OUTCOMES)[
        np.argmax(probability_matrix, axis=1)
    ]

    print("Predicted draws:", int((predicted == "D").sum()))
    print("Actual draws:", int((df["actual_result"] == "D").sum()))

    print("\nDiagnostic complete.")


if __name__ == "__main__":
    main()
