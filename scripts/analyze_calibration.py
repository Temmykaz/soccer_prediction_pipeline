
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = (
    ROOT
    / "models"
    / "evaluation"
    / "calibrated_validation_predictions.csv"
)

OUTPUT_DIR = ROOT / "models" / "evaluation"

LABELS = ["H", "D", "A"]
PROBABILITY_COLUMNS = [
    "probability_H",
    "probability_D",
    "probability_A",
]

N_BINS = 10


def calculate_ece(y_binary, probabilities):
    bin_edges = np.linspace(0.0, 1.0, N_BINS + 1)

    ece = 0.0

    for index in range(N_BINS):
        lower = bin_edges[index]
        upper = bin_edges[index + 1]

        if index == N_BINS - 1:
            mask = (
                (probabilities >= lower)
                & (probabilities <= upper)
            )
        else:
            mask = (
                (probabilities >= lower)
                & (probabilities < upper)
            )

        if not mask.any():
            continue

        average_probability = probabilities[mask].mean()
        actual_frequency = y_binary[mask].mean()

        ece += (
            mask.mean()
            * abs(average_probability - actual_frequency)
        )

    return float(ece)


def main():
    print("Loading calibrated validation predictions...")

    data = pd.read_csv(INPUT_PATH)

    if data.empty:
        raise ValueError("Prediction file is empty.")

    required = [
        "model",
        "calibration_method",
        "full_time_result",
        *PROBABILITY_COLUMNS,
    ]

    missing = [
        column for column in required
        if column not in data.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    summary_rows = []
    reliability_rows = []

    for (model, method), group in data.groupby(
        ["model", "calibration_method"]
    ):
        group = group.copy()

        y = group["full_time_result"].to_numpy()

        probabilities = group[
            PROBABILITY_COLUMNS
        ].to_numpy(dtype=float)

        if not np.isfinite(probabilities).all():
            raise ValueError("Invalid probabilities found.")

        if np.any(probabilities < 0):
            raise ValueError("Negative probabilities found.")

        row_sums = probabilities.sum(axis=1)

        if not np.allclose(row_sums, 1.0, atol=1e-6):
            raise ValueError("Probability rows do not sum to one.")

        actual = np.column_stack([
            (y == label).astype(int)
            for label in LABELS
        ])

        # Multiclass Brier score.
        multiclass_brier = float(
            np.mean(
                np.sum(
                    (probabilities - actual) ** 2,
                    axis=1,
                )
            )
        )

        class_briers = []
        class_eces = []

        for index, label in enumerate(LABELS):
            class_probability = probabilities[:, index]
            class_actual = actual[:, index]

            class_brier = float(
                np.mean(
                    (class_probability - class_actual) ** 2
                )
            )

            class_ece = calculate_ece(
                class_actual,
                class_probability,
            )

            class_briers.append(class_brier)
            class_eces.append(class_ece)

            # Reliability bins.
            bin_edges = np.linspace(0.0, 1.0, N_BINS + 1)

            for bin_index in range(N_BINS):
                lower = bin_edges[bin_index]
                upper = bin_edges[bin_index + 1]

                if bin_index == N_BINS - 1:
                    mask = (
                        (class_probability >= lower)
                        & (class_probability <= upper)
                    )
                else:
                    mask = (
                        (class_probability >= lower)
                        & (class_probability < upper)
                    )

                if not mask.any():
                    continue

                reliability_rows.append({
                    "model": model,
                    "method": method,
                    "outcome": label,
                    "probability_range": (
                        f"{lower:.1f}-{upper:.1f}"
                    ),
                    "matches": int(mask.sum()),
                    "mean_predicted_probability": float(
                        class_probability[mask].mean()
                    ),
                    "actual_frequency": float(
                        class_actual[mask].mean()
                    ),
                })

        predictions = np.argmax(probabilities, axis=1)

        predicted_labels = np.array(LABELS)[predictions]

        summary_rows.append({
            "model": model,
            "method": method,
            "matches": len(group),
            "multiclass_brier": multiclass_brier,
            "home_brier": class_briers[0],
            "draw_brier": class_briers[1],
            "away_brier": class_briers[2],
            "home_ece": class_eces[0],
            "draw_ece": class_eces[1],
            "away_ece": class_eces[2],
            "actual_home_frequency": float(
                (y == "H").mean()
            ),
            "actual_draw_frequency": float(
                (y == "D").mean()
            ),
            "actual_away_frequency": float(
                (y == "A").mean()
            ),
            "predicted_home_probability": float(
                probabilities[:, 0].mean()
            ),
            "predicted_draw_probability": float(
                probabilities[:, 1].mean()
            ),
            "predicted_away_probability": float(
                probabilities[:, 2].mean()
            ),
            "predicted_draw_count": int(
                np.sum(predicted_labels == "D")
            ),
        })

    summary = pd.DataFrame(summary_rows)

    reliability = pd.DataFrame(reliability_rows)

    summary_path = (
        OUTPUT_DIR / "calibration_reliability_summary.csv"
    )

    reliability_path = (
        OUTPUT_DIR / "calibration_reliability_bins.csv"
    )

    summary.to_csv(summary_path, index=False)
    reliability.to_csv(reliability_path, index=False)

    print("\n" + "=" * 75)
    print("PROBABILITY CALIBRATION SUMMARY")
    print("=" * 75)

    display_columns = [
        "model",
        "method",
        "multiclass_brier",
        "draw_brier",
        "draw_ece",
        "predicted_draw_count",
        "predicted_draw_probability",
        "actual_draw_frequency",
    ]

    print(
        summary[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 75)
    print("DRAW PROBABILITY RELIABILITY")
    print("=" * 75)

    draw_reliability = reliability[
        reliability["outcome"] == "D"
    ]

    print(
        draw_reliability.round(4).to_string(index=False)
    )

    print("\nSaved files:")
    print(summary_path)
    print(reliability_path)


if __name__ == "__main__":
    main()
