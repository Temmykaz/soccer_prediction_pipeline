from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4

import pandas as pd


INPUT_FILE = Path("data/predictions/upcoming_predictions.csv")
HISTORY_FILE = Path("data/predictions/prediction_history.csv")

IDENTIFIER_COLUMNS = [
    "prediction_id",
    "recorded_at_utc",
    "actual_result",
    "actual_home_goals",
    "actual_away_goals",
    "settlement_status",
]


def snapshot_keys(df, columns):
    values = (
        df[columns]
        .astype("string")
        .fillna("<MISSING>")
    )
    return pd.util.hash_pandas_object(
        values, index=False
    ).astype(str)


def main():
    print("=" * 65)
    print("SOCCER PREDICTION HISTORY RECORDER")
    print("=" * 65)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Missing file: {INPUT_FILE}")

    predictions = pd.read_csv(INPUT_FILE)

    if predictions.empty:
        raise ValueError("No predictions found.")

    required = [
        "match_date",
        "home_team",
        "away_team",
        "market_home_probability",
        "market_draw_probability",
        "market_away_probability",
        "logistic_home_probability",
        "logistic_draw_probability",
        "logistic_away_probability",
        "final_prediction",
    ]

    missing = [c for c in required if c not in predictions.columns]

    if missing:
        raise ValueError(f"Missing prediction columns: {missing}")

    predictions["match_date"] = pd.to_datetime(
        predictions["match_date"], errors="raise"
    ).dt.strftime("%Y-%m-%d")

    if HISTORY_FILE.exists() and HISTORY_FILE.stat().st_size > 0:
        history = pd.read_csv(HISTORY_FILE)
    else:
        history = pd.DataFrame()

    signature_columns = [
        c for c in predictions.columns
        if c not in IDENTIFIER_COLUMNS
    ]

    if history.empty:
        new_predictions = predictions.copy()
    else:
        for column in signature_columns:
            if column not in history.columns:
                history[column] = pd.NA

        existing_keys = set(
            snapshot_keys(history, signature_columns)
        )

        incoming_keys = snapshot_keys(
            predictions, signature_columns
        )

        new_predictions = predictions.loc[
            ~incoming_keys.isin(existing_keys)
        ].copy()

    if new_predictions.empty:
        print("\nNo new prediction snapshots found.")
        print("Existing history was left unchanged.")
        print(f"History file: {HISTORY_FILE.resolve()}")
        return

    recorded_at = datetime.now(timezone.utc).isoformat()

    new_predictions.insert(
        0, "prediction_id",
        [str(uuid4()) for _ in range(len(new_predictions))]
    )

    new_predictions.insert(1, "recorded_at_utc", recorded_at)

    new_predictions["actual_result"] = pd.NA
    new_predictions["actual_home_goals"] = pd.NA
    new_predictions["actual_away_goals"] = pd.NA
    new_predictions["settlement_status"] = "PENDING"

    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)

    new_predictions.to_csv(
        HISTORY_FILE,
        mode="a",
        header=not HISTORY_FILE.exists() or HISTORY_FILE.stat().st_size == 0,
        index=False,
    )

    print(f"\nNew predictions recorded: {len(new_predictions)}")
    print(f"Duplicate snapshots skipped: {len(predictions) - len(new_predictions)}")
    print(f"Recording time UTC: {recorded_at}")
    print(f"History file: {HISTORY_FILE.resolve()}")

    print("\nRecorded fixtures:")
    print(
        new_predictions[
            ["prediction_id", "match_date", "home_team", "away_team"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
