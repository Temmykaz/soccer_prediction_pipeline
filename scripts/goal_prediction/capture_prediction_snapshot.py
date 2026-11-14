import json
import hashlib
import shutil

from datetime import datetime, timezone
from pathlib import Path


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

PREDICTIONS_DIR = (
    ROOT
    / "data"
    / "goal_prediction"
    / "predictions"
)

HISTORY_DIR = (
    ROOT
    / "data"
    / "goal_prediction"
    / "history"
    / "snapshots"
)

PREDICTION_FILE = (
    PREDICTIONS_DIR
    / "five_league_goal_predictions_2627.csv"
)

SCORELINE_FILE = (
    PREDICTIONS_DIR
    / "five_league_scoreline_probabilities_2627.csv"
)


# ============================================================
# UTILITIES
# ============================================================

def calculate_sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(chunk)

    return digest.hexdigest()


def validate_file(path, required_columns):

    if not path.exists():
        raise FileNotFoundError(path)

    import pandas as pd

    df = pd.read_csv(path)

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"{path.name} is missing columns: {missing}"
        )

    return df


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("GOAL PREDICTION SNAPSHOT")
    print("=" * 70)

    prediction_columns = [
        "match_date",
        "league",
        "home_team",
        "away_team",
        "expected_home_goals",
        "expected_away_goals",
        "most_likely_score",
    ]

    scoreline_columns = [
        "match_date",
        "league",
        "home_team",
        "away_team",
        "home_goals",
        "away_goals",
        "scoreline",
        "probability",
    ]

    print("\nValidating prediction files...")

    predictions = validate_file(
        PREDICTION_FILE,
        prediction_columns,
    )

    scorelines = validate_file(
        SCORELINE_FILE,
        scoreline_columns,
    )

    prediction_key = [
        "match_date",
        "league",
        "home_team",
        "away_team",
    ]

    if predictions.duplicated(
        subset=prediction_key
    ).any():

        raise ValueError(
            "Duplicate fixtures detected in prediction file. "
            "Snapshot was not created."
        )

    if scorelines.duplicated(
        subset=prediction_key + ["scoreline"]
    ).any():

        raise ValueError(
            "Duplicate scorelines detected. "
            "Snapshot was not created."
        )

    print(
        f"Prediction fixtures: {len(predictions):,}"
    )

    print(
        f"Scoreline records: {len(scorelines):,}"
    )

    print(
        f"Leagues: {predictions['league'].nunique()}"
    )

    if predictions.empty:
        raise ValueError("Prediction file is empty.")

    if scorelines.empty:
        raise ValueError("Scoreline file is empty.")

    print("\nCreating immutable snapshot...")

    HISTORY_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now(
        timezone.utc
    )

    snapshot_id = timestamp.strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    snapshot_dir = HISTORY_DIR / snapshot_id

    snapshot_dir.mkdir(
        parents=False,
        exist_ok=False,
    )

    prediction_destination = (
        snapshot_dir
        / "predictions.csv"
    )

    scoreline_destination = (
        snapshot_dir
        / "scoreline_probabilities.csv"
    )

    shutil.copy2(
        PREDICTION_FILE,
        prediction_destination,
    )

    shutil.copy2(
        SCORELINE_FILE,
        scoreline_destination,
    )

    metadata = {
        "snapshot_id": snapshot_id,
        "created_at_utc": timestamp.isoformat(),
        "season": "2026/27",
        "prediction_count": int(len(predictions)),
        "scoreline_record_count": int(len(scorelines)),
        "league_counts": {
            str(league): int(count)
            for league, count in
            predictions["league"].value_counts().items()
        },
        "prediction_file": "predictions.csv",
        "scoreline_file": "scoreline_probabilities.csv",
        "prediction_sha256": calculate_sha256(
            prediction_destination
        ),
        "scoreline_sha256": calculate_sha256(
            scoreline_destination
        ),
    }

    metadata_path = (
        snapshot_dir
        / "metadata.json"
    )

    with open(
        metadata_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
        )

    print("\nSNAPSHOT CREATED SUCCESSFULLY")

    print("-" * 70)

    print(f"Snapshot ID: {snapshot_id}")

    print(f"Fixtures: {len(predictions):,}")

    print(f"Scoreline records: {len(scorelines):,}")

    print("\nLeague counts:")

    for league, count in metadata["league_counts"].items():

        print(
            f"  {league}: {count}"
        )

    print("\nSaved files:")

    print(prediction_destination)

    print(scoreline_destination)

    print(metadata_path)

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()