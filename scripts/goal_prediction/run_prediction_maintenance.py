"""
Five-League Goal Prediction Maintenance Runner

Workflow:
1. Capture a snapshot only when prediction files have changed.
2. Reconcile saved predictions against available actual results.
3. Refresh performance monitoring reports.
4. Verify the outputs created by the existing scripts.

This runner does not train models or modify prediction/model files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]

PREDICTION_DIR = ROOT_DIR / "data" / "goal_prediction" / "predictions"
SNAPSHOT_DIR = (
    ROOT_DIR / "data" / "goal_prediction" / "history" / "snapshots"
)
LOG_DIR = ROOT_DIR / "data" / "goal_prediction" / "automation_logs"

PREDICTION_FILE = (
    PREDICTION_DIR / "five_league_goal_predictions_2627.csv"
)
SCORELINE_FILE = (
    PREDICTION_DIR / "five_league_scoreline_probabilities_2627.csv"
)

# These are the actual filenames written inside each snapshot folder.
SNAPSHOT_PREDICTION_NAME = "predictions.csv"
SNAPSHOT_SCORELINE_NAME = "scoreline_probabilities.csv"

SNAPSHOT_SCRIPT = (
    ROOT_DIR / "scripts" / "goal_prediction"
    / "capture_prediction_snapshot.py"
)
EVALUATION_SCRIPT = (
    ROOT_DIR / "scripts" / "goal_prediction"
    / "evaluate_prediction_history.py"
)
MONITOR_SCRIPT = (
    ROOT_DIR / "scripts" / "goal_prediction"
    / "monitor_prediction_performance.py"
)

REQUIRED_FILES = [
    PREDICTION_FILE,
    SCORELINE_FILE,
    SNAPSHOT_SCRIPT,
    EVALUATION_SCRIPT,
    MONITOR_SCRIPT,
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def configure_logging() -> Path:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / "maintenance_runner.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
        force=True,
    )
    return log_path


def validate_required_files() -> None:
    missing = [
        str(path) for path in REQUIRED_FILES
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Required project files are missing:\n"
            + "\n".join(f"  - {item}" for item in missing)
        )


def current_prediction_hashes() -> dict[str, str]:
    return {
        SNAPSHOT_PREDICTION_NAME: sha256_file(PREDICTION_FILE),
        SNAPSHOT_SCORELINE_NAME: sha256_file(SCORELINE_FILE),
    }


def snapshot_already_contains_current_predictions(
    hashes: dict[str, str],
) -> bool:
    """
    Compare current source CSVs with the differently named copies
    stored inside snapshot folders.
    """
    if not SNAPSHOT_DIR.exists():
        return False

    for snapshot_path in sorted(
        SNAPSHOT_DIR.iterdir(),
        reverse=True,
    ):
        if not snapshot_path.is_dir():
            continue

        copied_prediction = (
            snapshot_path / SNAPSHOT_PREDICTION_NAME
        )
        copied_scorelines = (
            snapshot_path / SNAPSHOT_SCORELINE_NAME
        )

        if (
            not copied_prediction.is_file()
            or not copied_scorelines.is_file()
        ):
            continue

        try:
            prediction_matches = (
                sha256_file(copied_prediction)
                == hashes[SNAPSHOT_PREDICTION_NAME]
            )
            scorelines_match = (
                sha256_file(copied_scorelines)
                == hashes[SNAPSHOT_SCORELINE_NAME]
            )

            if prediction_matches and scorelines_match:
                logging.info(
                    "Current prediction files already exist in "
                    "snapshot %s; skipping duplicate snapshot.",
                    snapshot_path.name,
                )
                return True

        except OSError:
            logging.warning(
                "Could not inspect snapshot %s; continuing.",
                snapshot_path.name,
            )

    return False


def run_script(label: str, script_path: Path) -> None:
    logging.info("Starting: %s", label)

    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=ROOT_DIR,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
    )

    if result.stdout:
        for line in result.stdout.rstrip().splitlines():
            logging.info("[%s] %s", label, line)

    if result.returncode != 0:
        raise subprocess.CalledProcessError(
            result.returncode,
            [sys.executable, str(script_path)],
        )

    logging.info("Completed successfully: %s", label)


def verify_outputs() -> None:
    goal_data_dir = ROOT_DIR / "data" / "goal_prediction"
    report_dir = goal_data_dir / "performance_reports"
    monitoring_dir = goal_data_dir / "monitoring"

    # The evaluator writes actual_results.csv under history.
    expected = [
        goal_data_dir / "history" / "actual_results.csv",
        report_dir / "evaluated_predictions.csv",
        report_dir / "pending_predictions.csv",
        report_dir / "overall_performance.json",
        monitoring_dir / "league_monitoring.csv",
        monitoring_dir / "overall_monitoring.json",
    ]

    missing = [
        str(path) for path in expected
        if not path.is_file()
    ]
    if missing:
        raise RuntimeError(
            "Workflow finished, but expected report files are missing:\n"
            + "\n".join(f"  - {item}" for item in missing)
        )

    json_outputs = [
        report_dir / "overall_performance.json",
        monitoring_dir / "overall_monitoring.json",
    ]

    for json_path in json_outputs:
        with json_path.open("r", encoding="utf-8") as handle:
            json.load(handle)

    logging.info("Output verification passed.")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run the five-league goal prediction history workflow."
        )
    )
    parser.add_argument(
        "--skip-snapshot",
        action="store_true",
        help=(
            "Skip snapshot capture and only refresh evaluation "
            "and monitoring."
        ),
    )
    parser.add_argument(
        "--force-snapshot",
        action="store_true",
        help=(
            "Capture a new snapshot even when prediction files "
            "are unchanged."
        ),
    )
    args = parser.parse_args()

    log_path = configure_logging()
    started = datetime.now(timezone.utc)

    logging.info("=" * 72)
    logging.info("FIVE-LEAGUE PREDICTION MAINTENANCE RUN")
    logging.info("Project root: %s", ROOT_DIR)
    logging.info("Python: %s", sys.executable)
    logging.info("Log file: %s", log_path)

    try:
        validate_required_files()

        if not args.skip_snapshot:
            hashes = current_prediction_hashes()

            if (
                args.force_snapshot
                or not snapshot_already_contains_current_predictions(
                    hashes
                )
            ):
                run_script(
                    "Snapshot capture",
                    SNAPSHOT_SCRIPT,
                )
            else:
                logging.info(
                    "Snapshot step skipped: prediction files "
                    "have not changed."
                )

        run_script(
            "Prediction history evaluation",
            EVALUATION_SCRIPT,
        )
        run_script(
            "Performance monitoring",
            MONITOR_SCRIPT,
        )

        verify_outputs()

        elapsed = (
            datetime.now(timezone.utc) - started
        ).total_seconds()

        logging.info(
            "Maintenance run completed successfully in %.1f seconds.",
            elapsed,
        )
        logging.info("=" * 72)
        return 0

    except Exception:
        logging.exception("Maintenance run failed.")
        logging.info(
            "Correct the reported issue and run the maintenance "
            "script again."
        )
        logging.info("=" * 72)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
