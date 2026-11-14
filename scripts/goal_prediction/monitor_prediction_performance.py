
"""
Five-League Prediction Performance Monitor

Reads historical prediction evaluation reports and produces:
- Overall monitoring summary
- League-level performance monitoring
- Evaluation sample-size warnings
- JSON and CSV monitoring reports

This script does not train models, modify predictions,
or alter existing dashboards.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

REPORT_DIR = (
    ROOT_DIR
    / "data"
    / "goal_prediction"
    / "performance_reports"
)

OUTPUT_DIR = (
    ROOT_DIR
    / "data"
    / "goal_prediction"
    / "monitoring"
)

OVERALL_FILE = REPORT_DIR / "overall_performance.json"
LEAGUE_FILE = REPORT_DIR / "league_performance.csv"
EVALUATED_FILE = REPORT_DIR / "evaluated_predictions.csv"
PENDING_FILE = REPORT_DIR / "pending_predictions.csv"

MINIMUM_EVALUATION_SAMPLE = 100

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# GENERAL HELPERS
# ============================================================

def load_json(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Required report not found: {path}"
        )

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_csv(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Required report not found: {path}"
        )

    if path.stat().st_size == 0:
        print(f"Notice: {path.name} is empty. No completed records yet.")
        return pd.DataFrame()

    try:
        return pd.read_csv(path)

    except pd.errors.EmptyDataError:
        print(f"Notice: {path.name} contains no records yet.")
        return pd.DataFrame()


def safe_number(value):
    try:
        number = float(value)

        if pd.isna(number):
            return None

        return number

    except (TypeError, ValueError):
        return None


def find_column(df, possible_names):
    lookup = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    for name in possible_names:
        if name.lower() in lookup:
            return lookup[name.lower()]

    return None


def get_metric(row, possible_names):
    for name in possible_names:
        if name in row.index:
            return safe_number(row[name])

    return None


# ============================================================
# LOAD EVALUATION DATA
# ============================================================

def load_monitoring_data():

    print("\nLoading evaluation reports...")

    overall = load_json(OVERALL_FILE)
    league = load_csv(LEAGUE_FILE)
    evaluated = load_csv(EVALUATED_FILE)
    pending = load_csv(PENDING_FILE)

    print(f"Evaluated records: {len(evaluated):,}")
    print(f"Pending records: {len(pending):,}")
    print(f"League report rows: {len(league)}")

    return overall, league, evaluated, pending


# ============================================================
# BUILD LEAGUE MONITORING REPORT
# ============================================================

def build_league_monitoring(league, evaluated, pending):

    league_column = find_column(
        league,
        ["league"]
    )

    if league_column is None:
        raise ValueError(
            "League performance report has no league column."
        )

    evaluated_league_column = find_column(
        evaluated,
        ["league"]
    )

    pending_league_column = find_column(
        pending,
        ["league"]
    )

    rows = []

    for _, source_row in league.iterrows():

        league_name = source_row[league_column]

        evaluated_count = 0
        pending_count = 0

        if (
            evaluated_league_column is not None
            and not evaluated.empty
        ):
            evaluated_count = int(
                (
                    evaluated[evaluated_league_column]
                    == league_name
                ).sum()
            )

        if (
            pending_league_column is not None
            and not pending.empty
        ):
            pending_count = int(
                (
                    pending[pending_league_column]
                    == league_name
                ).sum()
            )

        if evaluated_count < MINIMUM_EVALUATION_SAMPLE:
            status = "INSUFFICIENT_DATA"

            warning = (
                f"Only {evaluated_count} completed predictions. "
                f"At least {MINIMUM_EVALUATION_SAMPLE} are "
                "required for routine monitoring."
            )

        else:
            status = "MONITORING"

            warning = "Evaluation sample threshold reached."

        row = {
            "league": league_name,
            "evaluated_predictions": evaluated_count,
            "pending_predictions": pending_count,
            "monitoring_status": status,
            "warning": warning,
        }

        # Preserve available metrics from the evaluator.
        for metric in [
            "home_goal_mae",
            "away_goal_mae",
            "combined_goal_mae",
            "exact_score_accuracy",
            "hda_accuracy",
            "hda_log_loss",
            "hda_brier_score",
            "scoreline_log_loss",
        ]:

            value = get_metric(
                source_row,
                [metric]
            )

            if value is not None:
                row[metric] = value

        rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# BUILD OVERALL MONITORING SUMMARY
# ============================================================

def build_overall_monitoring(
    overall,
    league_monitoring,
    evaluated,
    pending,
):

    evaluated_count = len(evaluated)
    pending_count = len(pending)

    total_count = evaluated_count + pending_count

    if evaluated_count < MINIMUM_EVALUATION_SAMPLE:
        overall_status = "INSUFFICIENT_DATA"

        overall_warning = (
            "Not enough completed predictions for reliable "
            "performance monitoring."
        )

    else:
        overall_status = "MONITORING"

        overall_warning = (
            "Minimum evaluation sample threshold reached."
        )

    result = {
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "monitoring_status": overall_status,

        "warning": overall_warning,

        "minimum_evaluation_sample": (
            MINIMUM_EVALUATION_SAMPLE
        ),

        "total_prediction_records": total_count,

        "evaluated_predictions": evaluated_count,

        "pending_predictions": pending_count,

        "evaluation_coverage": (
            round(evaluated_count / total_count, 4)
            if total_count > 0
            else 0.0
        ),

        "leagues_monitored": len(league_monitoring),

        "leagues_with_insufficient_data": int(
            (
                league_monitoring["monitoring_status"]
                == "INSUFFICIENT_DATA"
            ).sum()
        ),

        "source_overall_report": overall,
    }

    return result


# ============================================================
# SAVE REPORTS
# ============================================================

def save_reports(league_monitoring, overall_monitoring):

    league_path = (
        OUTPUT_DIR
        / "league_monitoring.csv"
    )

    overall_path = (
        OUTPUT_DIR
        / "overall_monitoring.json"
    )

    league_monitoring.to_csv(
        league_path,
        index=False
    )

    with open(
        overall_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            overall_monitoring,
            file,
            indent=4,
            default=str
        )

    print("\nMONITORING REPORTS CREATED")
    print("-" * 65)

    print(f"League report: {league_path}")
    print(f"Overall report: {overall_path}")


# ============================================================
# DISPLAY SUMMARY
# ============================================================

def display_summary(overall, league):

    print("\nFIVE-LEAGUE PERFORMANCE MONITOR")
    print("=" * 65)

    print(
        f"Monitoring status: "
        f"{overall['monitoring_status']}"
    )

    print(
        f"Evaluated predictions: "
        f"{overall['evaluated_predictions']:,}"
    )

    print(
        f"Pending predictions: "
        f"{overall['pending_predictions']:,}"
    )

    print(
        f"Evaluation coverage: "
        f"{overall['evaluation_coverage']:.2%}"
    )

    print("\nLEAGUE STATUS")
    print("-" * 65)

    for _, row in league.iterrows():

        print(
            f"{row['league']}: "
            f"{row['monitoring_status']} | "
            f"Evaluated: {row['evaluated_predictions']} | "
            f"Pending: {row['pending_predictions']}"
        )

    print("\nMONITORING NOTE")
    print(overall["warning"])

    print("\nNo model retraining or prediction changes were made.")


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("FIVE-LEAGUE PREDICTION PERFORMANCE MONITOR")
    print("=" * 65)

    overall, league, evaluated, pending = (
        load_monitoring_data()
    )

    league_monitoring = build_league_monitoring(
        league,
        evaluated,
        pending
    )

    overall_monitoring = build_overall_monitoring(
        overall,
        league_monitoring,
        evaluated,
        pending
    )

    save_reports(
        league_monitoring,
        overall_monitoring
    )

    display_summary(
        overall_monitoring,
        league_monitoring
    )

    print("\nMONITORING COMPLETED SUCCESSFULLY")
    print("=" * 65)


if __name__ == "__main__":
    main()
