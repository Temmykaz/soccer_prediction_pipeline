import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

SNAPSHOT_DIR = (
    ROOT / "data" / "goal_prediction" / "history" / "snapshots"
)

REPORT_DIR = (
    ROOT / "data" / "goal_prediction" / "performance_reports"
)

HISTORY_DIR = ROOT / "data" / "goal_prediction" / "history"

ACTUAL_RESULTS_FILE = HISTORY_DIR / "actual_results.csv"

LEAGUE_FILES = {
    "Premier League": ROOT / "data" / "processed" / "epl_features.csv",
    "La Liga": ROOT / "data" / "leagues" / "laliga" / "processed" / "match_features.csv",
    "Bundesliga": ROOT / "data" / "leagues" / "bundesliga" / "processed" / "match_features.csv",
    "Serie A": ROOT / "data" / "leagues" / "serie_a" / "processed" / "match_features.csv",
    "Ligue 1": ROOT / "data" / "leagues" / "ligue_1" / "processed" / "match_features.csv",
}

PROBABILITY_FLOOR = 1e-15


# ============================================================
# GENERAL HELPERS
# ============================================================

def find_column(df, candidates, required=True):
    """Find a column without depending on capitalization."""

    lookup = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    if required:
        raise ValueError(
            f"Required column not found. Expected one of: {candidates}\n"
            f"Available columns: {list(df.columns)}"
        )

    return None


def normalize_team(value):
    """Normalize team names for fixture matching."""

    if pd.isna(value):
        return ""

    value = str(value).strip().lower()

    value = re.sub(r"\s+", " ", value)

    return value


def normalize_date(series):
    """Convert dates into consistent YYYY-MM-DD strings."""

    dates = pd.to_datetime(
        series,
        errors="coerce",
        dayfirst=False,
    )

    return dates.dt.strftime("%Y-%m-%d")


def fixture_key(league, date, home, away):
    return (
        str(league).strip().lower(),
        str(date).strip(),
        normalize_team(home),
        normalize_team(away),
    )


def safe_float(value):
    try:
        result = float(value)

        if not math.isfinite(result):
            return np.nan

        return result

    except (TypeError, ValueError):
        return np.nan


def actual_result(home_goals, away_goals):
    if home_goals > away_goals:
        return "H"

    if home_goals < away_goals:
        return "A"

    return "D"


def predicted_result(home_probability, draw_probability, away_probability):
    probabilities = {
        "H": home_probability,
        "D": draw_probability,
        "A": away_probability,
    }

    return max(probabilities, key=probabilities.get)


def parse_scoreline(value):
    """Parse scorelines such as 2-1 or 2:1."""

    if pd.isna(value):
        return None, None

    match = re.search(r"(\d+)\s*[-:]\s*(\d+)", str(value))

    if not match:
        return None, None

    return int(match.group(1)), int(match.group(2))


# ============================================================
# LOAD ACTUAL RESULTS
# ============================================================

def load_actual_results():

    print("\nLoading historical match results...")

    frames = []

    for league, filepath in LEAGUE_FILES.items():

        if not filepath.exists():
            print(f"WARNING: Missing dataset: {filepath}")
            continue

        df = pd.read_csv(filepath)

        date_col = find_column(
            df,
            ["match_date"],
        )

        home_col = find_column(
            df,
            ["home_team"],
        )

        away_col = find_column(
            df,
            ["away_team"],
        )

        home_goals_col = find_column(
            df,
            ["full_time_home_goals"],
        )

        away_goals_col = find_column(
            df,
            ["full_time_away_goals"],
        )

        # Deliberately select only identity and actual result fields.
        # Other columns, including bookmaker data, are ignored.

        results = pd.DataFrame({
            "league": league,
            "match_date": normalize_date(df[date_col]),
            "home_team": df[home_col].astype(str).str.strip(),
            "away_team": df[away_col].astype(str).str.strip(),
            "actual_home_goals": pd.to_numeric(
                df[home_goals_col],
                errors="coerce",
            ),
            "actual_away_goals": pd.to_numeric(
                df[away_goals_col],
                errors="coerce",
            ),
        })

        results = results.dropna(
            subset=[
                "match_date",
                "actual_home_goals",
                "actual_away_goals",
            ]
        )

        results["actual_home_goals"] = (
            results["actual_home_goals"].astype(int)
        )

        results["actual_away_goals"] = (
            results["actual_away_goals"].astype(int)
        )

        results = results[
            (results["actual_home_goals"] >= 0)
            & (results["actual_away_goals"] >= 0)
        ].copy()

        frames.append(results)

        print(
            f"{league}: {len(results):,} valid actual results"
        )

    if not frames:
        raise RuntimeError("No actual-results datasets could be loaded.")

    actuals = pd.concat(
        frames,
        ignore_index=True,
    )

    actuals["fixture_key"] = actuals.apply(
        lambda row: fixture_key(
            row["league"],
            row["match_date"],
            row["home_team"],
            row["away_team"],
        ),
        axis=1,
    )

    duplicate_mask = actuals.duplicated(
        "fixture_key",
        keep=False,
    )

    duplicates = actuals[duplicate_mask].copy()

    if not duplicates.empty:

        duplicates.to_csv(
            REPORT_DIR / "duplicate_actual_results.csv",
            index=False,
        )

        print(
            f"WARNING: {len(duplicates)} duplicate actual-result rows found."
        )

        # Ambiguous fixtures are excluded rather than silently selecting
        # one of several potentially conflicting results.

        actuals = actuals[
            ~actuals["fixture_key"].isin(
                duplicates["fixture_key"]
            )
        ].copy()

    actuals["actual_result"] = actuals.apply(
        lambda row: actual_result(
            row["actual_home_goals"],
            row["actual_away_goals"],
        ),
        axis=1,
    )

    actuals.to_csv(
        ACTUAL_RESULTS_FILE,
        index=False,
    )

    print(
        f"Unique actual results available: {len(actuals):,}"
    )

    return actuals


# ============================================================
# LOAD SCORELINE PROBABILITIES
# ============================================================

def load_scoreline_probabilities(filepath):

    if not filepath.exists():
        raise FileNotFoundError(filepath)

    df = pd.read_csv(filepath)

    date_col = find_column(df, ["match_date"])
    home_col = find_column(df, ["home_team"])
    away_col = find_column(df, ["away_team"])
    league_col = find_column(df, ["league"])

    probability_col = find_column(
        df,
        ["probability", "scoreline_probability", "predicted_probability"],
    )

    score_col = find_column(
        df,
        ["scoreline", "score"],
        required=False,
    )

    home_goals_col = find_column(
        df,
        ["home_goals", "predicted_home_goals", "score_home_goals"],
        required=False,
    )

    away_goals_col = find_column(
        df,
        ["away_goals", "predicted_away_goals", "score_away_goals"],
        required=False,
    )

    if score_col is None and (
        home_goals_col is None or away_goals_col is None
    ):
        raise ValueError(
            "Cannot identify scoreline columns in "
            f"{filepath.name}. Available columns: {list(df.columns)}"
        )

    df["_date"] = normalize_date(df[date_col])

    df["_league"] = df[league_col].astype(str).str.strip().str.lower()

    df["_home"] = df[home_col].apply(normalize_team)

    df["_away"] = df[away_col].apply(normalize_team)

    df["_probability"] = pd.to_numeric(
        df[probability_col],
        errors="coerce",
    )

    if score_col is not None:

        parsed = df[score_col].apply(parse_scoreline)

        df["_score_home"] = parsed.apply(lambda x: x[0])
        df["_score_away"] = parsed.apply(lambda x: x[1])

    else:

        df["_score_home"] = pd.to_numeric(
            df[home_goals_col],
            errors="coerce",
        )

        df["_score_away"] = pd.to_numeric(
            df[away_goals_col],
            errors="coerce",
        )

    df = df.dropna(
        subset=[
            "_date",
            "_score_home",
            "_score_away",
            "_probability",
        ]
    ).copy()

    df["_score_home"] = df["_score_home"].astype(int)
    df["_score_away"] = df["_score_away"].astype(int)

    df = df[
        (df["_probability"] >= 0)
        & (df["_probability"] <= 1)
    ].copy()

    lookup = {}

    for _, row in df.iterrows():

        key = (
            row["_league"],
            row["_date"],
            row["_home"],
            row["_away"],
            int(row["_score_home"]),
            int(row["_score_away"]),
        )

        lookup[key] = float(row["_probability"])

    return lookup


# ============================================================
# LOAD PREDICTION SNAPSHOTS
# ============================================================

def load_snapshots():

    if not SNAPSHOT_DIR.exists():
        raise FileNotFoundError(SNAPSHOT_DIR)

    snapshot_directories = sorted(
        path
        for path in SNAPSHOT_DIR.iterdir()
        if path.is_dir()
    )

    if not snapshot_directories:
        raise RuntimeError("No prediction snapshots found.")

    print(
        f"\nPrediction snapshots found: {len(snapshot_directories)}"
    )

    all_predictions = []
    all_scoreline_probabilities = []

    for snapshot_path in snapshot_directories:

        predictions_file = snapshot_path / "predictions.csv"

        scorelines_file = (
            snapshot_path / "scoreline_probabilities.csv"
        )

        if not predictions_file.exists():
            print(
                f"WARNING: Missing predictions file in {snapshot_path.name}"
            )
            continue

        if not scorelines_file.exists():
            print(
                f"WARNING: Missing scoreline file in {snapshot_path.name}"
            )
            continue

        predictions = pd.read_csv(predictions_file)

        date_col = find_column(predictions, ["match_date"])
        home_col = find_column(predictions, ["home_team"])
        away_col = find_column(predictions, ["away_team"])
        league_col = find_column(predictions, ["league"])

        expected_home_col = find_column(
            predictions,
            ["expected_home_goals"],
        )

        expected_away_col = find_column(
            predictions,
            ["expected_away_goals"],
        )

        home_prob_col = find_column(
            predictions,
            ["home_probability"],
        )

        draw_prob_col = find_column(
            predictions,
            ["draw_probability"],
        )

        away_prob_col = find_column(
            predictions,
            ["away_probability"],
        )

        score_col = find_column(
            predictions,
            ["most_likely_score", "predicted_scoreline"],
            required=False,
        )

        selected = pd.DataFrame({
            "snapshot_id": snapshot_path.name,
            "match_date": normalize_date(predictions[date_col]),
            "home_team": predictions[home_col].astype(str).str.strip(),
            "away_team": predictions[away_col].astype(str).str.strip(),
            "league": predictions[league_col].astype(str).str.strip(),
            "expected_home_goals": pd.to_numeric(
                predictions[expected_home_col],
                errors="coerce",
            ),
            "expected_away_goals": pd.to_numeric(
                predictions[expected_away_col],
                errors="coerce",
            ),
            "home_probability": pd.to_numeric(
                predictions[home_prob_col],
                errors="coerce",
            ),
            "draw_probability": pd.to_numeric(
                predictions[draw_prob_col],
                errors="coerce",
            ),
            "away_probability": pd.to_numeric(
                predictions[away_prob_col],
                errors="coerce",
            ),
        })

        if score_col is not None:
            selected["predicted_scoreline"] = predictions[
                score_col
            ].astype(str)
        else:
            selected["predicted_scoreline"] = ""

        selected = selected.dropna(
            subset=[
                "match_date",
                "expected_home_goals",
                "expected_away_goals",
                "home_probability",
                "draw_probability",
                "away_probability",
            ]
        ).copy()

        selected["fixture_key"] = selected.apply(
            lambda row: fixture_key(
                row["league"],
                row["match_date"],
                row["home_team"],
                row["away_team"],
            ),
            axis=1,
        )

        if selected["fixture_key"].duplicated().any():
            raise ValueError(
                f"Duplicate fixtures inside snapshot {snapshot_path.name}"
            )

        probabilities = load_scoreline_probabilities(
            scorelines_file
        )

        all_predictions.append(selected)

        all_scoreline_probabilities.append(
            (snapshot_path.name, probabilities)
        )

        print(
            f"{snapshot_path.name}: "
            f"{len(selected):,} prediction fixtures loaded"
        )

    if not all_predictions:
        raise RuntimeError("No usable prediction snapshots found.")

    return (
        pd.concat(all_predictions, ignore_index=True),
        all_scoreline_probabilities,
    )


# ============================================================
# RECONCILIATION AND EVALUATION
# ============================================================

def evaluate_predictions(
    predictions,
    actuals,
    scoreline_probability_sets,
):

    actual_lookup = actuals.set_index(
        "fixture_key"
    ).to_dict("index")

    probability_lookup = {
        snapshot_id: probabilities
        for snapshot_id, probabilities in scoreline_probability_sets
    }

    evaluated = []
    pending = []

    for row in predictions.itertuples(index=False):

        actual = actual_lookup.get(row.fixture_key)

        if actual is None:

            pending.append({
                "snapshot_id": row.snapshot_id,
                "league": row.league,
                "match_date": row.match_date,
                "home_team": row.home_team,
                "away_team": row.away_team,
                "status": "PENDING",
            })

            continue

        actual_home = actual["actual_home_goals"]
        actual_away = actual["actual_away_goals"]

        actual_outcome = actual["actual_result"]

        predicted_outcome = predicted_result(
            row.home_probability,
            row.draw_probability,
            row.away_probability,
        )

        predicted_home_score, predicted_away_score = (
            parse_scoreline(row.predicted_scoreline)
        )

        if predicted_home_score is None:

            predicted_home_score = np.nan
            predicted_away_score = np.nan

        probability_key = (
            str(row.league).strip().lower(),
            row.match_date,
            normalize_team(row.home_team),
            normalize_team(row.away_team),
            actual_home,
            actual_away,
        )

        probabilities = probability_lookup.get(
            row.snapshot_id,
            {},
        )

        actual_scoreline_probability = probabilities.get(
            probability_key,
            np.nan,
        )

        if pd.notna(actual_scoreline_probability):

            scoreline_log_loss = -math.log(
                max(
                    float(actual_scoreline_probability),
                    PROBABILITY_FLOOR,
                )
            )

        else:

            scoreline_log_loss = -math.log(
                PROBABILITY_FLOOR
            )

        hda_probabilities = {
            "H": row.home_probability,
            "D": row.draw_probability,
            "A": row.away_probability,
        }

        actual_hda_probability = hda_probabilities[
            actual_outcome
        ]

        hda_log_loss = -math.log(
            max(
                float(actual_hda_probability),
                PROBABILITY_FLOOR,
            )
        )

        brier_score = sum(
            (
                hda_probabilities[outcome]
                - (1.0 if outcome == actual_outcome else 0.0)
            ) ** 2
            for outcome in ["H", "D", "A"]
        )

        predicted_score_available = (
            pd.notna(predicted_home_score)
            and pd.notna(predicted_away_score)
        )

        evaluated.append({

            "snapshot_id": row.snapshot_id,
            "league": row.league,
            "match_date": row.match_date,
            "home_team": row.home_team,
            "away_team": row.away_team,

            "expected_home_goals": row.expected_home_goals,
            "expected_away_goals": row.expected_away_goals,

            "actual_home_goals": actual_home,
            "actual_away_goals": actual_away,

            "home_goal_absolute_error": abs(
                row.expected_home_goals - actual_home
            ),

            "away_goal_absolute_error": abs(
                row.expected_away_goals - actual_away
            ),

            "combined_goal_absolute_error": (
                abs(row.expected_home_goals - actual_home)
                + abs(row.expected_away_goals - actual_away)
            ) / 2,

            "predicted_scoreline": row.predicted_scoreline,

            "actual_scoreline": f"{actual_home}-{actual_away}",

            "exact_score_correct": (
                predicted_score_available
                and predicted_home_score == actual_home
                and predicted_away_score == actual_away
            ),

            "predicted_result": predicted_outcome,
            "actual_result": actual_outcome,

            "hda_correct": (
                predicted_outcome == actual_outcome
            ),

            "home_probability": row.home_probability,
            "draw_probability": row.draw_probability,
            "away_probability": row.away_probability,

            "hda_log_loss": hda_log_loss,
            "hda_brier_score": brier_score,

            "actual_scoreline_probability": (
                actual_scoreline_probability
            ),

            "scoreline_log_loss": scoreline_log_loss,

            "scoreline_probability_missing": (
                pd.isna(actual_scoreline_probability)
            ),
        })

    evaluated_df = pd.DataFrame(evaluated)

    pending_df = pd.DataFrame(pending)

    return evaluated_df, pending_df


# ============================================================
# PERFORMANCE REPORTS
# ============================================================

def calculate_metrics(df):

    if df.empty:
        return {
            "evaluated_matches": 0,
            "home_goal_mae": np.nan,
            "away_goal_mae": np.nan,
            "combined_goal_mae": np.nan,
            "exact_score_accuracy": np.nan,
            "hda_accuracy": np.nan,
            "hda_log_loss": np.nan,
            "hda_brier_score": np.nan,
            "scoreline_log_loss": np.nan,
            "missing_scoreline_probabilities": 0,
        }

    return {

        "evaluated_matches": len(df),

        "home_goal_mae": df[
            "home_goal_absolute_error"
        ].mean(),

        "away_goal_mae": df[
            "away_goal_absolute_error"
        ].mean(),

        "combined_goal_mae": df[
            "combined_goal_absolute_error"
        ].mean(),

        "exact_score_accuracy": df[
            "exact_score_correct"
        ].mean(),

        "hda_accuracy": df[
            "hda_correct"
        ].mean(),

        "hda_log_loss": df[
            "hda_log_loss"
        ].mean(),

        "hda_brier_score": df[
            "hda_brier_score"
        ].mean(),

        "scoreline_log_loss": df[
            "scoreline_log_loss"
        ].mean(),

        "missing_scoreline_probabilities": int(
            df["scoreline_probability_missing"].sum()
        ),
    }


def create_reports(evaluated, pending):

    print("\nGenerating performance reports...")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)

    evaluated.to_csv(
        REPORT_DIR / "evaluated_predictions.csv",
        index=False,
    )

    pending.to_csv(
        REPORT_DIR / "pending_predictions.csv",
        index=False,
    )

    league_reports = []

    for league in LEAGUE_FILES:

        if evaluated.empty:
            league_df = pd.DataFrame()
        else:
            league_df = evaluated[
                evaluated["league"].str.lower() == league.lower()
            ]

        metrics = calculate_metrics(league_df)
        metrics["league"] = league

        league_reports.append(metrics)

    league_report = pd.DataFrame(league_reports)

    league_report.to_csv(
        REPORT_DIR / "league_performance.csv",
        index=False,
    )

    overall_metrics = calculate_metrics(evaluated)

    overall_metrics["snapshots_evaluated"] = (
        evaluated["snapshot_id"].nunique()
        if not evaluated.empty
        else 0
    )

    overall_metrics["pending_predictions"] = len(pending)

    overall_metrics["total_prediction_records"] = (
        len(evaluated) + len(pending)
    )

    overall_metrics["evaluation_timestamp_utc"] = (
        datetime.now(timezone.utc).isoformat()
    )

    with open(
        REPORT_DIR / "overall_performance.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            overall_metrics,
            file,
            indent=4,
            allow_nan=True,
        )

    pd.DataFrame([overall_metrics]).to_csv(
        REPORT_DIR / "overall_performance.csv",
        index=False,
    )

    print("\nREPORTS CREATED")
    print("-" * 65)

    print(f"Evaluated prediction records: {len(evaluated):,}")
    print(f"Pending prediction records: {len(pending):,}")

    print("\nLeague performance:")

    for _, row in league_report.iterrows():
        print(
            f"{row['league']}: "
            f"{int(row['evaluated_matches']):,} evaluated"
        )

    print("\nSaved reports:")
    print(REPORT_DIR / "evaluated_predictions.csv")
    print(REPORT_DIR / "pending_predictions.csv")
    print(REPORT_DIR / "league_performance.csv")
    print(REPORT_DIR / "overall_performance.csv")
    print(REPORT_DIR / "overall_performance.json")


def main():

    print("=" * 70)
    print("FIVE-LEAGUE PREDICTION HISTORY EVALUATION")
    print("=" * 70)

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    actuals = load_actual_results()

    predictions, scoreline_probability_sets = load_snapshots()

    print(
        f"\nTotal prediction records: {len(predictions):,}"
    )

    evaluated, pending = evaluate_predictions(
        predictions,
        actuals,
        scoreline_probability_sets,
    )

    print("\nReconciliation summary:")
    print("-" * 65)

    print(f"Completed predictions: {len(evaluated):,}")
    print(f"Pending predictions: {len(pending):,}")

    create_reports(
        evaluated,
        pending,
    )

    print("\nEVALUATION COMPLETED SUCCESSFULLY")
    print("=" * 70)


if __name__ == "__main__":
    main()
