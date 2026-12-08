
from __future__ import annotations

import importlib
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"

BASE_OM = (
    "https://raw.githubusercontent.com/"
    "oladeeayo/open-matchday/master/data"
)

LEAGUES = {
    "laliga": "ESP_1_la-liga",
    "bundesliga": "GER_1_bundesliga",
    "serie_a": "ITA_1_serie-a",
    "ligue_1": "FRA_1_ligue-1",
    "championship": "ENG_2_championship",
    "eredivisie": "NED_1_eredivisie",
    "primeira_liga": "POR_1_primeira-liga",
    "pro_league": "BEL_1_pro-league",
    "super_lig": "TUR_1_super-lig",
    "scottish_premiership": "SCO_1_premiership",
}

EPL_FOLDER = "ENG_1_premier-league"

EPL_HISTORY = (
    ROOT
    / "data"
    / "processed"
    / "epl_historical_matches_with_2627_validation.csv"
)

EPL_FIXTURES = (
    ROOT
    / "data"
    / "predictions"
    / "upcoming_fixtures_2627.csv"
)

PREDICTION_DIR = ROOT / "data" / "predictions"
STATUS_FILE = PREDICTION_DIR / "update_status.json"

PROBABILITY_COLUMNS = [
    "home_probability",
    "draw_probability",
    "away_probability",
]

MATCH_KEY = ["match_date", "home_team", "away_team"]


def download_csv(url: str) -> pd.DataFrame:
    request = Request(
        url,
        headers={"User-Agent": "Mozilla/5.0"},
    )

    with urlopen(request, timeout=45) as response:
        content = response.read()

    if not content:
        raise ValueError(f"Downloaded an empty file: {url}")

    return pd.read_csv(BytesIO(content))


def parse_dates(values: pd.Series, label: str) -> pd.Series:
    as_str = values.astype(str).str.strip()
    if as_str.str.match(r"^\d{4}-\d{2}-\d{2}").all():
        dates = pd.to_datetime(as_str, errors="coerce", format="%Y-%m-%d")
    else:
        dates = pd.to_datetime(as_str, errors="coerce", dayfirst=True)
        if dates.isna().any():
            fallback = pd.to_datetime(as_str, errors="coerce", dayfirst=False)
            dates = dates.fillna(fallback)

    if dates.isna().any():
        bad_count = int(dates.isna().sum())
        raise ValueError(
            f"{label}: found {bad_count} invalid date values."
        )

    return dates.dt.strftime("%Y-%m-%d")


def require_columns(
    frame: pd.DataFrame,
    required: list[str],
    label: str,
) -> None:
    missing = [column for column in required if column not in frame.columns]

    if missing:
        raise ValueError(f"{label} is missing columns: {missing}")

    if frame.empty:
        raise ValueError(f"{label} contains no rows.")


def atomic_csv(frame: pd.DataFrame, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(destination)


def backup_path(source: Path, backup_root: Path) -> None:
    if not source.exists():
        return

    destination = backup_root / source.name

    if source.is_dir():
        shutil.copytree(source, destination)
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def restore_path(
    original: Path,
    backup_root: Path,
) -> None:
    backup = backup_root / original.name

    if original.exists():
        if original.is_dir():
            shutil.rmtree(original)
        else:
            original.unlink()

    if backup.exists():
        if backup.is_dir():
            shutil.copytree(backup, original)
        else:
            original.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(backup, original)


def run_script(relative_path: str) -> None:
    script = ROOT / relative_path

    if not script.exists():
        raise FileNotFoundError(script)

    print(f"\n{'=' * 65}")
    print(f"RUNNING: {relative_path}")
    print("=" * 65)

    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    if result.stdout:
        print(result.stdout)

    if result.stderr:
        print(result.stderr)

    if result.returncode != 0:
        raise RuntimeError(
            f"{relative_path} failed with exit code "
            f"{result.returncode}."
        )



def download_four_league_current_data() -> None:
    print("\nDOWNLOADING FOUR-LEAGUE CURRENT-SEASON DATA")

    for league, folder in LEAGUES.items():
        base_url = f"{BASE_OM}/{folder}"

        results = download_csv(
            f"{base_url}/results_2627.csv"
        )

        fixtures = download_csv(
            f"{base_url}/fixtures_2627.csv"
        )

        require_columns(
            results,
            [
                "date",
                "home",
                "away",
                "ft_home",
                "ft_away",
                "ft_result",
            ],
            f"{league} current results",
        )

        require_columns(
            fixtures,
            ["date", "time", "home", "away"],
            f"{league} upcoming fixtures",
        )

        # Convert completed results into the internal schema.
        results = results.rename(
            columns={
                "date": "match_date",
                "home": "home_team",
                "away": "away_team",
                "ft_home": "full_time_home_goals",
                "ft_away": "full_time_away_goals",
                "ft_result": "full_time_result",
            }
        )

        # Required by build_league_datasets.py.
        results["season"] = "2026/27"

        # Convert fixtures into the internal schema.
        fixtures = fixtures.rename(
            columns={
                "date": "match_date",
                "time": "kickoff_time",
                "home": "home_team",
                "away": "away_team",
            }
        )

        # Validate required result values.
        results["full_time_home_goals"] = pd.to_numeric(
            results["full_time_home_goals"],
            errors="coerce",
        )

        results["full_time_away_goals"] = pd.to_numeric(
            results["full_time_away_goals"],
            errors="coerce",
        )

        if results[
            [
                "match_date",
                "home_team",
                "away_team",
                "full_time_home_goals",
                "full_time_away_goals",
                "full_time_result",
            ]
        ].isna().any().any():
            raise ValueError(
                f"{league}: missing values in completed results."
            )

        if (
            results[
                ["full_time_home_goals", "full_time_away_goals"]
            ] < 0
        ).any().any():
            raise ValueError(
                f"{league}: negative scores detected."
            )

        if not results["full_time_result"].isin(
            ["H", "D", "A"]
        ).all():
            raise ValueError(
                f"{league}: invalid match result labels."
            )

        # Validate fixtures.
        if fixtures[
            ["match_date", "home_team", "away_team"]
        ].isna().any().any():
            raise ValueError(
                f"{league}: missing values in upcoming fixtures."
            )

        results_path = (
            ROOT / "data" / "leagues" / league
            / "current" / "results_2627.csv"
        )

        fixtures_path = (
            ROOT / "data" / "leagues" / league
            / "current" / "fixtures_2627.csv"
        )

        atomic_csv(results, results_path)
        atomic_csv(fixtures, fixtures_path)

        print(
            f"{league}: downloaded "
            f"{len(results)} results and "
            f"{len(fixtures)} fixtures."
        )

    print("\nAll four league downloads completed.")



def load_epl_normalizer():
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))

    module = importlib.import_module(
        "generate_upcoming_predictions"
    )

    normalizer = getattr(module, "normalize_team", None)

    if not callable(normalizer):
        raise RuntimeError(
            "Could not find normalize_team() in "
            "generate_upcoming_predictions.py."
        )

    return normalizer


def update_epl_data() -> tuple[int, int]:
    print("\nDOWNLOADING AND UPDATING EPL DATA")

    folder_url = f"{BASE_OM}/{EPL_FOLDER}"

    raw_results = download_csv(
        f"{folder_url}/results_2627.csv"
    )

    raw_fixtures = download_csv(
        f"{folder_url}/fixtures_2627.csv"
    )

    require_columns(
        raw_results,
        [
            "date",
            "home",
            "away",
            "ft_home",
            "ft_away",
            "ft_result",
        ],
        "EPL current results",
    )

    require_columns(
        raw_fixtures,
        ["date", "time", "home", "away"],
        "EPL upcoming fixtures",
    )

    normalize_team = load_epl_normalizer()

    # Prepare completed EPL results.
    results = raw_results.copy()

    results["match_date"] = parse_dates(
        results["date"],
        "EPL result dates",
    )

    results["home_team"] = results["home"].map(normalize_team)
    results["away_team"] = results["away"].map(normalize_team)

    results["full_time_home_goals"] = pd.to_numeric(
        results["ft_home"],
        errors="coerce",
    )

    results["full_time_away_goals"] = pd.to_numeric(
        results["ft_away"],
        errors="coerce",
    )

    # Ignore rows without a completed score.
    completed = results.dropna(
        subset=[
            "full_time_home_goals",
            "full_time_away_goals",
        ]
    ).copy()

    if completed.empty:
        raise ValueError("The EPL source contains no completed results.")

    if completed[
        ["match_date", "home_team", "away_team"]
    ].isna().any().any():
        raise ValueError("EPL results contain invalid dates or team names.")

    if (
        completed[
            ["full_time_home_goals", "full_time_away_goals"]
        ] < 0
    ).any().any():
        raise ValueError("EPL results contain negative scores.")

    for column in [
        "full_time_home_goals",
        "full_time_away_goals",
    ]:
        if not np.allclose(
            completed[column],
            completed[column].round(),
        ):
            raise ValueError("EPL results contain non-integer scores.")

        completed[column] = completed[column].astype(int)

    completed["match_date"] = pd.to_datetime(
        completed["match_date"]
    )

    incoming = completed[
        [
            "match_date",
            "home_team",
            "away_team",
            "full_time_home_goals",
            "full_time_away_goals",
        ]
    ].copy()

    # Read and preserve the existing history schema.
    if not EPL_HISTORY.exists():
        raise FileNotFoundError(EPL_HISTORY)

    history = pd.read_csv(EPL_HISTORY)

    required_history = [
        "match_date",
        "home_team",
        "away_team",
        "full_time_home_goals",
        "full_time_away_goals",
    ]

    require_columns(
        history,
        required_history,
        "Existing EPL history",
    )

    history["match_date"] = pd.to_datetime(
        history["match_date"],
        errors="coerce",
    )

    history["home_team"] = history["home_team"].map(normalize_team)
    history["away_team"] = history["away_team"].map(normalize_team)

    if history[required_history].isna().any().any():
        raise ValueError(
            "Existing EPL history has missing required values. "
            "No history changes were made."
        )

    existing_keys = history[MATCH_KEY].copy()
    incoming_keys = incoming[MATCH_KEY].copy()

    existing_keys["match_date"] = pd.to_datetime(
        existing_keys["match_date"]
    )

    incoming_keys["match_date"] = pd.to_datetime(
        incoming_keys["match_date"]
    )

    existing_scores = history[
        MATCH_KEY
        + [
            "full_time_home_goals",
            "full_time_away_goals",
        ]
    ].copy()

    existing_scores["match_date"] = pd.to_datetime(
        existing_scores["match_date"]
    )

    incoming_scores = incoming[
        MATCH_KEY
        + [
            "full_time_home_goals",
            "full_time_away_goals",
        ]
    ].copy()

    incoming_scores["match_date"] = pd.to_datetime(
        incoming_scores["match_date"]
    )

    overlap = incoming_scores.merge(
        existing_scores,
        on=MATCH_KEY,
        how="inner",
        suffixes=("_new", "_existing"),
    )

    conflicts = overlap[
        (
            overlap["full_time_home_goals_new"]
            != overlap["full_time_home_goals_existing"]
        )
        |
        (
            overlap["full_time_away_goals_new"]
            != overlap["full_time_away_goals_existing"]
        )
    ]

    if not conflicts.empty:
        raise ValueError(
            "EPL source disagrees with existing historical scores. "
            "Update cancelled to protect the history file."
        )

    existing_key_set = set(
        zip(
            existing_keys["match_date"],
            existing_keys["home_team"],
            existing_keys["away_team"],
        )
    )

    new_rows = incoming[
        ~incoming.apply(
            lambda row: (
                row["match_date"],
                row["home_team"],
                row["away_team"],
            ) in existing_key_set,
            axis=1,
        )
    ].copy()

    # Preserve all existing columns; new source rows populate the
    # five fields required by the EPL prediction engine.
    if not new_rows.empty:
        for column in history.columns:
            if column not in new_rows.columns:
                new_rows[column] = np.nan

        new_rows = new_rows[history.columns]

        history = pd.concat(
            [history, new_rows],
            ignore_index=True,
        )

    history["match_date"] = pd.to_datetime(
        history["match_date"],
        errors="coerce",
    )

    history = history.sort_values(
        "match_date"
    ).reset_index(drop=True)

    if history.duplicated(MATCH_KEY).any():
        raise ValueError("Duplicate EPL matches found after merging.")

    atomic_csv(history, EPL_HISTORY)

    # Prepare upcoming EPL fixtures using the same team normalizer.
    fixtures = raw_fixtures.copy()

    fixtures["match_date"] = parse_dates(
        fixtures["date"],
        "EPL fixture dates",
    )

    fixtures["home_team"] = fixtures["home"].map(normalize_team)
    fixtures["away_team"] = fixtures["away"].map(normalize_team)

    fixtures = fixtures[
        ["match_date", "home_team", "away_team"]
    ].copy()

    if fixtures.isna().any().any():
        raise ValueError("EPL fixtures contain missing values.")

    if fixtures.duplicated(MATCH_KEY).any():
        raise ValueError("Duplicate EPL fixtures found.")

    if (fixtures["home_team"] == fixtures["away_team"]).any():
        raise ValueError("An EPL fixture has the same home and away team.")

    completed_keys = set(
        zip(
            history["match_date"].dt.strftime("%Y-%m-%d"),
            history["home_team"],
            history["away_team"],
        )
    )

    fixture_keys = list(
        zip(
            fixtures["match_date"],
            fixtures["home_team"],
            fixtures["away_team"],
        )
    )

    overlaps = [
        key for key in fixture_keys
        if key in completed_keys
    ]

    if overlaps:
        raise ValueError(
            "EPL upcoming fixtures overlap completed matches."
        )

    atomic_csv(fixtures, EPL_FIXTURES)

    print(f"EPL completed matches in source: {len(incoming)}")
    print(f"New EPL history rows added: {len(new_rows)}")
    print(f"EPL upcoming fixtures downloaded: {len(fixtures)}")

    return len(new_rows), len(fixtures)


def validate_prediction_file(
    path: Path,
    expected_league: str | None = None,
) -> int:
    if not path.exists():
        raise FileNotFoundError(path)

    predictions = pd.read_csv(path)

    required = [
        "match_date",
        "home_team",
        "away_team",
        *PROBABILITY_COLUMNS,
        "predicted_outcome",
    ]

    require_columns(predictions, required, str(path))

    if predictions[required].isna().any().any():
        raise ValueError(f"Missing prediction values in {path}")

    probabilities = predictions[PROBABILITY_COLUMNS].to_numpy(
        dtype=float
    )

    if not np.isfinite(probabilities).all():
        raise ValueError(f"Non-finite probabilities in {path}")

    if (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError(f"Probability outside 0-1 range in {path}")

    if not np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=0.02,
    ):
        raise ValueError(f"Probabilities do not sum to 1 in {path}")

    if predictions.duplicated(
        ["match_date", "home_team", "away_team"]
    ).any():
        raise ValueError(f"Duplicate predicted fixtures in {path}")

    if expected_league is not None:
        if "league" not in predictions.columns:
            raise ValueError(f"Missing league column in {path}")

        if not predictions["league"].eq(expected_league).all():
            raise ValueError(
                f"Unexpected league values in {path}"
            )

    return len(predictions)


def validate_all_predictions() -> dict[str, int]:
    print("\nVALIDATING ALL FIVE LEAGUES")

    counts = {}

    epl_file = (
        PREDICTION_DIR
        / "upcoming_predictions_2627.csv"
    )

    counts["epl"] = validate_prediction_file(epl_file)

    for league in LEAGUES:
        path = (
            ROOT
            / "data"
            / "leagues"
            / league
            / "predictions"
            / "upcoming_predictions_2627.csv"
        )

        counts[league] = validate_prediction_file(path)

    combined_path = (
        PREDICTION_DIR
        / "multi_league_predictions_2627.csv"
    )

    combined_count = validate_prediction_file(combined_path)

    expected_combined = sum(
        counts[league] for league in LEAGUES
    )

    if combined_count != expected_combined:
        raise ValueError(
            "Combined four-league prediction count does not "
            "match the individual league files."
        )

    print("\nPREDICTION COUNTS")
    for league, count in counts.items():
        print(f"{league}: {count}")

    print(f"Combined four-league file: {combined_count}")
    print(f"Total across all five leagues: {sum(counts.values())}")

    return counts


def main() -> None:
    print("=" * 65)
    print("FIVE-LEAGUE AUTOMATIC DATA AND PREDICTION UPDATE")
    print("=" * 65)

    backup_root = Path(
        tempfile.mkdtemp(prefix="soccer_pipeline_backup_")
    )

    backup_targets = [
        ROOT / "data" / "leagues",
        PREDICTION_DIR,
        EPL_HISTORY,
    ]

    try:
        print("\nCreating rollback backups...")

        for target in backup_targets:
            backup_path(target, backup_root)

        # Refresh current-season source data for the four leagues.
        download_four_league_current_data()

        # Normalize names and rebuild the four league datasets/features.
        run_script("scripts/leagues/normalize_team_names.py")
        run_script("scripts/leagues/build_league_datasets.py")
        run_script("scripts/leagues/build_league_features.py")

        # Update EPL history and its fixture list.
        new_epl_rows, epl_fixture_count = update_epl_data()

        # Generate predictions using existing saved models.
        run_script("scripts/leagues/predict_all_leagues.py")
        run_script("scripts/generate_upcoming_predictions.py")

        # Validate all generated files before declaring success.
        counts = validate_all_predictions()

        status = {
            "status": "success",
            "updated_at_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "prediction_counts": counts,
            "total_predictions": sum(counts.values()),
            "new_epl_history_rows": new_epl_rows,
            "epl_fixture_count": epl_fixture_count,
            "models_retrained": False,
            "models_modified": False,
        }

        PREDICTION_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary_status = STATUS_FILE.with_name(
            STATUS_FILE.name + ".tmp"
        )

        temporary_status.write_text(
            json.dumps(status, indent=2),
            encoding="utf-8",
        )

        temporary_status.replace(STATUS_FILE)

        print("\n" + "=" * 65)
        print("UPDATE COMPLETED SUCCESSFULLY")
        print("=" * 65)
        print(json.dumps(status, indent=2))

    except Exception as error:
        print("\n" + "=" * 65)
        print("UPDATE FAILED — RESTORING PREVIOUS DATA")
        print("=" * 65)
        print(f"Reason: {error}")

        for target in reversed(backup_targets):
            restore_path(target, backup_root)

        print("Previous data and prediction files restored.")
        raise

    finally:
        shutil.rmtree(
            backup_root,
            ignore_errors=True,
        )


if __name__ == "__main__":
    main()
