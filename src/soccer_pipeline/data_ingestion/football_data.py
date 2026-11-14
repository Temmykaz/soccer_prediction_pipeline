"""Load and validate locally downloaded Football-Data.co.uk EPL CSV files."""
from __future__ import annotations
import json

from pathlib import Path
import re
import pandas as pd

COLUMN_MAP = {
    "Div": "division", "Date": "match_date", "Time": "kickoff_time",
    "HomeTeam": "home_team", "AwayTeam": "away_team",
    "FTHG": "full_time_home_goals", "FTAG": "full_time_away_goals",
    "FTR": "full_time_result", "HTHG": "half_time_home_goals",
    "HTAG": "half_time_away_goals", "HTR": "half_time_result",
    "Referee": "referee", "HS": "home_shots", "AS": "away_shots",
    "HST": "home_shots_on_target", "AST": "away_shots_on_target",
    "HC": "home_corners", "AC": "away_corners", "HF": "home_fouls",
    "AF": "away_fouls", "HY": "home_yellow_cards", "AY": "away_yellow_cards",
    "HR": "home_red_cards", "AR": "away_red_cards",
    "B365H": "odds_b365_home", "B365D": "odds_b365_draw",
    "B365A": "odds_b365_away",
}
REQUIRED = {
    "match_date", "home_team", "away_team",
    "full_time_home_goals", "full_time_away_goals",
}
NUMERIC = [
    "full_time_home_goals", "full_time_away_goals",
    "half_time_home_goals", "half_time_away_goals",
    "home_shots", "away_shots", "home_shots_on_target",
    "away_shots_on_target", "home_corners", "away_corners",
    "home_fouls", "away_fouls", "home_yellow_cards",
    "away_yellow_cards", "home_red_cards", "away_red_cards",
    "odds_b365_home", "odds_b365_draw", "odds_b365_away",
]


def _season_code(path: Path) -> str:
    for part in (path.parent.name, path.stem):
        match = re.search(r"(?<!\d)(\d{4})(?!\d)", part)
        if match:
            return match.group(1)
    return "unknown"


def load_season_csv(path: str | Path) -> pd.DataFrame:
    """Read one season CSV, standardise known columns and preserve nulls."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)

    last_error = None
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            frame = pd.read_csv(source, encoding=encoding, low_memory=False)
            break
        except UnicodeDecodeError as exc:
            last_error = exc
    else:
        raise ValueError(f"Unable to decode {source}") from last_error

    frame.columns = [str(c).strip() for c in frame.columns]
    frame = frame.rename(columns={k: v for k, v in COLUMN_MAP.items()
                                  if k in frame.columns})
    missing = sorted(REQUIRED - set(frame.columns))
    if missing:
        raise ValueError(f"{source.name} missing required columns: {missing}")

    # Remove completely blank records before processing.
    frame = frame.dropna(
        subset=["Date" if "Date" in frame.columns else "match_date",
                "HomeTeam" if "HomeTeam" in frame.columns else "home_team",
                "AwayTeam" if "AwayTeam" in frame.columns else "away_team"],
        how="all",
    ).copy()

    frame["match_date"] = pd.to_datetime(
        frame["match_date"], dayfirst=True, errors="coerce"
    )
    for column in NUMERIC:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

    if "full_time_result" not in frame.columns:
        frame["full_time_result"] = pd.NA
    missing_result = frame["full_time_result"].isna()
    for idx in frame.index[missing_result]:
        home = frame.at[idx, "full_time_home_goals"]
        away = frame.at[idx, "full_time_away_goals"]
        if pd.notna(home) and pd.notna(away):
            frame.at[idx, "full_time_result"] = (
                "H" if home > away else "A" if home < away else "D"
            )

    frame["season_code"] = _season_code(source)
    frame["source_file"] = source.name
    return frame


def discover_season_files(raw_dir: str | Path) -> list[Path]:
    """Find CSV inputs recursively; never modify source files."""
    root = Path(raw_dir)
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("*.csv")
                  if p.is_file() and p.name.lower() != "combined.csv")


def build_historical_dataset(raw_dir: str | Path) -> tuple[pd.DataFrame, dict]:
    paths = discover_season_files(raw_dir)
    if not paths:
        raise FileNotFoundError(
            f"No season CSV files found under {raw_dir}. "
            "Place each EPL E0.csv in data/raw/football_data/<season>/."
        )

    data = pd.concat([load_season_csv(p) for p in paths],
                     ignore_index=True, sort=False)
    duplicate_mask = data.duplicated(
        ["match_date", "home_team", "away_team"], keep=False
    )
    bad_score = (
        data["full_time_home_goals"].isna()
        | data["full_time_away_goals"].isna()
        | (data["full_time_home_goals"] < 0)
        | (data["full_time_away_goals"] < 0)
    )
    report = {
        "files_loaded": len(paths),
        "rows_loaded": int(len(data)),
        "seasons_found": sorted(data["season_code"].dropna().unique().tolist()),
        "duplicate_fixture_rows": int(duplicate_mask.sum()),
        "invalid_or_missing_score_rows": int(bad_score.sum()),
        "missing_values_by_column": {
            str(k): int(v) for k, v in data.isna().sum().items() if v
        },
    }
    return data, report


def save_historical_dataset(raw_dir: str | Path,
                            processed_dir: str | Path) -> dict:
    """Save combined CSV and JSON quality report."""
    import json

    data, report = build_historical_dataset(raw_dir)
    output = Path(processed_dir)
    output.mkdir(parents=True, exist_ok=True)
    csv_path = output / "epl_historical_matches.csv"
    report_path = output / "epl_data_quality_report.json"
    data.to_csv(csv_path, index=False, date_format="%Y-%m-%d")
    report["output_dataset"] = str(csv_path)
    report["output_report"] = str(report_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
