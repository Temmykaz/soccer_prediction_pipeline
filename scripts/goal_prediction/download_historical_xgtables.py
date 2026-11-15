from pathlib import Path
from io import StringIO
from urllib.parse import urljoin
import json
import time

import pandas as pd
import requests


ROOT = Path(__file__).resolve().parents[2]

BASE_URL = "https://www.xgtables.io"
INDEX_URL = f"{BASE_URL}/history/index.json"

RAW_DIR = (
    ROOT / "data" / "goal_prediction" / "xg_data"
    / "raw" / "xgtables" / "historical_understat"
)

PROCESSED_DIR = (
    ROOT / "data" / "goal_prediction" / "xg_data"
    / "processed" / "xgtables" / "historical_understat"
)

LEAGUES = {
    "epl": "Premier League",
    "la-liga": "La Liga",
    "serie-a": "Serie A",
    "bundesliga": "Bundesliga",
    "ligue-1": "Ligue 1",
}

REQUIRED_COLUMNS = [
    "provider",
    "competition",
    "season",
    "fixture_id",
    "date",
    "home",
    "away",
    "score",
    "home_xg",
    "away_xg",
]

SLEEP_SECONDS = 0.15


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update({
        "User-Agent": "SoccerPredictionPipeline/1.0"
    })

    print("=" * 85)
    print("HISTORICAL XGTABLES UNDERSTAT DOWNLOADER")
    print("=" * 85)

    response = session.get(INDEX_URL, timeout=30)
    response.raise_for_status()

    archive = response.json()
    records = archive.get("seasons", [])

    all_frames = []
    reports = []

    print("\nProvider:", archive.get("provider"))
    print("Series:", archive.get("series"))
    print("Archive records:", len(records))

    for league_slug, league_name in LEAGUES.items():

        league_records = [
            item for item in records
            if item.get("league") == league_slug
        ]

        print("\n" + "-" * 75)
        print("LEAGUE:", league_name)
        print("Available seasons:", len(league_records))

        for record in sorted(
            league_records,
            key=lambda item: int(item["season"])
        ):
            year = int(record["season"])
            season_label = f"{year}_{str(year + 1)[-2:]}"

            relative_path = record["downloads"]["fixtures.csv"]
            csv_url = urljoin(
                INDEX_URL,
                relative_path
            )

            print(
                f"\nDownloading {league_name} "
                f"{season_label}..."
            )

            try:
                csv_response = session.get(
                    csv_url,
                    timeout=60
                )
                csv_response.raise_for_status()

                raw_df = pd.read_csv(
                    StringIO(csv_response.text)
                )

                missing_columns = [
                    col for col in REQUIRED_COLUMNS
                    if col not in raw_df.columns
                ]

                if missing_columns:
                    raise ValueError(
                        f"Missing columns: {missing_columns}"
                    )

                # Preserve original archive CSV separately.
                season_dir = (
                    RAW_DIR / league_slug / str(year)
                )
                season_dir.mkdir(
                    parents=True,
                    exist_ok=True
                )

                raw_file = season_dir / "fixtures.csv"

                raw_df.to_csv(
                    raw_file,
                    index=False
                )

                # Build enriched analytical copy.
                df = raw_df.copy()

                df["league"] = league_name
                df["league_slug"] = league_slug
                df["season_year"] = year
                df["season_label"] = season_label
                df["match_date"] = pd.to_datetime(
                    df["date"],
                    errors="coerce"
                )

                df["xg_source"] = "Understat"
                df["data_provider"] = "xGTables historical archive"

                for col in [
                    "home_xg",
                    "away_xg",
                    "home_published_xg",
                    "away_published_xg",
                ]:
                    if col in df.columns:
                        df[col] = pd.to_numeric(
                            df[col],
                            errors="coerce"
                        )

                expected = int(record.get("fixtures", 0))
                actual = len(df)

                missing_xg = int(
                    (
                        df["home_xg"].isna()
                        | df["away_xg"].isna()
                    ).sum()
                )

                negative_xg = int(
                    (
                        (df["home_xg"] < 0)
                        | (df["away_xg"] < 0)
                    ).sum()
                )

                duplicate_ids = int(
                    df["fixture_id"].duplicated().sum()
                )

                missing_dates = int(
                    df["match_date"].isna().sum()
                )

                report = {
                    "league": league_name,
                    "league_slug": league_slug,
                    "season_year": year,
                    "season_label": season_label,
                    "expected_fixtures": expected,
                    "downloaded_fixtures": actual,
                    "fixture_count_match": actual == expected,
                    "missing_xg": missing_xg,
                    "negative_xg": negative_xg,
                    "duplicate_fixture_ids": duplicate_ids,
                    "missing_dates": missing_dates,
                    "first_match_date": (
                        df["match_date"].min().strftime("%Y-%m-%d")
                        if df["match_date"].notna().any()
                        else None
                    ),
                    "last_match_date": (
                        df["match_date"].max().strftime("%Y-%m-%d")
                        if df["match_date"].notna().any()
                        else None
                    ),
                    "raw_file": str(raw_file.relative_to(ROOT)),
                    "download_url": csv_url,
                }

                reports.append(report)
                all_frames.append(df)

                print("Expected:", expected)
                print("Downloaded:", actual)
                print("Missing xG:", missing_xg)
                print("Negative xG:", negative_xg)
                print("Duplicate IDs:", duplicate_ids)
                print("Saved:", raw_file)

            except Exception as exc:
                print("ERROR:", league_name, season_label)
                print(str(exc))

                reports.append({
                    "league": league_name,
                    "league_slug": league_slug,
                    "season_year": year,
                    "season_label": season_label,
                    "expected_fixtures": int(
                        record.get("fixtures", 0)
                    ),
                    "downloaded_fixtures": 0,
                    "fixture_count_match": False,
                    "error": str(exc),
                })

            time.sleep(SLEEP_SECONDS)

    print("\n" + "=" * 85)
    print("BUILDING COMBINED HISTORICAL DATASET")
    print("=" * 85)

    if not all_frames:
        raise RuntimeError(
            "No historical fixture files were downloaded."
        )

    combined = pd.concat(
        all_frames,
        ignore_index=True
    )

    combined = combined.sort_values(
        ["league", "match_date", "fixture_id"]
    ).reset_index(drop=True)

    # Check duplicate composite fixture keys.
    duplicate_mask = combined.duplicated(
        subset=[
            "league_slug",
            "season_year",
            "fixture_id",
        ],
        keep=False
    )

    duplicate_total = int(duplicate_mask.sum())

    combined_file = (
        PROCESSED_DIR /
        "five_league_historical_xg_2017_2025.csv"
    )

    combined.to_csv(
        combined_file,
        index=False
    )

    report_df = pd.DataFrame(reports)

    report_file = (
        PROCESSED_DIR /
        "historical_xg_download_validation.csv"
    )

    report_df.to_csv(
        report_file,
        index=False
    )

    expected_total = sum(
        int(item.get("fixtures", 0))
        for item in records
        if item.get("league") in LEAGUES
    )

    metadata = {
        "dataset": "Five-league historical xG archive",
        "provider": archive.get("provider"),
        "series": archive.get("series"),
        "source": "Understat via xGTables historical archive",
        "season_range": "2017/18 to 2025/26",
        "archive_records": len(records),
        "downloaded_records": len(all_frames),
        "expected_fixture_total": expected_total,
        "actual_fixture_total": len(combined),
        "duplicate_fixture_rows": duplicate_total,
        "league_counts": (
            combined["league"].value_counts().to_dict()
        ),
        "season_counts": {
            f"{league}|{season}": int(count)
            for (league, season), count in combined.groupby(
                ["league", "season_label"]
            ).size().items()
        },
        "combined_file": str(combined_file.relative_to(ROOT)),
        "validation_file": str(report_file.relative_to(ROOT)),
        "xg_definition_for_initial_experiment": (
            "home_xg and away_xg"
        ),
        "published_xg_preserved": True,
        "production_models_modified": False,
        "original_feature_files_modified": False,
    }

    metadata_file = (
        PROCESSED_DIR /
        "historical_xg_metadata.json"
    )

    with open(
        metadata_file,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(metadata, f, indent=2, default=str)

    print("\nTOTAL EXPECTED FIXTURES:", expected_total)
    print("TOTAL DOWNLOADED FIXTURES:", len(combined))
    print("TOTAL ARCHIVE RECORDS:", len(all_frames))
    print("DUPLICATE FIXTURE ROWS:", duplicate_total)

    print("\nLEAGUE COUNTS:")
    print(
        combined["league"].value_counts().to_string()
    )

    print("\nSEASON COUNTS:")
    print(
        combined.groupby(
            ["league", "season_label"]
        ).size().to_string()
    )

    print("\nMISSING XG:")
    print(
        combined[["home_xg", "away_xg"]]
        .isna()
        .sum()
        .to_string()
    )

    print("\nNEGATIVE XG:")
    print(
        (
            combined[["home_xg", "away_xg"]] < 0
        ).sum().to_string()
    )

    print("\nOUTPUT FILES:")
    print("Combined:", combined_file)
    print("Validation:", report_file)
    print("Metadata:", metadata_file)

    print("\n" + "=" * 85)
    print("HISTORICAL DOWNLOAD FINISHED")
    print("=" * 85)

    if len(all_frames) != 45:
        print("WARNING: Expected 45 successful league-season downloads.")

    if len(combined) != expected_total:
        print("WARNING: Downloaded total differs from archive index.")

    if duplicate_total:
        print("WARNING: Duplicate fixture keys detected.")


if __name__ == "__main__":
    main()
