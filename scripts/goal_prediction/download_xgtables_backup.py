from pathlib import Path
from io import StringIO
from urllib.parse import urljoin
import requests
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

BASE_URL = "https://www.xgtables.io"
SEASON_YEAR = 2026
SEASON_LABEL = "2026_27"

RAW_DIR = ROOT / "data" / "goal_prediction" / "xg_data" / "raw" / "xgtables"
PROCESSED_DIR = ROOT / "data" / "goal_prediction" / "xg_data" / "processed" / "xgtables"

LEAGUES = {
    "Premier League": "epl",
    "La Liga": "la-liga",
    "Serie A": "serie-a",
    "Bundesliga": "bundesliga",
    "Ligue 1": "ligue-1",
}

REQUIRED_COLUMNS = [
    "fixture_id", "date", "status", "home", "away",
    "home_goals", "away_goals", "home_xg", "away_xg",
]

COMPLETED_STATUSES = {
    "full_time",
    "finished",
    "after_extra_time",
    "after_penalties",
}

def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update({
        "User-Agent": "SoccerPredictionPipeline/1.0"
    })

    print("=" * 65)
    print("XGTABLES FIVE-LEAGUE BACKUP DOWNLOADER")
    print("=" * 65)

    index_response = session.get(
        f"{BASE_URL}/data/index.json",
        timeout=30
    )
    index_response.raise_for_status()
    index_data = index_response.json()

    all_frames = []

    for league_name, slug in LEAGUES.items():
        print(f"\nDownloading {league_name}...")

        competition = next(
            (
                item for item in index_data["competitions"]
                if item.get("slug") == slug
            ),
            None
        )

        if competition is None:
            raise ValueError(
                f"League not found in provider index: {league_name}"
            )

        season = next(
            (
                item for item in competition.get("seasons", [])
                if int(item.get("year", -1)) == SEASON_YEAR
            ),
            None
        )

        if season is None:
            raise ValueError(
                f"{SEASON_LABEL} not found for {league_name}"
            )

        csv_url = urljoin(BASE_URL, season["fixtures_csv"])

        response = session.get(csv_url, timeout=60)
        response.raise_for_status()

        raw_df = pd.read_csv(StringIO(response.text))

        missing = [
            col for col in REQUIRED_COLUMNS
            if col not in raw_df.columns
        ]

        if missing:
            raise ValueError(
                f"{league_name}: missing columns {missing}"
            )

        raw_file = RAW_DIR / f"{slug}_{SEASON_LABEL}_fixtures.csv"
        raw_df.to_csv(raw_file, index=False)

        df = raw_df.copy()

        df["league"] = league_name
        df["season"] = SEASON_LABEL
        df["match_date"] = pd.to_datetime(
            df["date"], errors="coerce"
        )

        df["status"] = (
            df["status"].astype("string").str.strip().str.lower()
        )

        df["is_completed"] = df["status"].isin(
            COMPLETED_STATUSES
        )

        for col in [
            "home_goals", "away_goals", "home_xg", "away_xg"
        ]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df["xg_source"] = "Sportmonks via xGTables"
        df["data_provider"] = "xGTables"
        df["season_year"] = SEASON_YEAR

        all_frames.append(df)

        completed = int(df["is_completed"].sum())
        missing_xg = int(
            (
                df["is_completed"]
                & (df["home_xg"].isna() | df["away_xg"].isna())
            ).sum()
        )

        print("Total fixtures:", len(df))
        print("Completed fixtures:", completed)
        print("Scheduled/other fixtures:", len(df) - completed)
        print("Completed fixtures missing xG:", missing_xg)
        print("Raw file:", raw_file)

    combined = pd.concat(all_frames, ignore_index=True)

    combined_file = (
        PROCESSED_DIR /
        f"five_league_xg_{SEASON_LABEL}.csv"
    )

    completed_file = (
        PROCESSED_DIR /
        f"five_league_completed_xg_{SEASON_LABEL}.csv"
    )

    combined.to_csv(combined_file, index=False)

    completed = combined[
        combined["is_completed"]
    ].copy()

    completed.to_csv(completed_file, index=False)

    print("\n" + "=" * 65)
    print("DOWNLOAD COMPLETE")
    print("=" * 65)
    print("All fixtures:", len(combined))
    print("Completed fixtures:", len(completed))
    print("Leagues:", combined["league"].nunique())
    print("Combined file:", combined_file)
    print("Completed-only file:", completed_file)
    print("\nXG SOURCE: Sportmonks via xGTables")
    print("Existing Understat files were not modified.")

if __name__ == "__main__":
    main()
