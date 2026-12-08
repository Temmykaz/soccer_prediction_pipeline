
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen
import time

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "data" / "leagues"

LEAGUES = {
    "laliga": {
        "football_data_code": "SP1",
        "open_matchday_folder": "ESP_1_la-liga",
    },
    "bundesliga": {
        "football_data_code": "D1",
        "open_matchday_folder": "GER_1_bundesliga",
    },
    "serie_a": {
        "football_data_code": "I1",
        "open_matchday_folder": "ITA_1_serie-a",
    },
    "ligue_1": {
        "football_data_code": "F1",
        "open_matchday_folder": "FRA_1_ligue-1",
    },
    "championship": {
        "football_data_code": "E1",
        "open_matchday_folder": "ENG_2_championship",
    },
    "eredivisie": {
        "football_data_code": "N1",
        "open_matchday_folder": "NED_1_eredivisie",
    },
    "primeira_liga": {
        "football_data_code": "P1",
        "open_matchday_folder": "POR_1_primeira-liga",
    },
    "pro_league": {
        "football_data_code": "B1",
        "open_matchday_folder": "BEL_1_pro-league",
    },
    "super_lig": {
        "football_data_code": "T1",
        "open_matchday_folder": "TUR_1_super-lig",
    },
    "scottish_premiership": {
        "football_data_code": "SC0",
        "open_matchday_folder": "SCO_1_premiership",
    },
}

BASE_FD = "https://www.football-data.co.uk/mmz4281"
BASE_OM = (
    "https://raw.githubusercontent.com/"
    "oladeeayo/open-matchday/master/data"
)


def download_bytes(url):
    request = Request(
        url,
        headers={"User-Agent": "SoccerAnalysisResearch/1.0"},
    )

    with urlopen(request, timeout=30) as response:
        return response.read()


def normalize_historical(data, season):
    df = pd.read_csv(BytesIO(data), encoding="latin1")

    required = [
        "Date", "HomeTeam", "AwayTeam",
        "FTHG", "FTAG", "FTR",
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Historical file missing columns: {missing}")

    result = pd.DataFrame({
        "match_date": pd.to_datetime(
            df["Date"], dayfirst=True, errors="coerce"
        ),
        "home_team": df["HomeTeam"].astype("string").str.strip(),
        "away_team": df["AwayTeam"].astype("string").str.strip(),
        "full_time_home_goals": pd.to_numeric(
            df["FTHG"], errors="coerce"
        ),
        "full_time_away_goals": pd.to_numeric(
            df["FTAG"], errors="coerce"
        ),
        "full_time_result": df["FTR"].astype("string").str.strip(),
    })

    result = result.dropna(
        subset=[
            "match_date",
            "home_team",
            "away_team",
            "full_time_home_goals",
            "full_time_away_goals",
            "full_time_result",
        ]
    )

    result["full_time_home_goals"] = (
        result["full_time_home_goals"].astype(int)
    )
    result["full_time_away_goals"] = (
        result["full_time_away_goals"].astype(int)
    )

    result = result[
        result["full_time_result"].isin(["H", "D", "A"])
    ].copy()

    result["season"] = season

    return result.sort_values("match_date").reset_index(drop=True)


def normalize_current_results(url):
    df = pd.read_csv(url)

    required = [
        "date", "home", "away",
        "ft_home", "ft_away", "ft_result",
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Current results missing columns: {missing}")

    result = pd.DataFrame({
        "match_date": pd.to_datetime(df["date"], errors="coerce"),
        "home_team": df["home"].astype("string").str.strip(),
        "away_team": df["away"].astype("string").str.strip(),
        "full_time_home_goals": pd.to_numeric(
            df["ft_home"], errors="coerce"
        ),
        "full_time_away_goals": pd.to_numeric(
            df["ft_away"], errors="coerce"
        ),
        "full_time_result": df["ft_result"].astype("string").str.strip(),
    })

    result = result.dropna(
        subset=[
            "match_date",
            "home_team",
            "away_team",
            "full_time_home_goals",
            "full_time_away_goals",
            "full_time_result",
        ]
    )

    result["full_time_home_goals"] = (
        result["full_time_home_goals"].astype(int)
    )
    result["full_time_away_goals"] = (
        result["full_time_away_goals"].astype(int)
    )

    result = result[
        result["full_time_result"].isin(["H", "D", "A"])
    ].copy()

    result["season"] = "2627"

    return result.sort_values("match_date").reset_index(drop=True)


def normalize_fixtures(url):
    df = pd.read_csv(url)

    required = ["date", "home", "away"]
    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Fixture file missing columns: {missing}")

    result = pd.DataFrame({
        "match_date": pd.to_datetime(df["date"], errors="coerce"),
        "kickoff_time": (
            df["time"].astype("string").str.strip()
            if "time" in df.columns
            else ""
        ),
        "home_team": df["home"].astype("string").str.strip(),
        "away_team": df["away"].astype("string").str.strip(),
    })

    result = result.dropna(
        subset=["match_date", "home_team", "away_team"]
    )

    return result.sort_values(
        ["match_date", "home_team"]
    ).reset_index(drop=True)


def download_league(slug, config):
    print("\n" + "=" * 60)
    print(f"LEAGUE: {slug.upper()}")
    print("=" * 60)

    league_dir = OUTPUT / slug
    historical_dir = league_dir / "historical"
    current_dir = league_dir / "current"

    historical_dir.mkdir(parents=True, exist_ok=True)
    current_dir.mkdir(parents=True, exist_ok=True)

    successful_seasons = []
    failed_seasons = []

    # Historical seasons: 2010/11 through 2025/26.
    for year in range(2010, 2026):
        season = f"{year % 100:02d}{(year + 1) % 100:02d}"

        url = (
            f"{BASE_FD}/{season}/"
            f"{config['football_data_code']}.csv"
        )

        try:
            content = download_bytes(url)
            clean = normalize_historical(content, season)

            if clean.empty:
                failed_seasons.append(season)
                print(f"EMPTY: {season}")
                continue

            destination = (
                historical_dir / f"results_{season}.csv"
            )

            clean.to_csv(destination, index=False)

            successful_seasons.append(season)

            print(
                f"OK: {season} | "
                f"{len(clean)} completed matches"
            )

            time.sleep(0.3)

        except Exception as error:
            failed_seasons.append(season)
            print(f"SKIPPED: {season} | {error}")

    # Current 2026/27 season.
    folder = config["open_matchday_folder"]

    results_url = (
        f"{BASE_OM}/{folder}/results_2627.csv"
    )

    fixtures_url = (
        f"{BASE_OM}/{folder}/fixtures_2627.csv"
    )

    try:
        current_results = normalize_current_results(results_url)

        current_results.to_csv(
            current_dir / "results_2627.csv",
            index=False,
        )

        print(
            f"CURRENT RESULTS: "
            f"{len(current_results)} completed matches"
        )

    except Exception as error:
        print(f"CURRENT RESULTS ERROR: {error}")

    try:
        fixtures = normalize_fixtures(fixtures_url)

        fixtures.to_csv(
            current_dir / "fixtures_2627.csv",
            index=False,
        )

        print(f"UPCOMING FIXTURES: {len(fixtures)}")

    except Exception as error:
        print(f"FIXTURE ERROR: {error}")

    print(f"\nSuccessful historical seasons: {len(successful_seasons)}")
    print(f"Skipped historical seasons: {len(failed_seasons)}")


def main():
    print("FOUR-LEAGUE DATA DOWNLOAD")
    print("The existing EPL folders and models will not be modified.")

    for slug, config in LEAGUES.items():
        download_league(slug, config)

    print("\n" + "=" * 60)
    print("DOWNLOAD PROCESS FINISHED")
    print(f"Output directory: {OUTPUT}")
    print("=" * 60)


if __name__ == "__main__":
    main()
