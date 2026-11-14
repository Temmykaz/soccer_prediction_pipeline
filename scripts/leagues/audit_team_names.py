
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data" / "leagues"

LEAGUES = [
    "laliga",
    "bundesliga",
    "serie_a",
    "ligue_1",
]

for league in LEAGUES:
    print("\n" + "=" * 65)
    print(league.upper())
    print("=" * 65)

    historical_dir = BASE / league / "historical"

    historical_frames = [
        pd.read_csv(file)
        for file in sorted(historical_dir.glob("results_*.csv"))
    ]

    historical = pd.concat(
        historical_frames,
        ignore_index=True,
    )

    current = pd.read_csv(
        BASE / league / "current" / "results_2627.csv"
    )

    historical_teams = sorted(
        set(historical["home_team"])
        | set(historical["away_team"])
    )

    current_teams = sorted(
        set(current["home_team"])
        | set(current["away_team"])
    )

    print("\nHISTORICAL TEAM NAMES:")
    for team in historical_teams:
        print("  ", team)

    print("\nCURRENT TEAM NAMES:")
    for team in current_teams:
        print("  ", team)
