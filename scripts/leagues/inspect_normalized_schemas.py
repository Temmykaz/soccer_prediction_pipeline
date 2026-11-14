
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data" / "leagues"

LEAGUES = ["laliga", "bundesliga", "serie_a", "ligue_1"]

for league in LEAGUES:
    print("\n" + "=" * 70)
    print(league.upper())
    print("=" * 70)

    files = [
        BASE / league / "current" / "normalized" / "results_2627.csv",
        BASE / league / "current" / "normalized" / "fixtures_2627.csv",
    ]

    historical_files = sorted(
        (BASE / league / "historical").glob("results_*.csv")
    )

    if historical_files:
        files.append(historical_files[-1])

    for file in files:
        print(f"\nFILE: {file.relative_to(ROOT)}")

        if not file.exists():
            print("MISSING FILE")
            continue

        df = pd.read_csv(file)

        print("Rows:", len(df))
        print("Columns:", list(df.columns))
        print("\nData types:")
        print(df.dtypes.to_string())
        print("\nFirst two rows:")
        print(df.head(2).to_string(index=False))
