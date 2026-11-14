
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

LEAGUES = [
    "laliga",
    "bundesliga",
    "serie_a",
    "ligue_1",
]

for league in LEAGUES:
    path = (
        ROOT / "data" / "leagues" / league
        / "processed" / "match_features.csv"
    )

    df = pd.read_csv(path)

    print("\n" + "=" * 55)
    print(league.upper())
    print("=" * 55)

    distribution = (
        df["target"]
        .value_counts(normalize=True)
        .sort_index()
    )

    print("\nTarget distribution:")

    for outcome, proportion in distribution.items():
        print(f"{outcome}: {proportion:.4%}")

    baseline = distribution.max()

    print(f"\nMajority baseline accuracy: {baseline:.4%}")
    print(f"Total matches: {len(df)}")
