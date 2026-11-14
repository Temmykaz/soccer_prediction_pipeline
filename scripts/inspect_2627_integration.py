from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

historical_file = ROOT / "data/processed/epl_historical_matches.csv"
current_file = ROOT / "data/raw/open_matchday/2627/results_2627.csv"

historical = pd.read_csv(historical_file)
current = pd.read_csv(current_file)

print("=" * 65)
print("HISTORICAL DATASET")
print("=" * 65)

print("Rows:", len(historical))
print("Columns:", len(historical.columns))
print("Latest date:", pd.to_datetime(
    historical["match_date"], errors="coerce"
).max())

print("\nHistorical columns:")
print(historical.columns.tolist())

print("\n" + "=" * 65)
print("2026/27 RESULTS")
print("=" * 65)

print("Rows:", len(current))
print("Columns:", len(current.columns))
print("Date range:",
      current["date"].min(), "to", current["date"].max())

print("\nCurrent-season columns:")
print(current.columns.tolist())

print("\nResult values:")
print(current["ft_result"].value_counts(dropna=False))

print("\nTeam names:")
teams = sorted(set(current["home"].dropna()) |
               set(current["away"].dropna()))
print(teams)

print("\n" + "=" * 65)
print("DATA QUALITY CHECKS")
print("=" * 65)

required = ["date", "home", "away", "ft_home", "ft_away", "ft_result"]

print("Missing required columns:",
      [c for c in required if c not in current.columns])

print("Missing required values:")
print(current[required].isna().sum())

print("Duplicate current-season fixtures:",
      current.duplicated(["date", "home", "away"]).sum())

historical_keys = set(zip(
    pd.to_datetime(historical["match_date"]).dt.strftime("%Y-%m-%d"),
    historical["home_team"],
    historical["away_team"],
))

current_keys = set(zip(
    pd.to_datetime(current["date"]).dt.strftime("%Y-%m-%d"),
    current["home"],
    current["away"],
))

print("Fixtures overlapping historical data:",
      len(historical_keys & current_keys))

print("\nHistorical result values:")
print(historical["full_time_result"].value_counts(dropna=False))

print("\nInspection completed.")