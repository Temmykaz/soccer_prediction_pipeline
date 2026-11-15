from pathlib import Path
import pandas as pd

REPORT_DIR = Path(
    "data/goal_prediction/xg_data/reports/matching_audit"
)

UNMATCHED_FILE = REPORT_DIR / "alias_remaining_unmatched_fixtures.csv"
XG_FILE = Path(
    "data/goal_prediction/xg_data/processed/xgtables/"
    "historical_rolling/"
    "five_league_historical_xg_rolling_2017_2025.csv"
)

if not UNMATCHED_FILE.exists():
    raise FileNotFoundError(UNMATCHED_FILE)

unmatched = pd.read_csv(UNMATCHED_FILE)
xg = pd.read_csv(XG_FILE)

unmatched["match_date"] = pd.to_datetime(
    unmatched["match_date"], errors="coerce"
)

xg["date"] = pd.to_datetime(xg["date"], errors="coerce")

xg_end = xg["date"].max()

print("=" * 100)
print("UNMATCHED FIXTURE DATE AND TEAM DIAGNOSTIC")
print("=" * 100)

print("\nHistorical xG coverage:")
print("First date:", xg["date"].min())
print("Last date: ", xg_end)

print("\nTotal unmatched fixtures:", len(unmatched))

# 1. Determine how many unmatched fixtures are beyond xG coverage.
unmatched["after_xg_coverage"] = unmatched["match_date"] > xg_end

print("\n" + "=" * 100)
print("UNMATCHED FIXTURES BY LEAGUE AND SPLIT")
print("=" * 100)

summary = (
    unmatched.groupby(["league", "split"], dropna=False)
    .agg(
        unmatched_fixtures=("match_date", "size"),
        first_unmatched_date=("match_date", "min"),
        last_unmatched_date=("match_date", "max"),
        after_xg_coverage=("after_xg_coverage", "sum"),
    )
    .reset_index()
)

print(summary.to_string(index=False))

summary.to_csv(
    REPORT_DIR / "unmatched_date_diagnostic.csv",
    index=False
)

# 2. Inspect unmatched team names, separately for each league.
print("\n" + "=" * 100)
print("UNMATCHED TEAM NAME FREQUENCIES")
print("=" * 100)

team_records = []

for league in sorted(unmatched["league"].dropna().unique()):

    part = unmatched[unmatched["league"] == league]

    print("\n" + "-" * 85)
    print("LEAGUE:", league)
    print("-" * 85)

    home_counts = part["home_team"].value_counts()
    away_counts = part["away_team"].value_counts()

    combined = home_counts.add(away_counts, fill_value=0)
    combined = combined.sort_values(ascending=False)

    for team, count in combined.items():

        print(f"{team}: {int(count)} appearances")

        team_records.append({
            "league": league,
            "team_name": team,
            "unmatched_appearances": int(count),
        })

teams_df = pd.DataFrame(team_records)

teams_df.to_csv(
    REPORT_DIR / "unmatched_team_frequency_diagnostic.csv",
    index=False
)

# 3. Inspect the actual unmatched fixture dates by season/year.
print("\n" + "=" * 100)
print("UNMATCHED FIXTURES BY CALENDAR YEAR")
print("=" * 100)

unmatched["year"] = unmatched["match_date"].dt.year

year_summary = (
    unmatched.groupby(["league", "split", "year"], dropna=False)
    .size()
    .reset_index(name="unmatched_fixtures")
)

print(year_summary.to_string(index=False))

year_summary.to_csv(
    REPORT_DIR / "unmatched_year_diagnostic.csv",
    index=False
)

# 4. Inspect the most frequent unmatched fixture pairs.
print("\n" + "=" * 100)
print("MOST FREQUENT UNMATCHED FIXTURE PAIRS")
print("=" * 100)

pairs = (
    unmatched.groupby(
        ["league", "home_team", "away_team"],
        dropna=False
    )
    .size()
    .reset_index(name="appearances")
    .sort_values("appearances", ascending=False)
)

print(pairs.head(50).to_string(index=False))

pairs.to_csv(
    REPORT_DIR / "unmatched_fixture_pair_diagnostic.csv",
    index=False
)

# 5. Separate potentially recoverable historical gaps from
#    fixtures occurring after the available xG source ends.
before_cutoff = unmatched[
    unmatched["match_date"].notna()
    & (unmatched["match_date"] <= xg_end)
]

after_cutoff = unmatched[
    unmatched["match_date"].notna()
    & (unmatched["match_date"] > xg_end)
]

print("\n" + "=" * 100)
print("FINAL DIAGNOSTIC COUNTS")
print("=" * 100)

print("Unmatched on/before xG end date:", len(before_cutoff))
print("Unmatched after xG end date:   ", len(after_cutoff))

print("\nReports saved in:")
print(REPORT_DIR)

print("\nNo original datasets were modified.")
print("No aliases were added.")
print("No models were trained.")

