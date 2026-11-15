from pathlib import Path
import pandas as pd
import re
import unicodedata

XG_FILE = Path(
    "data/goal_prediction/xg_data/processed/xgtables/"
    "historical_rolling/"
    "five_league_historical_xg_rolling_2017_2025.csv"
)

UNMATCHED_FILE = Path(
    "data/goal_prediction/xg_data/reports/matching_audit/"
    "alias_remaining_unmatched_fixtures.csv"
)

def normalize(value):
    value = str(value).strip().casefold()
    value = unicodedata.normalize("NFKD", value)
    value = "".join(
        c for c in value
        if not unicodedata.combining(c)
    )
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()

xg = pd.read_csv(XG_FILE)
unmatched = pd.read_csv(UNMATCHED_FILE)

epl_xg = xg[xg["league_slug"] == "epl"]

xg_teams = sorted(
    set(epl_xg["home"].dropna().astype(str))
    | set(epl_xg["away"].dropna().astype(str))
)

epl_unmatched = unmatched[
    unmatched["league"] == "epl"
]

goal_teams = sorted(
    set(epl_unmatched["home_team"].dropna().astype(str))
    | set(epl_unmatched["away_team"].dropna().astype(str))
)

xg_normalized = {
    normalize(team): team
    for team in xg_teams
}

print("=" * 90)
print("EXACT HISTORICAL UNDERSTAT EPL TEAM NAMES")
print("=" * 90)

for team in xg_teams:
    print(team)

print("\n" + "=" * 90)
print("UNMATCHED EPL GOAL NAMES AND NORMALIZED MATCH")
print("=" * 90)

for team in goal_teams:
    target = xg_normalized.get(normalize(team))
    status = f"EXACT: {target}" if target else "NEEDS ALIAS"
    print(f"{team:30} -> {status}")

print("\n" + "=" * 90)
print("UNMATCHED EPL FIXTURES BY YEAR")
print("=" * 90)

epl_unmatched["match_date"] = pd.to_datetime(
    epl_unmatched["match_date"],
    errors="coerce"
)

print(
    epl_unmatched.assign(
        year=epl_unmatched["match_date"].dt.year
    )
    .groupby(["split", "year"])
    .size()
    .to_string()
)

print("\nNo files modified.")
