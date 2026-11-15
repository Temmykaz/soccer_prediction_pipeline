
from pathlib import Path
import pandas as pd
import unicodedata
import re

# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"

FILES = {
    "La Liga": DATA_DIR / "leagues/laliga/processed/match_features.csv",
    "Bundesliga": DATA_DIR / "leagues/bundesliga/processed/match_features.csv",
    "Serie A": DATA_DIR / "leagues/serie_a/processed/match_features.csv",
    "Ligue 1": DATA_DIR / "leagues/ligue_1/processed/match_features.csv",
}

XG_PATH = (
    DATA_DIR
    / "goal_prediction/xg_data/processed/xgtables/"
    / "five_league_completed_xg_2026_27.csv"
)

# ============================================================
# TEAM NAME NORMALIZATION
# ============================================================


def norm(value):
    value = unicodedata.normalize("NFKD", str(value))

    value = "".join(
        c for c in value
        if not unicodedata.combining(c)
    )

    return re.sub(
        r"[^a-z0-9]",
        "",
        value.casefold()
    )


# All alias keys and values are ASCII-only.
# Keys are normalized xGTables team names.
# Values are normalized feature-file team names.

ALIASES = {
    "La Liga": {
        "athleticclub": "athbilbao",
        "atleticodemadrid": "athmadrid",
        "celtadevigo": "celta",
        "deportivoacoruna": "lacoruna",
        "deportivoalaves": "alaves",
        "espanyol": "espanol",
        "fcbarcelona": "barcelona",
        "racingsantander": "santander",
        "rayovallecano": "vallecano",
        "realbetis": "betis",
        "realsociedad": "sociedad",
    },

    "Bundesliga": {
        "bayer04leverkusen": "leverkusen",
        "borussiadortmund": "dortmund",
        "borussiamonchengladbach": "mgladbach",
        "eintrachtfrankfurt": "einfrankfurt",
        "elversberg": "sv07elversberg",
        "fcaugsburg": "augsburg",
        "fcbayernmunchen": "bayernmunich",
        "fckoln": "fckoln",
        "fcunionberlin": "unionberlin",
        "fsvmainz05": "mainz",
        "hamburgersv": "hamburg",
        "scfreiburg": "freiburg",
        "tsghoffenheim": "hoffenheim",
        "vfbstuttgart": "stuttgart",
    },

    "Serie A": {
        "acmilan": "milan",
    },

    "Ligue 1": {
        "angerssco": "angers",
        "losclille": "lille",
        "lemans": "lemansfc",
        "olympiquelyonnais": "lyon",
        "olympiquemarseille": "marseille",
        "paris": "parisfc",
        "parissaintgermain": "parissg",
    },
}


# ============================================================
# CHECK INPUT FILES
# ============================================================

print("=" * 100)
print("FINAL FIVE-LEAGUE XGTABLES MATCHING VALIDATION")
print("=" * 100)

if not XG_PATH.exists():
    raise FileNotFoundError(
        f"xGTables file not found: {XG_PATH}"
    )

for league, path in FILES.items():
    if not path.exists():
        raise FileNotFoundError(
            f"{league} feature file not found: {path}"
        )


# ============================================================
# LOAD XG DATA
# ============================================================

xg = pd.read_csv(
    XG_PATH,
    low_memory=False
)

required_xg_columns = [
    "league",
    "match_date",
    "home",
    "away",
    "home_goals",
    "away_goals",
]

missing = [
    column for column in required_xg_columns
    if column not in xg.columns
]

if missing:
    raise ValueError(
        f"Missing xG columns: {missing}"
    )

xg["match_date"] = pd.to_datetime(
    xg["match_date"],
    errors="coerce"
).dt.normalize()


# ============================================================
# OVERALL COUNTERS
# ============================================================

total_xg = 0
total_matched = 0
total_score_matches = 0
total_duplicate_assignments = 0
total_unmatched = 0
total_duplicate_xg_keys = 0
total_duplicate_feature_keys = 0


# ============================================================
# VALIDATE EACH LEAGUE
# ============================================================

for league, path in FILES.items():

    print("\n" + "=" * 75)
    print(league.upper())
    print("=" * 75)

    # Load feature data
    features = pd.read_csv(
        path,
        low_memory=False
    )

    required_feature_columns = [
        "season",
        "match_date",
        "home_team",
        "away_team",
        "full_time_home_goals",
        "full_time_away_goals",
    ]

    missing = [
        column for column in required_feature_columns
        if column not in features.columns
    ]

    if missing:
        raise ValueError(
            f"{league}: Missing feature columns: {missing}"
        )

    features["match_date"] = pd.to_datetime(
        features["match_date"],
        errors="coerce"
    ).dt.normalize()

    # Keep only current-season features
    current = features[
        features["season"].astype(str).str.strip() == "2026/27"
    ].copy()

    current = current.reset_index(
        names="feature_original_index"
    )

    # Select this league's completed xG fixtures
    league_xg = xg[
        xg["league"] == league
    ].copy()

    league_xg = league_xg.reset_index(
        drop=True
    )

    total_xg += len(league_xg)

    # Normalize xGTables team names
    league_xg["home_key"] = (
        league_xg["home"].map(norm)
    )

    league_xg["away_key"] = (
        league_xg["away"].map(norm)
    )

    # Apply aliases
    league_xg["home_key"] = (
        league_xg["home_key"].map(
            lambda value: ALIASES[league].get(
                value, value
            )
        )
    )

    league_xg["away_key"] = (
        league_xg["away_key"].map(
            lambda value: ALIASES[league].get(
                value, value
            )
        )
    )

    # Normalize feature team names
    current["home_key"] = (
        current["home_team"].map(norm)
    )

    current["away_key"] = (
        current["away_team"].map(norm)
    )

    # Matching key
    keys = [
        "match_date",
        "home_key",
        "away_key",
    ]

    # Check duplicate keys before merging
    duplicate_xg = int(
        league_xg.duplicated(
            keys,
            keep=False
        ).sum()
    )

    duplicate_features = int(
        current.duplicated(
            keys,
            keep=False
        ).sum()
    )

    total_duplicate_xg_keys += duplicate_xg
    total_duplicate_feature_keys += duplicate_features

    # Stop if matching keys are not unique
    if duplicate_xg > 0 or duplicate_features > 0:
        print("ERROR: Duplicate matching keys detected.")
        print("Duplicate xG keys:", duplicate_xg)
        print("Duplicate feature keys:", duplicate_features)
        raise ValueError(
            f"{league}: Resolve duplicate keys before validation."
        )

    # Merge xG records to feature records
    merged = league_xg.merge(
        current[
            keys + [
                "feature_original_index",
                "full_time_home_goals",
                "full_time_away_goals",
            ]
        ],
        on=keys,
        how="left",
        indicator=True,
        validate="one_to_one",
    )

    matched = merged[
        merged["_merge"] == "both"
    ].copy()

    unmatched = merged[
        merged["_merge"] == "left_only"
    ].copy()

    # Compare actual goals
    matched["score_match"] = (
        pd.to_numeric(
            matched["home_goals"],
            errors="coerce"
        ).eq(
            pd.to_numeric(
                matched["full_time_home_goals"],
                errors="coerce"
            )
        )
        &
        pd.to_numeric(
            matched["away_goals"],
            errors="coerce"
        ).eq(
            pd.to_numeric(
                matched["full_time_away_goals"],
                errors="coerce"
            )
        )
    )

    score_matches = int(
        matched["score_match"].sum()
    )

    # Check that no feature record is assigned twice
    duplicate_assignments = int(
        matched["feature_original_index"].duplicated().sum()
    )

    # Update totals
    total_matched += len(matched)
    total_score_matches += score_matches
    total_unmatched += len(unmatched)
    total_duplicate_assignments += duplicate_assignments

    # Print league results
    print("xG fixtures:", len(league_xg))
    print("Current-season feature fixtures:", len(current))
    print("Matched:", len(matched))
    print("Unmatched:", len(unmatched))
    print("Goal-score matches:", score_matches)
    print("Goal-score mismatches:", len(matched) - score_matches)
    print("Duplicate xG keys:", duplicate_xg)
    print("Duplicate feature keys:", duplicate_features)
    print("Duplicate assignments:", duplicate_assignments)

    # Display unmatched fixtures
    if len(unmatched) > 0:

        print("\nUNMATCHED FIXTURES:")

        print(
            unmatched[
                [
                    "match_date",
                    "home",
                    "away",
                    "home_key",
                    "away_key",
                ]
            ].to_string(index=False)
        )

    # Display score mismatches
    if len(matched) > 0 and not matched["score_match"].all():

        print("\nGOAL-SCORE MISMATCHES:")

        print(
            matched.loc[
                ~matched["score_match"],
                [
                    "match_date",
                    "home",
                    "away",
                    "home_goals",
                    "away_goals",
                    "full_time_home_goals",
                    "full_time_away_goals",
                ]
            ].to_string(index=False)
        )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 100)
print("OVERALL VALIDATION RESULTS")
print("=" * 100)

print("Total xG fixtures:", total_xg)
print("Total matched:", total_matched)
print("Total unmatched:", total_unmatched)
print("Goal-score matches:", total_score_matches)
print("Goal-score mismatches:", total_matched - total_score_matches)
print("Duplicate xG keys:", total_duplicate_xg_keys)
print("Duplicate feature keys:", total_duplicate_feature_keys)
print("Duplicate assignments:", total_duplicate_assignments)

coverage = (
    total_matched / total_xg * 100
    if total_xg > 0
    else 0
)

print(f"Matching coverage: {coverage:.2f}%")


# ============================================================
# FINAL PASS / FAIL
# ============================================================

if (
    total_matched == total_xg
    and total_unmatched == 0
    and total_score_matches == total_matched
    and total_duplicate_assignments == 0
    and total_duplicate_xg_keys == 0
    and total_duplicate_feature_keys == 0
):

    print("\nSUCCESS: ALL FOUR LEAGUES PASSED VALIDATION.")

    print(
        "All completed xG fixtures matched their "
        "corresponding feature records."
    )

    print(
        "All actual goal scores agree."
    )

    print(
        "No duplicate assignments detected."
    )

else:

    print("\nVALIDATION INCOMPLETE.")

    print(
        "DO NOT INTEGRATE THE XG DATA YET."
    )


print("\nNO EXISTING PROJECT FILES MODIFIED.")
print("=" * 100)
