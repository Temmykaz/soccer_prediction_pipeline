
from pathlib import Path
import json
import re
import unicodedata

import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"

FEATURE_FILES = {
    "La Liga": DATA_DIR / "leagues/laliga/processed/match_features.csv",
    "Bundesliga": DATA_DIR / "leagues/bundesliga/processed/match_features.csv",
    "Serie A": DATA_DIR / "leagues/serie_a/processed/match_features.csv",
    "Ligue 1": DATA_DIR / "leagues/ligue_1/processed/match_features.csv",
}

XG_FILE = (
    DATA_DIR
    / "goal_prediction/xg_data/processed/xgtables/"
    / "five_league_completed_xg_2026_27.csv"
)

OUTPUT_DIR = (
    DATA_DIR
    / "goal_prediction/xg_data/processed/xgtables/"
    / "integrated_2026_27"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. TEAM NAME NORMALIZATION AND ALIASES
# ============================================================

def normalize_team(value):
    value = unicodedata.normalize("NFKD", str(value))

    value = "".join(
        character
        for character in value
        if not unicodedata.combining(character)
    )

    return re.sub(
        r"[^a-z0-9]",
        "",
        value.casefold()
    )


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
# 3. VALIDATION HELPERS
# ============================================================

def require_columns(df, columns, description):
    missing = [
        column
        for column in columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{description} is missing columns: {missing}"
        )


def add_normalized_keys(df, league, home_column, away_column):
    df = df.copy()

    df["home_key"] = df[home_column].map(normalize_team)
    df["away_key"] = df[away_column].map(normalize_team)

    aliases = ALIASES[league]

    df["home_key"] = df["home_key"].map(
        lambda value: aliases.get(value, value)
    )

    df["away_key"] = df["away_key"].map(
        lambda value: aliases.get(value, value)
    )

    return df


# ============================================================
# 4. LOAD AND CHECK XG SOURCE
# ============================================================

print("=" * 90)
print("BUILDING LEAKAGE-SAFE XG INTEGRATION DATASET")
print("=" * 90)

if not XG_FILE.exists():
    raise FileNotFoundError(
        f"xG source file not found: {XG_FILE}"
    )

xg_all = pd.read_csv(
    XG_FILE,
    low_memory=False
)

require_columns(
    xg_all,
    [
        "league",
        "match_date",
        "home",
        "away",
        "home_goals",
        "away_goals",
        "home_xg",
        "away_xg",
    ],
    "xGTables source"
)

xg_all["match_date"] = pd.to_datetime(
    xg_all["match_date"],
    errors="coerce"
).dt.normalize()

# Only the four validated leagues are included.
# EPL is deliberately excluded until its current-season
# feature data becomes available.

xg_all = xg_all[
    xg_all["league"].isin(FEATURE_FILES)
].copy()

if xg_all["match_date"].isna().any():
    raise ValueError(
        "xGTables contains invalid match dates."
    )

if xg_all[["home_xg", "away_xg"]].isna().any().any():
    raise ValueError(
        "Completed xG records contain missing xG values."
    )

if (xg_all[["home_xg", "away_xg"]] < 0).any().any():
    raise ValueError(
        "Negative xG values detected."
    )


# ============================================================
# 5. MATCH XG TO FEATURE DATA
# ============================================================

integrated_frames = []
unmatched_frames = []
report_rows = []

for league, feature_path in FEATURE_FILES.items():

    print(f"\nProcessing {league}...")

    if not feature_path.exists():
        raise FileNotFoundError(
            f"Feature file not found: {feature_path}"
        )

    features = pd.read_csv(
        feature_path,
        low_memory=False
    )

    require_columns(
        features,
        [
            "season",
            "match_date",
            "home_team",
            "away_team",
            "full_time_home_goals",
            "full_time_away_goals",
        ],
        f"{league} feature file"
    )

    features["match_date"] = pd.to_datetime(
        features["match_date"],
        errors="coerce"
    ).dt.normalize()

    current = features[
        features["season"].astype(str).str.strip() == "2026/27"
    ].copy()

    current = current.reset_index(
        names="feature_original_index"
    )

    current = current.dropna(
        subset=["match_date"]
    )

    league_xg = xg_all[
        xg_all["league"] == league
    ].copy()

    league_xg = league_xg.reset_index(
        drop=True
    )

    current = add_normalized_keys(
        current,
        league,
        "home_team",
        "away_team"
    )

    league_xg = add_normalized_keys(
        league_xg,
        league,
        "home",
        "away"
    )

    keys = [
        "match_date",
        "home_key",
        "away_key",
    ]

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

    if duplicate_xg or duplicate_features:
        raise ValueError(
            f"{league}: Duplicate matching keys detected. "
            f"xG={duplicate_xg}, features={duplicate_features}"
        )

    # Prefix xG-specific columns to avoid overwriting
    # any existing feature columns.

    xg_rename = {}

    for column in league_xg.columns:
        if column not in keys + ["home_key", "away_key"]:
            if column == "home":
                xg_rename[column] = "xg_home_team"
            elif column == "away":
                xg_rename[column] = "xg_away_team"
            elif column == "home_goals":
                xg_rename[column] = "xg_source_home_goals"
            elif column == "away_goals":
                xg_rename[column] = "xg_source_away_goals"
            elif column == "home_xg":
                xg_rename[column] = "xg_home"
            elif column == "away_xg":
                xg_rename[column] = "xg_away"
            elif column not in ["league", "match_date"]:
                xg_rename[column] = f"xg_{column}"

    xg_for_merge = league_xg.rename(
        columns=xg_rename
    )

    merged = current.merge(
        xg_for_merge,
        on=keys,
        how="left",
        indicator=True,
        validate="one_to_one"
    )

    matched = merged[
        merged["_merge"] == "both"
    ].copy()

    unmatched = merged[
        merged["_merge"] == "left_only"
    ].copy()

    # Verify scores again before creating integrated data.

    matched["score_match"] = (
        pd.to_numeric(
            matched["xg_source_home_goals"],
            errors="coerce"
        ).eq(
            pd.to_numeric(
                matched["full_time_home_goals"],
                errors="coerce"
            )
        )
        &
        pd.to_numeric(
            matched["xg_source_away_goals"],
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

    score_mismatches = len(matched) - score_matches

    if score_mismatches:
        raise ValueError(
            f"{league}: {score_mismatches} goal-score mismatches. "
            "Integration stopped."
        )

    if len(unmatched):
        unmatched["report_league"] = league
        unmatched_frames.append(
            unmatched[
                [
                    "report_league",
                    "match_date",
                    "home_team",
                    "away_team",
                    "home_key",
                    "away_key",
                ]
            ]
        )

    # Remove merge-only columns.
    matched = matched.drop(
        columns=[
            "_merge",
            "score_match",
            "feature_original_index",
            "home_key",
            "away_key",
        ],
        errors="ignore"
    )

    matched["league"] = league

    integrated_frames.append(matched)

    report_rows.append({
        "league": league,
        "xg_fixtures": len(league_xg),
        "feature_fixtures": len(current),
        "matched": len(matched),
        "unmatched": len(unmatched),
        "score_matches": score_matches,
        "score_mismatches": score_mismatches,
        "duplicate_xg_keys": duplicate_xg,
        "duplicate_feature_keys": duplicate_features,
    })

    print("xG fixtures:", len(league_xg))
    print("Feature fixtures:", len(current))
    print("Matched:", len(matched))
    print("Unmatched:", len(unmatched))
    print("Score matches:", score_matches)


# ============================================================
# 6. COMBINE MATCHED DATA
# ============================================================

if not integrated_frames:
    raise ValueError(
        "No integrated records were produced."
    )

integrated = pd.concat(
    integrated_frames,
    ignore_index=True
)

integrated = integrated.sort_values(
    ["league", "match_date", "home_team"],
    kind="stable"
).reset_index(drop=True)

# Preserve any existing feature column with this name.
if "xg_fixture_id" in integrated.columns:
    integrated = integrated.rename(
        columns={
            "xg_fixture_id": "feature_existing_xg_fixture_id"
        }
    )

# Generate unique IDs for the integrated xG dataset.
integrated.insert(
    0,
    "xg_fixture_id",
    [
        f"XG2627_{index:05d}"
        for index in range(1, len(integrated) + 1)
    ]
)

if integrated["xg_fixture_id"].duplicated().any():
    raise ValueError(
        "Duplicate integration fixture IDs detected."
    )


# ============================================================
# 7. BUILD HISTORICAL TEAM XG OBSERVATIONS
# ============================================================

print("\nCalculating leakage-safe previous-match xG features...")

home_observations = pd.DataFrame({
    "xg_fixture_id": integrated["xg_fixture_id"],
    "league": integrated["league"],
    "match_date": integrated["match_date"],
    "team": integrated["home_team"],
    "venue": "home",
    "xg_for": integrated["xg_home"],
    "xg_against": integrated["xg_away"],
    "side": "home",
})

away_observations = pd.DataFrame({
    "xg_fixture_id": integrated["xg_fixture_id"],
    "league": integrated["league"],
    "match_date": integrated["match_date"],
    "team": integrated["away_team"],
    "venue": "away",
    "xg_for": integrated["xg_away"],
    "xg_against": integrated["xg_home"],
    "side": "away",
})

observations = pd.concat(
    [
        home_observations,
        away_observations,
    ],
    ignore_index=True
)

observations = observations.sort_values(
    [
        "league",
        "team",
        "match_date",
        "xg_fixture_id",
    ],
    kind="stable"
).reset_index(drop=True)

# A team should not have two matches on the same date.
# If it does, chronological ordering is ambiguous and we stop.

same_day_duplicates = observations.duplicated(
    ["league", "team", "match_date"],
    keep=False
)

if same_day_duplicates.any():
    print(
        observations.loc[
            same_day_duplicates,
            [
                "league",
                "match_date",
                "team",
                "xg_fixture_id",
            ]
        ].to_string(index=False)
    )

    raise ValueError(
        "A team has multiple fixtures on the same date. "
        "Resolve chronological ordering before calculating lagged xG."
    )


# ============================================================
# 8. CALCULATE PRE-MATCH ROLLING XG
# ============================================================

def previous_five_mean(series):
    return (
        series.shift(1)
        .rolling(
            window=5,
            min_periods=1
        )
        .mean()
    )


def previous_five_count(series):
    return (
        series.shift(1)
        .rolling(
            window=5,
            min_periods=1
        )
        .count()
    )


team_groups = observations.groupby(
    ["league", "team"],
    sort=False
)

observations["team_xg_for_last5"] = (
    team_groups["xg_for"].transform(
        previous_five_mean
    )
)

observations["team_xg_against_last5"] = (
    team_groups["xg_against"].transform(
        previous_five_mean
    )
)

observations["team_prior_matches"] = (
    team_groups["xg_for"].transform(
        previous_five_count
    )
)

venue_groups = observations.groupby(
    ["league", "team", "venue"],
    sort=False
)

observations["venue_xg_for_last5"] = (
    venue_groups["xg_for"].transform(
        previous_five_mean
    )
)

observations["venue_xg_against_last5"] = (
    venue_groups["xg_against"].transform(
        previous_five_mean
    )
)

observations["venue_prior_matches"] = (
    venue_groups["xg_for"].transform(
        previous_five_count
    )
)


# ============================================================
# 9. MERGE PRE-MATCH FEATURES BACK TO MATCH DATA
# ============================================================

home_lags = observations[
    observations["side"] == "home"
][
    [
        "xg_fixture_id",
        "team_xg_for_last5",
        "team_xg_against_last5",
        "team_prior_matches",
        "venue_xg_for_last5",
        "venue_xg_against_last5",
        "venue_prior_matches",
    ]
].rename(
    columns={
        "team_xg_for_last5": "home_team_xg_for_last5",
        "team_xg_against_last5": "home_team_xg_against_last5",
        "team_prior_matches": "home_team_prior_matches",
        "venue_xg_for_last5": "home_venue_xg_for_last5",
        "venue_xg_against_last5": "home_venue_xg_against_last5",
        "venue_prior_matches": "home_venue_prior_matches",
    }
)

away_lags = observations[
    observations["side"] == "away"
][
    [
        "xg_fixture_id",
        "team_xg_for_last5",
        "team_xg_against_last5",
        "team_prior_matches",
        "venue_xg_for_last5",
        "venue_xg_against_last5",
        "venue_prior_matches",
    ]
].rename(
    columns={
        "team_xg_for_last5": "away_team_xg_for_last5",
        "team_xg_against_last5": "away_team_xg_against_last5",
        "team_prior_matches": "away_team_prior_matches",
        "venue_xg_for_last5": "away_venue_xg_for_last5",
        "venue_xg_against_last5": "away_venue_xg_against_last5",
        "venue_prior_matches": "away_venue_prior_matches",
    }
)

integrated = integrated.merge(
    home_lags,
    on="xg_fixture_id",
    how="left",
    validate="one_to_one"
)

integrated = integrated.merge(
    away_lags,
    on="xg_fixture_id",
    how="left",
    validate="one_to_one"
)

integrated = integrated.sort_values(
    ["league", "match_date", "home_team"],
    kind="stable"
).reset_index(drop=True)


# ============================================================
# 10. FINAL SAFETY CHECKS
# ============================================================

required_lag_columns = [
    "home_team_xg_for_last5",
    "home_team_xg_against_last5",
    "away_team_xg_for_last5",
    "away_team_xg_against_last5",
]

if not all(
    column in integrated.columns
    for column in required_lag_columns
):
    raise ValueError(
        "One or more required lagged xG features are missing."
    )

if integrated["xg_fixture_id"].duplicated().any():
    raise ValueError(
        "Duplicate fixture IDs after lag feature merge."
    )

if len(integrated) != sum(
    row["matched"] for row in report_rows
):
    raise ValueError(
        "Integrated row count does not match league reports."
    )

# A fixture's own xG must never be used as its pre-match xG.
# The rolling calculations use shift(1), so the current fixture
# is excluded from all previous-five-match averages.


# ============================================================
# 11. CREATE REPORTS
# ============================================================

matching_report = pd.DataFrame(
    report_rows
)

if unmatched_frames:
    unmatched_report = pd.concat(
        unmatched_frames,
        ignore_index=True
    )
else:
    unmatched_report = pd.DataFrame(
        columns=[
            "report_league",
            "match_date",
            "home_team",
            "away_team",
            "home_key",
            "away_key",
        ]
    )

total_matched = len(integrated)
total_unmatched = int(
    matching_report["unmatched"].sum()
)

total_xg = int(
    matching_report["xg_fixtures"].sum()
)

total_score_mismatches = int(
    matching_report["score_mismatches"].sum()
)

if (
    total_matched != total_xg
    or total_unmatched != 0
    or total_score_mismatches != 0
):
    raise ValueError(
        "Final integration validation failed. "
        "No integration files will be written."
    )


# ============================================================
# 12. SAVE SEPARATE OUTPUT FILES
# ============================================================

integrated_path = (
    OUTPUT_DIR / "five_league_xg_matched_2026_27.csv"
)

report_path = (
    OUTPUT_DIR / "xg_matching_report_2026_27.csv"
)

unmatched_path = (
    OUTPUT_DIR / "xg_unmatched_report_2026_27.csv"
)

observations_path = (
    OUTPUT_DIR / "team_match_xg_observations_2026_27.csv"
)

integrated.to_csv(
    integrated_path,
    index=False
)

matching_report.to_csv(
    report_path,
    index=False
)

unmatched_report.to_csv(
    unmatched_path,
    index=False
)

observations.to_csv(
    observations_path,
    index=False
)


# ============================================================
# 13. SAVE DATASET METADATA
# ============================================================

metadata = {
    "dataset": "Five-league 2026/27 xG integration",
    "season": "2026/27",
    "included_leagues": list(FEATURE_FILES.keys()),
    "excluded_leagues": {
        "EPL": "No 2026/27 feature records available in the current EPL feature file."
    },
    "source": "Sportmonks via xGTables",
    "source_file": str(XG_FILE.relative_to(ROOT)),
    "matched_fixtures": total_matched,
    "unmatched_fixtures": total_unmatched,
    "goal_score_mismatches": total_score_mismatches,
    "lag_window_matches": 5,
    "lag_calculation": (
        "Previous completed matches only; current fixture excluded using shift(1)."
    ),
    "lagged_features": [
        "home_team_xg_for_last5",
        "home_team_xg_against_last5",
        "home_venue_xg_for_last5",
        "home_venue_xg_against_last5",
        "away_team_xg_for_last5",
        "away_team_xg_against_last5",
        "away_venue_xg_for_last5",
        "away_venue_xg_against_last5",
    ],
    "production_models_modified": False,
    "original_feature_files_modified": False,
    "created_files": [
        integrated_path.name,
        report_path.name,
        unmatched_path.name,
        observations_path.name,
    ],
}

metadata_path = (
    OUTPUT_DIR / "xg_integration_metadata_2026_27.json"
)

with open(
    metadata_path,
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        metadata,
        file,
        indent=4,
        ensure_ascii=False
    )


# ============================================================
# 14. PRINT FINAL RESULTS
# ============================================================

print("\n" + "=" * 90)
print("XG INTEGRATION COMPLETED SUCCESSFULLY")
print("=" * 90)

print("\nLEAGUE MATCHING REPORT")
print(matching_report.to_string(index=False))

print("\nTOTAL FIXTURES")
print("xG fixtures:", total_xg)
print("Integrated fixtures:", total_matched)
print("Unmatched fixtures:", total_unmatched)
print("Score mismatches:", total_score_mismatches)

print("\nLAGGED XG FEATURE COVERAGE")

for column in required_lag_columns:
    available = int(
        integrated[column].notna().sum()
    )

    print(
        f"{column}: {available}/{len(integrated)}"
    )

print("\nOUTPUT DIRECTORY:")
print(OUTPUT_DIR)

print("\nCREATED FILES:")

for path in [
    integrated_path,
    report_path,
    unmatched_path,
    observations_path,
    metadata_path,
]:
    print("-", path.name)

print("\nPRODUCTION DATASETS MODIFIED: NO")
print("PRODUCTION MODELS MODIFIED: NO")
print("ORIGINAL FEATURE FILES MODIFIED: NO")

print("\n" + "=" * 90)
