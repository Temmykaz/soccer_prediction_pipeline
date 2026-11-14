import pandas as pd

from soccer_pipeline.features.form_features import build_form_features
from soccer_pipeline.features.elo_features import build_elo_features


matches = pd.DataFrame([
    {
        "match_date": "2026-08-01",
        "home_team": "Arsenal",
        "away_team": "Chelsea",
        "full_time_home_goals": 2,
        "full_time_away_goals": 0,
        "full_time_result": "H",
    },
    {
        "match_date": "2026-08-01",
        "home_team": "Liverpool",
        "away_team": "Everton",
        "full_time_home_goals": 1,
        "full_time_away_goals": 1,
        "full_time_result": "D",
    },
    {
        "match_date": "2026-08-08",
        "home_team": "Chelsea",
        "away_team": "Arsenal",
        "full_time_home_goals": 1,
        "full_time_away_goals": 3,
        "full_time_result": "A",
    },
    {
        "match_date": "2026-08-15",
        "home_team": "Arsenal",
        "away_team": "Liverpool",
        "full_time_home_goals": 2,
        "full_time_away_goals": 2,
        "full_time_result": "D",
    },
])

original = matches.copy(deep=True)

print("\nTEST 1: FORM FEATURES")

form_result = build_form_features(matches, window=5)

form_columns = [
    col for col in form_result.columns
    if "last5_" in col
]

print("Rows:", len(form_result))
print("Generated form columns:", len(form_columns))
print("Arsenal first-match history:",
      form_result.iloc[0]["home_team_last5_matches"])
print("Arsenal second-match history:",
      form_result.iloc[2]["away_team_last5_matches"])

assert len(form_result) == 4
assert len(form_columns) == 32
assert form_result.iloc[0]["home_team_last5_matches"] == 0
assert form_result.iloc[2]["away_team_last5_matches"] == 1

print("FORM FEATURES: PASSED")


print("\nTEST 2: ELO FEATURES")

elo_result = build_elo_features(matches)

print(elo_result[
    [
        "match_date",
        "home_team",
        "away_team",
        "home_team_elo",
        "away_team_elo",
        "elo_difference",
    ]
].to_string(index=False))

assert len(elo_result) == 4

# Both matches on the first date must use initial ratings.
assert elo_result.iloc[0]["home_team_elo"] == 1500
assert elo_result.iloc[1]["home_team_elo"] == 1500

# Later ratings should reflect earlier match results.
assert elo_result.iloc[2]["home_team_elo"] != 1500

print("ELO FEATURES: PASSED")


print("\nTEST 3: ORIGINAL DATA PROTECTION")

pd.testing.assert_frame_equal(matches, original)

print("Original input remains unchanged.")
print("INPUT PROTECTION: PASSED")


print("\nALL FEATURE TESTS PASSED.")