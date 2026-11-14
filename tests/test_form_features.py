import pandas as pd
import pytest

from soccer_pipeline.features.form_features import build_form_features


def sample_matches():
    return pd.DataFrame({
        "match_date": [
            "2025-01-01",
            "2025-01-02",
            "2025-01-02",
            "2025-01-03",
        ],
        "home_team": [
            "Arsenal",
            "Arsenal",
            "Liverpool",
            "Arsenal",
        ],
        "away_team": [
            "Chelsea",
            "Liverpool",
            "Arsenal",
            "Man United",
        ],
        "full_time_home_goals": [2, 1, 0, 0],
        "full_time_away_goals": [0, 1, 2, 1],
    })


def test_first_match_has_no_previous_form():
    result = build_form_features(sample_matches())

    assert result.loc[0, "home_team_last5_matches"] == 0
    assert result.loc[0, "home_team_last5_points"] == 0
    assert result.loc[0, "away_team_last5_matches"] == 0


def test_previous_match_form_is_calculated_correctly():
    result = build_form_features(sample_matches())

    # Arsenal beat Chelsea 2-0 on January 1.
    # On January 2, Arsenal has one previous win worth 3 points.
    assert result.loc[1, "home_team_last5_matches"] == 1
    assert result.loc[1, "home_team_last5_points"] == 3
    assert result.loc[1, "home_team_last5_wins"] == 1
    assert result.loc[1, "home_team_last5_goal_difference"] == 2


def test_home_and_away_form_are_separate():
    result = build_form_features(sample_matches())

    # Chelsea lost away to Arsenal on January 1.
    # Chelsea's away history should contain that match.
    assert result.loc[2, "away_team_away_last5_matches"] == 0
    assert result.loc[2, "away_team_last5_matches"] == 1


def test_same_day_results_do_not_leak():
    result = build_form_features(sample_matches())

    # Arsenal plays twice on January 2 in this synthetic test.
    # Neither January 2 match may see the result of the other.
    assert result.loc[1, "home_team_last5_matches"] == 1
    assert result.loc[2, "away_team_last5_matches"] == 1

    # Both January 2 results are available by January 3.
    assert result.loc[3, "home_team_last5_matches"] == 3
    assert result.loc[3, "home_team_last5_points"] == 7


def test_invalid_window_is_rejected():
    with pytest.raises(ValueError):
        build_form_features(sample_matches(), window=0)


def test_missing_columns_are_rejected():
    with pytest.raises(ValueError):
        build_form_features(pd.DataFrame({"home_team": ["Arsenal"]}))
