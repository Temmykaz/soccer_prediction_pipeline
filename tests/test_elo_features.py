
import pandas as pd
import pytest

from soccer_pipeline.features.elo_features import (
    build_elo_features,
)


def make_matches(rows):
    return pd.DataFrame(
        rows,
        columns=[
            "match_date",
            "home_team",
            "away_team",
            "full_time_result",
        ],
    )


def test_first_match_starts_with_initial_ratings():
    matches = make_matches([
        ("2024-01-01", "Arsenal", "Chelsea", "H"),
    ])

    result = build_elo_features(matches)

    assert result.loc[0, "home_team_elo"] == 1500
    assert result.loc[0, "away_team_elo"] == 1500


def test_home_win_updates_future_ratings():
    matches = make_matches([
        ("2024-01-01", "Arsenal", "Chelsea", "H"),
        ("2024-01-08", "Arsenal", "Chelsea", "H"),
    ])

    result = build_elo_features(matches)

    # First match must use initial ratings.
    assert result.loc[0, "home_team_elo"] == 1500
    assert result.loc[0, "away_team_elo"] == 1500

    # Arsenal wins and should gain rating points.
    assert result.loc[1, "home_team_elo"] > 1500

    # Chelsea loses and should lose rating points.
    assert result.loc[1, "away_team_elo"] < 1500


def test_draw_updates_ratings_when_home_advantage_exists():
    matches = make_matches([
        ("2024-01-01", "Arsenal", "Chelsea", "D"),
        ("2024-01-08", "Arsenal", "Chelsea", "D"),
    ])

    result = build_elo_features(matches)

    # Both teams start with equal ratings.
    assert result.loc[0, "home_team_elo"] == 1500
    assert result.loc[0, "away_team_elo"] == 1500

    # A home draw is below the home team's expected result
    # when home advantage is included.
    assert result.loc[1, "home_team_elo"] < 1500
    assert result.loc[1, "away_team_elo"] > 1500

    # The two rating changes must balance.
    rating_change = (
        result.loc[1, "home_team_elo"]
        - result.loc[0, "home_team_elo"]
    )

    away_rating_change = (
        result.loc[1, "away_team_elo"]
        - result.loc[0, "away_team_elo"]
    )

    assert abs(rating_change + away_rating_change) < 1e-9


def test_same_day_results_do_not_leak():
    matches = make_matches([
        ("2024-01-01", "Arsenal", "Chelsea", "H"),
        ("2024-01-01", "Liverpool", "Manchester City", "A"),
        ("2024-01-08", "Arsenal", "Chelsea", "H"),
    ])

    result = build_elo_features(matches)

    # Both teams still start at their initial ratings.
    assert result.loc[0, "home_team_elo"] == 1500
    assert result.loc[1, "home_team_elo"] == 1500

    # The second date sees the first date's results.
    assert result.loc[2, "home_team_elo"] > 1500
    assert result.loc[2, "away_team_elo"] < 1500


def test_invalid_result_is_rejected():
    matches = make_matches([
        ("2024-01-01", "Arsenal", "Chelsea", "X"),
    ])

    with pytest.raises(ValueError):
        build_elo_features(matches)


def test_missing_columns_are_rejected():
    matches = pd.DataFrame({
        "home_team": ["Arsenal"],
        "away_team": ["Chelsea"],
    })

    with pytest.raises(ValueError):
        build_elo_features(matches)


def test_invalid_k_factor_is_rejected():
    matches = make_matches([
        ("2024-01-01", "Arsenal", "Chelsea", "H"),
    ])

    with pytest.raises(ValueError):
        build_elo_features(matches, k_factor=0)
