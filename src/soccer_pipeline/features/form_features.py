
from collections import defaultdict, deque

import pandas as pd


REQUIRED_COLUMNS = [
    "match_date",
    "home_team",
    "away_team",
    "full_time_home_goals",
    "full_time_away_goals",
]


def _summarize(history):
    records = list(history)

    return {
        "matches": len(records),
        "points": sum(r["points"] for r in records),
        "wins": sum(r["win"] for r in records),
        "draws": sum(r["draw"] for r in records),
        "losses": sum(r["loss"] for r in records),
        "goals_for": sum(r["goals_for"] for r in records),
        "goals_against": sum(r["goals_against"] for r in records),
        "goal_difference": sum(
            r["goals_for"] - r["goals_against"] for r in records
        ),
    }


def _add_features(output, prefix, history):
    summary = _summarize(history)

    for name, value in summary.items():
        output[f"{prefix}_{name}"] = value


def build_form_features(matches, window=5):
    if window < 1:
        raise ValueError("window must be at least 1")

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in matches.columns
    ]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if matches.empty:
        raise ValueError("The matches DataFrame is empty")

    if matches[["home_team", "away_team"]].isna().any().any():
        raise ValueError("Team names cannot be missing")

    dates = pd.to_datetime(matches["match_date"], errors="coerce")
    if dates.isna().any():
        raise ValueError("Every match must have a valid date")

    home_goals = pd.to_numeric(
        matches["full_time_home_goals"], errors="coerce"
    )
    away_goals = pd.to_numeric(
        matches["full_time_away_goals"], errors="coerce"
    )

    if home_goals.isna().any() or away_goals.isna().any():
        raise ValueError("Every match must have valid scores")

    if (
        (home_goals < 0).any()
        or (away_goals < 0).any()
        or (home_goals % 1 != 0).any()
        or (away_goals % 1 != 0).any()
    ):
        raise ValueError("Scores must be non-negative whole numbers")

    existing = [
        col for col in matches.columns
        if col.startswith((
            "home_team_last5_",
            "away_team_last5_",
            "home_team_home_last5_",
            "away_team_away_last5_",
        ))
    ]
    if existing:
        raise ValueError(
            "Input already contains form features. "
            "Pass the original match dataset."
        )

    work = pd.DataFrame({
        "_position": range(len(matches)),
        "_date": dates.dt.normalize(),
        "_home_team": matches["home_team"].astype(str).to_numpy(),
        "_away_team": matches["away_team"].astype(str).to_numpy(),
        "_home_goals": home_goals.to_numpy(),
        "_away_goals": away_goals.to_numpy(),
    }).sort_values(["_date", "_position"])

    overall = defaultdict(lambda: deque(maxlen=window))
    home_only = defaultdict(lambda: deque(maxlen=window))
    away_only = defaultdict(lambda: deque(maxlen=window))

    feature_rows = [None] * len(matches)

    for _, day_matches in work.groupby("_date", sort=True):
        pending_updates = []

        for _, row in day_matches.iterrows():
            home = row["_home_team"]
            away = row["_away_team"]

            features = {}

            _add_features(features, "home_team_last5", overall[home])
            _add_features(features, "away_team_last5", overall[away])
            _add_features(features, "home_team_home_last5", home_only[home])
            _add_features(features, "away_team_away_last5", away_only[away])

            feature_rows[int(row["_position"])] = features

            hg = int(row["_home_goals"])
            ag = int(row["_away_goals"])

            if hg > ag:
                home_record = {
                    "points": 3, "win": 1, "draw": 0, "loss": 0,
                    "goals_for": hg, "goals_against": ag,
                }
                away_record = {
                    "points": 0, "win": 0, "draw": 0, "loss": 1,
                    "goals_for": ag, "goals_against": hg,
                }
            elif hg < ag:
                home_record = {
                    "points": 0, "win": 0, "draw": 0, "loss": 1,
                    "goals_for": hg, "goals_against": ag,
                }
                away_record = {
                    "points": 3, "win": 1, "draw": 0, "loss": 0,
                    "goals_for": ag, "goals_against": hg,
                }
            else:
                home_record = {
                    "points": 1, "win": 0, "draw": 1, "loss": 0,
                    "goals_for": hg, "goals_against": ag,
                }
                away_record = {
                    "points": 1, "win": 0, "draw": 1, "loss": 0,
                    "goals_for": ag, "goals_against": hg,
                }

            pending_updates.append(
                (home, away, home_record, away_record)
            )

        # Update histories only after all matches on this date
        # have had their pre-match features calculated.
        for home, away, home_record, away_record in pending_updates:
            overall[home].append(home_record)
            overall[away].append(away_record)
            home_only[home].append(home_record)
            away_only[away].append(away_record)

    features_df = pd.DataFrame(
        feature_rows,
        index=matches.index,
    )

    return pd.concat([matches.copy(), features_df], axis=1)
