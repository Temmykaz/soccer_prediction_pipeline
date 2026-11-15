from pathlib import Path
import re
import json
import unicodedata
import pandas as pd


ROOT = Path("data/goal_prediction")

XG_FILE = Path(
    "data/goal_prediction/xg_data/processed/xgtables/"
    "historical_rolling/"
    "five_league_historical_xg_rolling_2017_2025.csv"
)

REPORT_DIR = Path(
    "data/goal_prediction/xg_data/reports/"
    "matching_audit"
)

LEAGUES = {
    "epl": "epl",
    "laliga": "la-liga",
    "bundesliga": "bundesliga",
    "serie_a": "serie-a",
    "ligue_1": "ligue-1",
}

SPLITS = [
    "goal_train.csv",
    "goal_validation.csv",
    "goal_test.csv",
]


def normalize_team(value):
    if pd.isna(value):
        return ""

    value = str(value).strip().casefold()
    value = unicodedata.normalize("NFKD", value)

    value = "".join(
        char for char in value
        if not unicodedata.combining(char)
    )

    value = re.sub(r"[^a-z0-9]+", " ", value)
    value = re.sub(r"\s+", " ", value).strip()

    return value


def prepare_keys(df, date_col, home_col, away_col):
    result = df.copy()

    result["_date_key"] = (
        pd.to_datetime(result[date_col], errors="coerce")
        .dt.strftime("%Y-%m-%d")
    )

    result["_home_key"] = result[home_col].map(normalize_team)
    result["_away_key"] = result[away_col].map(normalize_team)

    return result


def fixture_key_columns():
    return ["_date_key", "_home_key", "_away_key"]


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 100)
    print("HISTORICAL XG FIXTURE MATCHING AUDIT")
    print("=" * 100)

    xg = pd.read_csv(XG_FILE)

    required_xg = [
        "league_slug",
        "date",
        "home",
        "away",
        "score",
        "home_xg",
        "away_xg",
        "home_team_xg_for_last5",
        "home_team_xg_against_last5",
        "home_venue_xg_for_last5",
        "home_venue_xg_against_last5",
        "away_team_xg_for_last5",
        "away_team_xg_against_last5",
        "away_venue_xg_for_last5",
        "away_venue_xg_against_last5",
    ]

    missing = [c for c in required_xg if c not in xg.columns]

    if missing:
        raise ValueError(f"Missing xG columns: {missing}")

    xg = prepare_keys(xg, "date", "home", "away")

    all_summaries = []
    all_unmatched = []
    all_duplicate_xg = []
    all_duplicate_goal = []
    all_score_checks = []
    all_unmatched_teams = []

    for league, xg_league in LEAGUES.items():

        print("\n" + "=" * 100)
        print("LEAGUE:", league)
        print("=" * 100)

        league_xg = xg[xg["league_slug"] == xg_league].copy()

        if league_xg.empty:
            print("WARNING: No historical xG rows for this league.")
            continue

        keys = fixture_key_columns()

        xg_duplicate_mask = league_xg.duplicated(
            subset=keys,
            keep=False
        )

        xg_duplicates = league_xg.loc[xg_duplicate_mask].copy()

        if not xg_duplicates.empty:
            xg_duplicates.insert(0, "goal_league", league)
            all_duplicate_xg.append(xg_duplicates)

        duplicate_xg_keys = set(
            map(
                tuple,
                league_xg.loc[xg_duplicate_mask, keys].values.tolist()
            )
        )

        safe_xg = league_xg.loc[~xg_duplicate_mask].copy()

        print("Historical xG fixtures:", len(league_xg))
        print("Duplicate xG fixture keys:", len(duplicate_xg_keys))

        for split in SPLITS:

            goal_path = ROOT / league / split

            if not goal_path.exists():
                continue

            goal = pd.read_csv(goal_path)

            required_goal = [
                "match_date",
                "home_team",
                "away_team",
                "full_time_home_goals",
                "full_time_away_goals",
            ]

            missing_goal = [
                c for c in required_goal
                if c not in goal.columns
            ]

            if missing_goal:
                raise ValueError(
                    f"{league}/{split} missing columns: {missing_goal}"
                )

            goal = prepare_keys(
                goal,
                "match_date",
                "home_team",
                "away_team"
            )

            goal_duplicate_mask = goal.duplicated(
                subset=keys,
                keep=False
            )

            goal_duplicates = goal.loc[goal_duplicate_mask].copy()

            if not goal_duplicates.empty:
                goal_duplicates.insert(0, "league", league)
                goal_duplicates.insert(1, "split", split)
                all_duplicate_goal.append(goal_duplicates)

            duplicate_goal_keys = set(
                map(
                    tuple,
                    goal.loc[goal_duplicate_mask, keys].values.tolist()
                )
            )

            safe_goal = goal.loc[~goal_duplicate_mask].copy()

            eligible_goal = safe_goal[
                safe_goal["_date_key"].notna()
                & (safe_goal["_date_key"] >= "2017-08-04")
            ].copy()

            merged = eligible_goal.merge(
                safe_xg[
                    keys + [
                        "home",
                        "away",
                        "score",
                        "home_xg",
                        "away_xg",
                        "home_team_xg_for_last5",
                        "home_team_xg_against_last5",
                        "home_team_prior_matches",
                        "home_venue_xg_for_last5",
                        "home_venue_xg_against_last5",
                        "home_venue_prior_matches",
                        "away_team_xg_for_last5",
                        "away_team_xg_against_last5",
                        "away_team_prior_matches",
                        "away_venue_xg_for_last5",
                        "away_venue_xg_against_last5",
                        "away_venue_prior_matches",
                    ]
                ],
                on=keys,
                how="left",
                validate="one_to_one",
                indicator=True,
            )

            matched = merged[merged["_merge"] == "both"].copy()
            unmatched = merged[merged["_merge"] == "left_only"].copy()

            # Compare actual goal targets with the historical xG source score.
            for _, row in matched.iterrows():
                score = str(row["score"]).strip()
                score_match = re.fullmatch(
                    r"\s*(\d+)\s*[-:]\s*(\d+)\s*",
                    score
                )

                if score_match:
                    xg_home_goals = int(score_match.group(1))
                    xg_away_goals = int(score_match.group(2))

                    goal_home_goals = int(row["full_time_home_goals"])
                    goal_away_goals = int(row["full_time_away_goals"])

                    score_status = (
                        "MATCH"
                        if (
                            xg_home_goals == goal_home_goals
                            and xg_away_goals == goal_away_goals
                        )
                        else "MISMATCH"
                    )
                else:
                    xg_home_goals = None
                    xg_away_goals = None
                    score_status = "UNPARSEABLE"

                all_score_checks.append({
                    "league": league,
                    "split": split,
                    "match_date": row["match_date"],
                    "home_team": row["home_team"],
                    "away_team": row["away_team"],
                    "goal_home_goals": row["full_time_home_goals"],
                    "goal_away_goals": row["full_time_away_goals"],
                    "xg_source_score": score,
                    "xg_home_goals": xg_home_goals,
                    "xg_away_goals": xg_away_goals,
                    "score_status": score_status,
                })

            if not unmatched.empty:
                unmatched.insert(0, "league", league)
                unmatched.insert(1, "split", split)
                all_unmatched.append(unmatched)

                # Record unmatched names for later alias review.
                for side, col in [
                    ("home", "home_team"),
                    ("away", "away_team"),
                ]:
                    counts = unmatched[col].value_counts()

                    for team, count in counts.items():
                        all_unmatched_teams.append({
                            "league": league,
                            "split": split,
                            "side": side,
                            "team": team,
                            "unmatched_fixtures": int(count),
                        })

            summary = {
                "league": league,
                "split": split,
                "original_goal_rows": len(goal),
                "goal_rows_before_xg_start": int(
                    (
                        goal["_date_key"].notna()
                        & (goal["_date_key"] < "2017-08-04")
                    ).sum()
                ),
                "eligible_goal_rows": len(eligible_goal),
                "matched_fixtures": len(matched),
                "unmatched_fixtures": len(unmatched),
                "duplicate_goal_keys": len(duplicate_goal_keys),
                "duplicate_xg_keys": len(duplicate_xg_keys),
                "match_rate_percent": round(
                    100 * len(matched) / len(eligible_goal), 2
                ) if len(eligible_goal) else None,
                "matched_with_complete_xg": int(
                    matched[["home_xg", "away_xg"]]
                    .notna()
                    .all(axis=1)
                    .sum()
                ),
            }

            all_summaries.append(summary)

            print(f"\n{split}")
            print("Original goal rows:", len(goal))
            print("Before xG start date:",
                  summary["goal_rows_before_xg_start"])
            print("Eligible rows:", len(eligible_goal))
            print("Matched:", len(matched))
            print("Unmatched:", len(unmatched))
            print("Match rate:", summary["match_rate_percent"], "%")
            print("Duplicate goal keys:", len(duplicate_goal_keys))

            if not unmatched.empty:
                print("Unmatched examples:")
                print(
                    unmatched[
                        ["match_date", "home_team", "away_team"]
                    ].head(8).to_string(index=False)
                )

    summary_df = pd.DataFrame(all_summaries)
    summary_path = REPORT_DIR / "fixture_matching_summary.csv"
    summary_df.to_csv(summary_path, index=False)

    if all_unmatched:
        unmatched_df = pd.concat(all_unmatched, ignore_index=True)
        unmatched_df.to_csv(
            REPORT_DIR / "unmatched_goal_fixtures.csv",
            index=False
        )

    if all_duplicate_xg:
        pd.concat(
            all_duplicate_xg,
            ignore_index=True
        ).to_csv(
            REPORT_DIR / "duplicate_xg_fixture_keys.csv",
            index=False
        )

    if all_duplicate_goal:
        pd.concat(
            all_duplicate_goal,
            ignore_index=True
        ).to_csv(
            REPORT_DIR / "duplicate_goal_fixture_keys.csv",
            index=False
        )

    if all_score_checks:
        score_df = pd.DataFrame(all_score_checks)
        score_df.to_csv(
            REPORT_DIR / "matched_fixture_score_checks.csv",
            index=False
        )

    if all_unmatched_teams:
        teams_df = pd.DataFrame(all_unmatched_teams)

        team_summary = (
            teams_df.groupby(
                ["league", "team"],
                as_index=False
            )["unmatched_fixtures"]
            .sum()
            .sort_values(
                ["league", "unmatched_fixtures"],
                ascending=[True, False]
            )
        )

        team_summary.to_csv(
            REPORT_DIR / "unmatched_team_names.csv",
            index=False
        )

    print("\n" + "=" * 100)
    print("FINAL SUMMARY")
    print("=" * 100)

    if not summary_df.empty:
        print(summary_df.to_string(index=False))

    if all_score_checks:
        score_df = pd.DataFrame(all_score_checks)
        print("\nSCORE CHECKS:")
        print(score_df["score_status"].value_counts().to_string())

    print("\nREPORT DIRECTORY:")
    print(REPORT_DIR)

    print("\nIMPORTANT:")
    print("- No original datasets were modified.")
    print("- No models were trained.")
    print("- No team aliases were guessed.")
    print("- Duplicate fixture keys were excluded from matching.")

    print("\nAUDIT COMPLETE")


if __name__ == "__main__":
    main()
