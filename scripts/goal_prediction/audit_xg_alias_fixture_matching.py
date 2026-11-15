from pathlib import Path
import re
import unicodedata
import pandas as pd


ROOT = Path("data/goal_prediction")

XG_FILE = Path(
    "data/goal_prediction/xg_data/processed/xgtables/"
    "historical_rolling/"
    "five_league_historical_xg_rolling_2017_2025.csv"
)

REPORT_DIR = Path(
    "data/goal_prediction/xg_data/reports/matching_audit"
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

# Explicit candidate mappings for this controlled test.
# These are applied only when the target exists in the xG source.
ALIASES = {
    "laliga": {
        "Celta": "Celta Vigo",
        "Sociedad": "Real Sociedad",
        "Betis": "Real Betis",
        "Ath Madrid": "Atletico Madrid",
        "Ath Bilbao": "Athletic Club",
        "Espanol": "Espanyol",
        "Vallecano": "Rayo Vallecano",
        "Valladolid": "Real Valladolid",
        "Huesca": "SD Huesca",
        "La Coruna": "Deportivo La Coruna",
        "Oviedo": "Real Oviedo",
    },

    "bundesliga": {
        "Mainz": "Mainz 05",
        "M'gladbach": "Borussia M.Gladbach",
        "Dortmund": "Borussia Dortmund",
        "Ein Frankfurt": "Eintracht Frankfurt",
        "Leverkusen": "Bayer Leverkusen",
        "RB Leipzig": "RasenBallsport Leipzig",
        "Stuttgart": "VfB Stuttgart",
        "FC Koln": "FC Cologne",
        "Hertha": "Hertha Berlin",
        "Heidenheim": "FC Heidenheim",
        "Hamburg": "Hamburger SV",
        "Hannover": "Hannover 96",
        "Fortuna Dusseldorf": "Fortuna Duesseldorf",
        "Bielefeld": "Arminia Bielefeld",
        "Nurnberg": "Nuernberg",
        "Greuther Furth": "Greuther Fuerth",
    },

    "serie_a": {
        "Milan": "AC Milan",
        "Parma": "Parma Calcio 1913",
        "Spal": "SPAL 2013",
    },

    "ligue_1": {
        "Paris SG": "Paris Saint Germain",
        "St Etienne": "Saint-Etienne",
        "Clermont": "Clermont Foot",
    },

    # EPL aliases deliberately withheld until its complete candidate
    # list has been reviewed.
    "epl": {
        "Man City": "Manchester City",
        "Man United": "Manchester United",
        "Newcastle": "Newcastle United",
        "Nott'm Forest": "Nottingham Forest",
        "West Brom": "West Bromwich Albion",
        "Wolves": "Wolverhampton Wanderers",
    },
}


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
    return re.sub(r"\s+", " ", value).strip()


def prepare_keys(df, date_col, home_col, away_col):
    result = df.copy()

    result["_date_key"] = (
        pd.to_datetime(result[date_col], errors="coerce")
        .dt.strftime("%Y-%m-%d")
    )

    result["_home_key"] = result[home_col].map(normalize_team)
    result["_away_key"] = result[away_col].map(normalize_team)

    return result


def parse_score(value):
    match = re.fullmatch(
        r"\s*(\d+)\s*[-:]\s*(\d+)\s*",
        str(value).strip()
    )

    if not match:
        return None

    return int(match.group(1)), int(match.group(2))


def main():

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 100)
    print("CONTROLLED HISTORICAL XG ALIAS MATCHING AUDIT")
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

    missing = [c for c in required_xg if c not in xg.columns]

    if missing:
        raise ValueError(f"Missing xG columns: {missing}")

    xg = prepare_keys(xg, "date", "home", "away")

    keys = ["_date_key", "_home_key", "_away_key"]

    xg_columns = [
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

    summaries = []
    recovered_all = []
    remaining_all = []
    score_checks = []
    alias_validation = []

    for league, slug in LEAGUES.items():

        print("\n" + "=" * 100)
        print("LEAGUE:", league)
        print("=" * 100)

        league_xg = xg[xg["league_slug"] == slug].copy()

        xg_teams = (
            set(league_xg["home"].dropna().astype(str))
            | set(league_xg["away"].dropna().astype(str))
        )

        xg_normalized = {
            normalize_team(team): team
            for team in xg_teams
        }

        aliases = ALIASES[league]
        valid_aliases = {}

        for source, target in aliases.items():

            if target not in xg_teams:
                alias_validation.append({
                    "league": league,
                    "source_name": source,
                    "target_name": target,
                    "status": "TARGET_NOT_FOUND",
                })
                continue

            valid_aliases[normalize_team(source)] = target

            alias_validation.append({
                "league": league,
                "source_name": source,
                "target_name": target,
                "status": "TARGET_VERIFIED",
            })

        print("Historical xG fixtures:", len(league_xg))
        print("Proposed aliases:", len(aliases))
        print("Verified aliases:", len(valid_aliases))

        xg_duplicate_mask = league_xg.duplicated(
            subset=keys,
            keep=False
        )

        safe_xg = league_xg.loc[~xg_duplicate_mask].copy()

        for split in SPLITS:

            goal_path = ROOT / league / split

            if not goal_path.exists():
                continue

            goal = pd.read_csv(goal_path)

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

            safe_goal = goal.loc[~goal_duplicate_mask].copy()

            eligible = safe_goal[
                safe_goal["_date_key"].notna()
                & (safe_goal["_date_key"] >= "2017-08-04")
            ].copy()

            # First pass: original normalized names.
            original_merge = eligible.merge(
                safe_xg[keys + xg_columns],
                on=keys,
                how="left",
                validate="one_to_one",
                indicator=True,
                suffixes=("_goal", "_xg")
            )

            original_matched = int(
                (original_merge["_merge"] == "both").sum()
            )

            # Second pass: apply only verified explicit aliases.
            mapped = eligible.copy()

            for side in ["home", "away"]:

                original_column = f"{side}_team"

                mapped_column = f"_{side}_mapped"

                mapped[mapped_column] = mapped[
                    original_column
                ].map(
                    lambda value: valid_aliases.get(
                        normalize_team(value),
                        value
                    )
                )

            mapped["_home_key"] = mapped["_home_mapped"].map(
                normalize_team
            )

            mapped["_away_key"] = mapped["_away_mapped"].map(
                normalize_team
            )

            alias_merge = mapped.merge(
                safe_xg[keys + xg_columns],
                on=keys,
                how="left",
                validate="one_to_one",
                indicator=True,
                suffixes=("_goal", "_xg")
            )

            matched = alias_merge[
                alias_merge["_merge"] == "both"
            ].copy()

            unmatched = alias_merge[
                alias_merge["_merge"] == "left_only"
            ].copy()

            # Compare actual scores again.
            for _, row in matched.iterrows():

                parsed = parse_score(row["score"])

                if parsed is None:
                    status = "UNPARSEABLE"
                    xg_home = None
                    xg_away = None
                else:
                    xg_home, xg_away = parsed

                    status = (
                        "MATCH"
                        if (
                            xg_home == int(row["full_time_home_goals"])
                            and xg_away == int(row["full_time_away_goals"])
                        )
                        else "MISMATCH"
                    )

                score_checks.append({
                    "league": league,
                    "split": split,
                    "match_date": row["match_date"],
                    "home_team": row["home_team"],
                    "away_team": row["away_team"],
                    "xg_home_name": row["home"],
                    "xg_away_name": row["away"],
                    "goal_home_goals": row["full_time_home_goals"],
                    "goal_away_goals": row["full_time_away_goals"],
                    "xg_source_score": row["score"],
                    "score_status": status,
                })

            # Save recovered fixtures only.
            newly_recovered = alias_merge[
                (alias_merge["_merge"] == "both")
            ].copy()

            if not newly_recovered.empty:

                newly_recovered["league"] = league
                newly_recovered["split"] = split

                recovered_all.append(newly_recovered)

            if not unmatched.empty:

                unmatched["league"] = league
                unmatched["split"] = split

                remaining_all.append(unmatched)

            total = len(eligible)
            mapped_count = len(matched)

            summary = {
                "league": league,
                "split": split,
                "eligible_goal_fixtures": total,
                "original_matches": original_matched,
                "matches_after_aliases": mapped_count,
                "additional_matches_recovered": (
                    mapped_count - original_matched
                ),
                "remaining_unmatched": len(unmatched),
                "original_match_rate_percent": round(
                    100 * original_matched / total, 2
                ) if total else None,
                "new_match_rate_percent": round(
                    100 * mapped_count / total, 2
                ) if total else None,
                "score_mismatches": sum(
                    item["score_status"] == "MISMATCH"
                    for item in score_checks
                    if item["league"] == league
                    and item["split"] == split
                ),
            }

            summaries.append(summary)

            print("\n", split)
            print("Eligible:", total)
            print("Original matches:", original_matched)
            print("After aliases:", mapped_count)
            print("Additional recovered:", mapped_count - original_matched)
            print("Still unmatched:", len(unmatched))
            print("New match rate:", summary["new_match_rate_percent"], "%")
            print("Score mismatches:", summary["score_mismatches"])

    summary_df = pd.DataFrame(summaries)

    summary_df.to_csv(
        REPORT_DIR / "alias_matching_summary.csv",
        index=False
    )

    if recovered_all:
        pd.concat(
            recovered_all,
            ignore_index=True
        ).to_csv(
            REPORT_DIR / "alias_recovered_fixtures.csv",
            index=False
        )

    if remaining_all:
        pd.concat(
            remaining_all,
            ignore_index=True
        ).to_csv(
            REPORT_DIR / "alias_remaining_unmatched_fixtures.csv",
            index=False
        )

    if score_checks:
        pd.DataFrame(score_checks).to_csv(
            REPORT_DIR / "alias_score_checks.csv",
            index=False
        )

    pd.DataFrame(alias_validation).to_csv(
        REPORT_DIR / "alias_validation.csv",
        index=False
    )

    print("\n" + "=" * 100)
    print("FINAL ALIAS MATCHING SUMMARY")
    print("=" * 100)

    print(summary_df.to_string(index=False))

    if score_checks:
        checks = pd.DataFrame(score_checks)

        print("\nSCORE CHECK RESULTS:")
        print(checks["score_status"].value_counts().to_string())

    print("\nREPORT DIRECTORY:")
    print(REPORT_DIR)

    print("\nNo original datasets were modified.")
    print("No models were trained.")
    print("No production files were modified.")
    print("EPL aliases were deliberately withheld.")

    print("\nCONTROLLED ALIAS AUDIT COMPLETE")


if __name__ == "__main__":
    main()

