from pathlib import Path
import re
import unicodedata
import pandas as pd

# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path("data/goal_prediction")

XG_FILE = ROOT / (
    "xg_data/processed/xgtables/historical_rolling/"
    "five_league_historical_xg_rolling_2017_2025.csv"
)

OUTPUT = ROOT / "xg_experiments/understat_historical"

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

TEAM_FEATURES = [
    "home_team_xg_for_last5",
    "home_team_xg_against_last5",
    "away_team_xg_for_last5",
    "away_team_xg_against_last5",
]

VENUE_FEATURES = [
    "home_venue_xg_for_last5",
    "home_venue_xg_against_last5",
    "away_venue_xg_for_last5",
    "away_venue_xg_against_last5",
]

ALIASES = {
    "epl": {
        "Man City": "Manchester City",
        "Man United": "Manchester United",
        "Newcastle": "Newcastle United",
        "Nott'm Forest": "Nottingham Forest",
        "West Brom": "West Bromwich Albion",
        "Wolves": "Wolverhampton Wanderers",
    },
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
}


# ============================================================
# HELPERS
# ============================================================

def normalize(value):
    if pd.isna(value):
        return ""

    value = unicodedata.normalize(
        "NFKD", str(value).strip().casefold()
    )

    value = "".join(
        c for c in value
        if not unicodedata.combining(c)
    )

    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def prepare_date(df, column):
    df[column] = pd.to_datetime(
        df[column], errors="coerce"
    )
    return df


def make_keys(df, date_col, home_col, away_col):
    result = df.copy()

    result["_date_key"] = (
        pd.to_datetime(result[date_col], errors="coerce")
        .dt.strftime("%Y-%m-%d")
    )

    result["_home_key"] = result[home_col].map(normalize)
    result["_away_key"] = result[away_col].map(normalize)

    return result


def parse_score(value):
    match = re.fullmatch(
        r"\s*(\d+)\s*[-:]\s*(\d+)\s*",
        str(value).strip()
    )

    if not match:
        return None

    return int(match.group(1)), int(match.group(2))


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 85)
    print("HISTORICAL XG EXPERIMENTAL DATASET BUILDER")
    print("=" * 85)

    if not XG_FILE.exists():
        raise FileNotFoundError(XG_FILE)

    xg = pd.read_csv(XG_FILE)

    required_xg = [
        "league_slug", "date", "home", "away", "score",
        "home_xg", "away_xg",
        *TEAM_FEATURES,
        *VENUE_FEATURES,
    ]

    missing = [c for c in required_xg if c not in xg.columns]

    if missing:
        raise ValueError(f"Missing xG columns: {missing}")

    if not {
        "full_time_home_goals",
        "full_time_away_goals",
    }.issubset(pd.read_csv(ROOT / "epl/goal_train.csv", nrows=0).columns):
        raise ValueError("Goal datasets are missing expected target columns.")

    xg["date"] = pd.to_datetime(xg["date"], errors="coerce")
    xg = xg[xg["date"].notna()].copy()

    xg["league_slug"] = xg["league_slug"].astype(str)

    xg = make_keys(xg, "date", "home", "away")

    keys = ["_date_key", "_home_key", "_away_key"]

    if xg.duplicated(["league_slug"] + keys).any():
        raise ValueError("Duplicate historical xG fixture keys detected.")

    xg_end = xg["date"].max()

    print("Historical xG coverage:", xg["date"].min().date(),
          "to", xg_end.date())

    xg_features = TEAM_FEATURES + VENUE_FEATURES

    xg_columns = keys + [
        "home", "away", "score", "home_xg", "away_xg"
    ] + xg_features

    summaries = []
    alias_checks = []

    for league, slug in LEAGUES.items():

        print("\n" + "=" * 85)
        print("LEAGUE:", league)
        print("=" * 85)

        league_xg = xg[xg["league_slug"] == slug].copy()

        if league_xg.empty:
            raise ValueError(f"No xG data found for {league}")

        source_teams = (
            set(league_xg["home"].dropna().astype(str))
            | set(league_xg["away"].dropna().astype(str))
        )

        aliases = {}

        for source, target in ALIASES[league].items():

            if target not in source_teams:
                raise ValueError(
                    f"Unverified alias in {league}: "
                    f"{source} -> {target}"
                )

            aliases[normalize(source)] = target

            alias_checks.append({
                "league": league,
                "source": source,
                "target": target,
                "status": "VERIFIED",
            })

        league_xg = league_xg[xg_columns].copy()

        for split in SPLITS:

            goal_path = ROOT / league / split

            if not goal_path.exists():
                raise FileNotFoundError(goal_path)

            goal = pd.read_csv(goal_path)

            required_goal = [
                "match_date",
                "home_team",
                "away_team",
                "full_time_home_goals",
                "full_time_away_goals",
            ]

            missing_goal = [
                c for c in required_goal if c not in goal.columns
            ]

            if missing_goal:
                raise ValueError(
                    f"{league}/{split}: missing columns {missing_goal}"
                )

            goal["_original_order"] = range(len(goal))

            goal = make_keys(
                goal, "match_date", "home_team", "away_team"
            )

            if goal.duplicated(keys).any():
                raise ValueError(
                    f"Duplicate goal fixture keys: {league}/{split}"
                )

            # Apply only the verified team aliases.
            for side in ["home", "away"]:
                team_col = f"{side}_team"
                key_col = f"_{side}_key"

                mapped_names = goal[team_col].map(
                    lambda v: aliases.get(normalize(v), v)
                )

                goal[key_col] = mapped_names.map(normalize)

            # Historical date coverage only.
            goal_dates = pd.to_datetime(
                goal["match_date"], errors="coerce"
            )

            eligible = goal[
                goal_dates.notna()
                & (goal_dates >= pd.Timestamp("2017-08-04"))
                & (goal_dates <= xg_end)
            ].copy()

            # Prevent accidental collisions with existing features.
            collisions = set(xg_features).intersection(goal.columns)

            if collisions:
                raise ValueError(
                    f"Existing goal columns collide with xG features: "
                    f"{sorted(collisions)}"
                )

            merged = eligible.merge(
                league_xg,
                on=keys,
                how="left",
                validate="one_to_one",
                indicator=True,
                suffixes=("", "_source"),
            )

            matched = merged[merged["_merge"] == "both"].copy()

            # Only complete actual-match xG is eligible.
            complete_mask = (
                matched["home_xg"].notna()
                & matched["away_xg"].notna()
            )

            complete = matched[complete_mask].copy()

            # Verify actual scores against the xG source.
            mismatches = []

            for _, row in complete.iterrows():

                parsed = parse_score(row["score"])

                if parsed is None:
                    mismatches.append(
                        (row["match_date"], "UNPARSEABLE")
                    )
                    continue

                if (
                    parsed[0] != int(row["full_time_home_goals"])
                    or parsed[1] != int(row["full_time_away_goals"])
                ):
                    mismatches.append(
                        (row["match_date"], "SCORE_MISMATCH")
                    )

            if mismatches:
                raise ValueError(
                    f"Score validation failed: {league}/{split}: "
                    f"{mismatches[:5]}"
                )

            # Preserve original ordering.
            complete = complete.sort_values("_original_order")

            # Remove matching-only columns from experiment datasets.
            base_columns = list(goal.columns)

            base_columns = [
                c for c in base_columns
                if c not in keys and c != "_original_order"
            ]

            base = complete[base_columns].copy()

            team_data = base.copy()

            for feature in TEAM_FEATURES:
                team_data[feature] = complete[feature].values

            venue_data = team_data.copy()

            for feature in VENUE_FEATURES:
                venue_data[feature] = complete[feature].values

            # Save identical fixture sets across all variants.
            variants = {
                "baseline": base,
                "team_xg": team_data,
                "team_venue_xg": venue_data,
            }

            for variant, dataset in variants.items():

                output_dir = OUTPUT / variant / league
                output_dir.mkdir(parents=True, exist_ok=True)

                dataset.to_csv(
                    output_dir / split,
                    index=False
                )

            summary = {
                "league": league,
                "split": split,
                "original_goal_rows": len(goal),
                "historically_eligible": len(eligible),
                "matched_xg_fixtures": len(matched),
                "complete_xg_fixtures": len(complete),
                "incomplete_xg_excluded": len(matched) - len(complete),
                "no_historical_match": len(eligible) - len(matched),
                "score_mismatches": 0,
                "baseline_rows": len(base),
                "team_xg_rows": len(team_data),
                "team_venue_xg_rows": len(venue_data),
                "missing_team_rolling_values": int(
                    team_data[TEAM_FEATURES].isna().sum().sum()
                ),
                "missing_venue_rolling_values": int(
                    venue_data[VENUE_FEATURES].isna().sum().sum()
                ),
            }

            summaries.append(summary)

            print(
                f"{split}: {len(complete)} complete fixtures | "
                f"{len(matched) - len(complete)} incomplete xG excluded"
            )

    # Save reports.
    report_dir = OUTPUT / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    summary_df = pd.DataFrame(summaries)

    summary_df.to_csv(
        report_dir / "experimental_dataset_summary.csv",
        index=False
    )

    pd.DataFrame(alias_checks).to_csv(
        report_dir / "verified_aliases.csv",
        index=False
    )

    # Confirm all three variants have identical row counts.
    if not (
        (summary_df["baseline_rows"] == summary_df["team_xg_rows"]).all()
        and
        (summary_df["baseline_rows"] == summary_df["team_venue_xg_rows"]).all()
    ):
        raise ValueError("Experimental variants have unequal row counts.")

    total = int(summary_df["complete_xg_fixtures"].sum())

    print("\n" + "=" * 85)
    print("EXPERIMENTAL DATASET BUILD COMPLETE")
    print("=" * 85)

    print(summary_df.to_string(index=False))

    print("\nTotal complete matched fixtures:", total)
    print("Variants created: 3")
    print("Leagues:", len(LEAGUES))
    print("Score mismatches: 0")

    print("\nOutput directory:")
    print(OUTPUT)

    print("\nProduction datasets were not modified.")
    print("Production models were not modified.")
    print("No models were trained.")


if __name__ == "__main__":
    main()
