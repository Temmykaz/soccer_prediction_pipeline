from pathlib import Path
import pandas as pd


HISTORICAL_FILE = Path(
    "data/goal_prediction/xg_data/processed/xgtables/"
    "historical_understat/five_league_historical_xg_2017_2025.csv"
)

CURRENT_FILE = Path(
    "data/goal_prediction/xg_data/processed/xgtables/"
    "integrated_2026_27/five_league_xg_matched_2026_27.csv"
)

OUTPUT_DIR = Path(
    "data/goal_prediction/xg_data/reports/historical_team_audit"
)

LEAGUES = {
    "epl": "Premier League",
    "la-liga": "La Liga",
    "serie-a": "Serie A",
    "bundesliga": "Bundesliga",
    "ligue-1": "Ligue 1",
}

# Historical Understat name -> current Sportmonks name.
ALIASES = {
    "la-liga": {
        "Athletic Club": "Ath Bilbao",
        "Atletico Madrid": "Ath Madrid",
        "Celta Vigo": "Celta",
        "Espanyol": "Espanol",
        "Rayo Vallecano": "Vallecano",
        "Real Betis": "Betis",
        "Real Sociedad": "Sociedad",
    },
    "serie-a": {
        "AC Milan": "Milan",
        "Parma Calcio 1913": "Parma",
    },
    "bundesliga": {
        "Bayer Leverkusen": "Leverkusen",
        "Borussia Dortmund": "Dortmund",
        "Borussia M.Gladbach": "M'gladbach",
        "Eintracht Frankfurt": "Ein Frankfurt",
        "FC Cologne": "FC Koln",
        "Hamburger SV": "Hamburg",
        "Mainz 05": "Mainz",
        "RasenBallsport Leipzig": "RB Leipzig",
        "VfB Stuttgart": "Stuttgart",
    },
    "ligue-1": {
        "Paris Saint Germain": "Paris SG",
    },
}


def get_teams(df):
    return sorted(
        set(df["home_team"].dropna().astype(str).str.strip())
        | set(df["away_team"].dropna().astype(str).str.strip())
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    historical = pd.read_csv(HISTORICAL_FILE)
    current = pd.read_csv(CURRENT_FILE)

    historical = historical[
        historical["season_year"] == 2025
    ].copy()

    alias_records = []
    report_records = []

    print("=" * 85)
    print("EXPLICIT TEAM ALIAS VALIDATION")
    print("=" * 85)

    for slug, league_name in LEAGUES.items():

        old_group = historical[
            historical["league_slug"] == slug
        ]

        new_group = current[
            current["league"] == league_name
        ]

        if old_group.empty:
            print(f"\n{league_name}: No historical records")
            continue

        old_teams = sorted(
            set(old_group["home"].dropna().astype(str).str.strip())
            | set(old_group["away"].dropna().astype(str).str.strip())
        )

        if new_group.empty:
            print(f"\n{league_name}: No current 2026/27 records")
            print("Current team comparison skipped.")
            continue

        new_teams = get_teams(new_group)

        old_set = set(old_teams)
        new_set = set(new_teams)

        league_aliases = ALIASES.get(slug, {})

        validated_aliases = {}

        for old_name, new_name in league_aliases.items():
            old_exists = old_name in old_set
            new_exists = new_name in new_set

            status = (
                "VALIDATED"
                if old_exists and new_exists
                else "CHECK_REQUIRED"
            )

            alias_records.append({
                "league": league_name,
                "historical_understat_name": old_name,
                "current_sportmonks_name": new_name,
                "historical_name_exists": old_exists,
                "current_name_exists": new_exists,
                "status": status,
            })

            if status == "VALIDATED":
                validated_aliases[old_name] = new_name

        mapped_old_names = {
            validated_aliases.get(name, name)
            for name in old_teams
        }

        matched = sorted(mapped_old_names & new_set)
        historical_only = sorted(mapped_old_names - new_set)
        current_only = sorted(new_set - mapped_old_names)

        print("\n" + "-" * 75)
        print(league_name)
        print("Historical clubs:", len(old_teams))
        print("Current clubs:", len(new_teams))
        print("Validated aliases:", len(validated_aliases))
        print("Matched clubs after aliases:", len(matched))

        print("\nUNRESOLVED HISTORICAL CLUBS:")
        for name in historical_only:
            print(" ", name)

        print("\nUNRESOLVED CURRENT CLUBS:")
        for name in current_only:
            print(" ", name)

        for name in historical_only:
            report_records.append({
                "league": league_name,
                "comparison": "historical_only",
                "team_name": name,
            })

        for name in current_only:
            report_records.append({
                "league": league_name,
                "comparison": "current_only",
                "team_name": name,
            })

        report_records.append({
            "league": league_name,
            "comparison": "summary",
            "team_name": (
                f"historical={len(old_teams)}; "
                f"current={len(new_teams)}; "
                f"matched={len(matched)}; "
                f"aliases={len(validated_aliases)}"
            ),
        })

    aliases_df = pd.DataFrame(alias_records)
    report_df = pd.DataFrame(report_records)

    aliases_file = (
        OUTPUT_DIR
        / "manual_team_aliases_understat_to_sportmonks.csv"
    )

    report_file = (
        OUTPUT_DIR
        / "understat_sportmonks_alias_validation_report.csv"
    )

    aliases_df.to_csv(aliases_file, index=False)
    report_df.to_csv(report_file, index=False)

    print("\n" + "=" * 85)
    print("ALIAS VALIDATION RESULTS")
    print("=" * 85)

    if not aliases_df.empty:
        print(
            aliases_df[
                [
                    "league",
                    "historical_understat_name",
                    "current_sportmonks_name",
                    "status",
                ]
            ].to_string(index=False)
        )

    print("\nReports written:")
    print(aliases_file.resolve())
    print(report_file.resolve())

    print("\nNo source datasets were modified.")
    print("ALIAS VALIDATION COMPLETE")


if __name__ == "__main__":
    main()
