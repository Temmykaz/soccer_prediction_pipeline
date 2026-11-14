
from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "data" / "leagues"

# Current 2026/27 names -> historical football-data names.
TEAM_ALIASES = {
    "laliga": {
        "Athletic Club": "Ath Bilbao",
        "Atlético de Madrid": "Ath Madrid",
        "CA Osasuna": "Osasuna",
        "Deportivo Alavés": "Alaves",
        "Elche CF": "Elche",
        "FC Barcelona": "Barcelona",
        "Getafe CF": "Getafe",
        "Levante UD": "Levante",
        "Málaga CF": "Malaga",
        "R. Racing Club": "Santander",
        "RC Deportivo": "La Coruna",
        "RCD Espanyol de Barcelona": "Espanol",
        "Rayo Vallecano": "Vallecano",
        "Real Betis": "Betis",
        "Real Sociedad": "Sociedad",
        "Sevilla FC": "Sevilla",
        "Valencia CF": "Valencia",
        "Villarreal CF": "Villarreal",
    },
    "bundesliga": {
        "1. FC Köln": "FC Koln",
        "1. FC Union Berlin": "Union Berlin",
        "1. FSV Mainz 05": "Mainz",
        "Bayer 04 Leverkusen": "Leverkusen",
        "Borussia Dortmund": "Dortmund",
        "Borussia Mönchengladbach": "M'gladbach",
        "Eintracht Frankfurt": "Ein Frankfurt",
        "FC Augsburg": "Augsburg",
        "FC Bayern München": "Bayern Munich",
        "FC Schalke 04": "Schalke 04",
        "Hamburger SV": "Hamburg",
        "SC Freiburg": "Freiburg",
        "SC Paderborn 07": "Paderborn",
        "SV Werder Bremen": "Werder Bremen",
        "TSG Hoffenheim": "Hoffenheim",
        "VfB Stuttgart": "Stuttgart",
    },
    "serie_a": {
        "Internazionale": "Inter",
    },
    "ligue_1": {
        "AJ Auxerre": "Auxerre",
        "AS Monaco": "Monaco",
        "Angers SCO": "Angers",
        "Estac Troyes": "Troyes",
        "FC Lorient": "Lorient",
        "Havre Athletic Club": "Le Havre",
        "LOSC Lille": "Lille",
        "OGC Nice": "Nice",
        "Olympique Lyonnais": "Lyon",
        "Olympique de Marseille": "Marseille",
        "Paris Saint-Germain": "Paris SG",
        "RC Lens": "Lens",
        "RC Strasbourg Alsace": "Strasbourg",
        "Stade Brestois 29": "Brest",
        "Stade Rennais FC": "Rennes",
	"Stade Rennais": "Rennes",
        "Toulouse FC": "Toulouse",
	
    },
}

# These clubs have no matching historical top-flight team
# in the downloaded historical files.
NEW_TEAMS_WITHOUT_HISTORY = {
    "bundesliga": {"SV 07 Elversberg"},
    "ligue_1": {"Le Mans FC"},
    "laliga": set(),
    "serie_a": set(),
}

TEAM_COLUMNS = ["home_team", "away_team"]


def load_historical_team_names(league):
    historical_dir = BASE / league / "historical"

    files = sorted(historical_dir.glob("results_*.csv"))

    if not files:
        raise FileNotFoundError(
            f"No historical files found for {league}"
        )

    frames = [pd.read_csv(file) for file in files]
    historical = pd.concat(frames, ignore_index=True)

    teams = (
        set(historical["home_team"].dropna().astype(str))
        | set(historical["away_team"].dropna().astype(str))
    )

    return teams


def normalize_file(league, source_file, output_file, historical_teams):
    if not source_file.exists():
        raise FileNotFoundError(
            f"Missing input file: {source_file}"
        )

    df = pd.read_csv(source_file)

    missing_columns = [
        col for col in TEAM_COLUMNS if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{source_file.name} is missing columns: {missing_columns}"
        )

    aliases = TEAM_ALIASES[league]

    for column in TEAM_COLUMNS:
        df[column] = (
            df[column]
            .astype(str)
            .replace(aliases)
        )

    normalized_teams = (
        set(df["home_team"].dropna())
        | set(df["away_team"].dropna())
    )

    allowed_new = NEW_TEAMS_WITHOUT_HISTORY[league]

    unexpected = normalized_teams - historical_teams - allowed_new

    if unexpected:
        raise ValueError(
            f"\nUnmapped teams in {league} / {source_file.name}:\n"
            + "\n".join(sorted(unexpected))
        )

    output_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_file, index=False)

    print(f"\nInput:  {source_file.name}")
    print(f"Output: {output_file.name}")
    print(f"Rows:   {len(df)}")

    if allowed_new:
        present_new = normalized_teams & allowed_new
        if present_new:
            print("Teams without historical top-flight records:")
            for team in sorted(present_new):
                print(f"  - {team}")

    return normalized_teams


def main():
    print("=" * 65)
    print("NORMALIZING CURRENT LEAGUE TEAM NAMES")
    print("=" * 65)

    for league in TEAM_ALIASES:
        print(f"\n\n{'=' * 65}")
        print(league.upper())
        print("=" * 65)

        historical_teams = load_historical_team_names(league)

        current_dir = BASE / league / "current"
        normalized_dir = current_dir / "normalized"

        normalize_file(
            league,
            current_dir / "results_2627.csv",
            normalized_dir / "results_2627.csv",
            historical_teams,
        )

        normalize_file(
            league,
            current_dir / "fixtures_2627.csv",
            normalized_dir / "fixtures_2627.csv",
            historical_teams,
        )

    print("\n" + "=" * 65)
    print("TEAM-NAME NORMALIZATION COMPLETED")
    print("Original downloaded files were not modified.")
    print("=" * 65)


if __name__ == "__main__":
    main()
