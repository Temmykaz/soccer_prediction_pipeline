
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
    "championship": {
        "Birmingham City": "Birmingham",
        "Blackburn Rovers": "Blackburn",
        "Bolton Wanderers": "Bolton",
        "Cardiff City": "Cardiff",
        "Charlton Athletic": "Charlton",
        "Derby County": "Derby",
        "Norwich City": "Norwich",
        "Preston North End": "Preston",
        "Queens Park Rangers": "QPR",
        "Stoke City": "Stoke",
        "Swansea City": "Swansea",
        "West Bromwich Albion": "West Brom",
        "West Ham United": "West Ham",
        "Wolverhampton Wanderers": "Wolves",
    },
    "eredivisie": {
        "ADO Den Haag": "Den Haag",
        "AZ": "AZ Alkmaar",
        "Excelsior Rotterdam": "Excelsior",
        "FC Groningen": "Groningen",
        "FC Twente": "Twente",
        "FC Utrecht": "Utrecht",
        "Fortuna Sittard": "For Sittard",
        "N.E.C. Nijmegen": "Nijmegen",
        "PEC Zwolle": "Zwolle",
        "PSV": "PSV Eindhoven",
        "SC Cambuur": "Cambuur",
        "sc Heerenveen": "Heerenveen",
    },
    "primeira_liga": {
        "Académico": "Academica",
        "CD Nacional": "Nacional",
        "Casa Pia AC": "Casa Pia",
        "Estoril Praia": "Estoril",
        "Estrela Amadora": "Estrela",
        "FC Alverca": "Alverca",
        "FC Arouca": "Arouca",
        "FC Famalicão": "Famalicao",
        "FC Porto": "Porto",
        "Gil Vicente FC": "Gil Vicente",
        "Marítimo M.": "Maritimo",
        "Moreirense FC": "Moreirense",
        "Rio Ave FC": "Rio Ave",
        "SC Braga": "Sp Braga",
        "SL Benfica": "Benfica",
        "Sporting CP": "Sp Lisbon",
        "Vitória SC": "Guimaraes",
    },
    "pro_league": {
        "Cercle Brugge KSV": "Cercle Brugge",
        "KAA Gent": "Gent",
        "KV Kortrijk": "Kortrijk",
        "KV Mechelen": "Mechelen",
        "KVC Westerlo": "Westerlo",
        "OH Leuven": "Oud-Heverlee Leuven",
        "RAAL La Louvière": "RAAL La Louviere",
        "Racing Genk": "Genk",
        "Royal Charleroi SC": "Charleroi",
        "Sint-Truidense": "St Truiden",
        "Standard Liege": "Standard",
        "Union St.-Gilloise": "St. Gilloise",
        "Zulte-Waregem": "Waregem",
    },
    "super_lig": {
        "Erzurumspor": "Erzurum BB",
        "Eyüpspor": "Eyupspor",
        "Fenerbahçe": "Fenerbahce",
        "Gençlerbirligi": "Genclerbirligi",
        "Göztepe": "Goztep",
        "Istanbul Basaksehir": "Buyuksehyr",
        "Çaykur Rizespor": "Rizespor",
    },
    "scottish_premiership": {
        "Heart of Midlothian": "Hearts",
        "St. Johnstone": "St Johnstone",
        "St. Mirren": "St Mirren",
    },
}

# These clubs have no matching historical top-flight team
# in the downloaded historical files.
NEW_TEAMS_WITHOUT_HISTORY = {
    "bundesliga": {"SV 07 Elversberg"},
    "ligue_1": {"Le Mans FC"},
    "laliga": set(),
    "serie_a": set(),
    "championship": {"Lincoln City"},
    "eredivisie": set(),
    "primeira_liga": set(),
    "pro_league": {"Lommel SK"},
    "super_lig": {"Amedspor", "Çorum"},
    "scottish_premiership": set(),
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
