from pathlib import Path
import re
import unicodedata
import pandas as pd


HISTORICAL_FILE = Path(
    "data/goal_prediction/xg_data/processed/xgtables/"
    "historical_understat/five_league_historical_xg_2017_2025.csv"
)

CURRENT_FILE = Path(
    "data/goal_prediction/xg_data/processed/xgtables/"
    "integrated_2026_27/five_league_xg_matched_2026_27.csv"
)


def normalize(name):
    value = str(name).strip().lower()
    value = unicodedata.normalize("NFKD", value)
    value = "".join(
        c for c in value
        if not unicodedata.combining(c)
    )
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def find_team_columns(df):
    pairs = [
        ("home", "away"),
        ("home_team", "away_team"),
        ("home_team_name", "away_team_name"),
        ("home_name", "away_name"),
    ]

    for home_col, away_col in pairs:
        if home_col in df.columns and away_col in df.columns:
            return home_col, away_col

    return None, None


def get_teams(df, home_col, away_col):
    return sorted(
        set(df[home_col].dropna().astype(str).str.strip())
        | set(df[away_col].dropna().astype(str).str.strip())
    )


def main():
    historical = pd.read_csv(HISTORICAL_FILE)
    current = pd.read_csv(CURRENT_FILE)

    print("=" * 85)
    print("UNDERSTAT VS SPORTMONKS TEAM NAME COMPARISON")
    print("=" * 85)

    print("\nCURRENT DATASET COLUMNS:")
    print(current.columns.tolist())

    current_home, current_away = find_team_columns(current)

    if current_home is None:
        print(
            "\nCould not automatically identify current home/away "
            "team columns. Please send the column list above."
        )
        return

    print("\nDetected current team columns:")
    print("Home:", current_home)
    print("Away:", current_away)

    historical_2526 = historical[
        historical["season_year"] == 2025
    ].copy()

    league_mapping = {
        "epl": "epl",
        "la-liga": "laliga",
        "serie-a": "seriea",
        "bundesliga": "bundesliga",
        "ligue-1": "ligue1",
    }

    historical_slug_to_name = {
        "epl": "Premier League",
        "la-liga": "La Liga",
        "serie-a": "Serie A",
        "bundesliga": "Bundesliga",
        "ligue-1": "Ligue 1",
    }

    # Identify the current league column.
    league_col = next(
        (
            col for col in ["league", "league_name"]
            if col in current.columns
        ),
        None
    )

    if league_col is None:
        print("\nNo current league column found.")
        return

    historical_names = {
        slug: get_teams(
            group, "home", "away"
        )
        for slug, group in historical_2526.groupby("league_slug")
    }

    current["league_compare"] = (
        current[league_col]
        .astype(str)
        .str.lower()
        .str.replace(r"[^a-z0-9]", "", regex=True)
    )

    for slug, league_name in historical_slug_to_name.items():
        if slug not in historical_names:
            continue

        key = re.sub(r"[^a-z0-9]", "", league_name.lower())

        league_current = current[
            current["league_compare"] == key
        ]

        print("\n" + "-" * 75)
        print("LEAGUE:", league_name)

        if league_current.empty:
            print("No matching current league rows found.")
            print("Available current league values:")
            print(sorted(current[league_col].dropna().unique()))
            continue

        current_names = get_teams(
            league_current,
            current_home,
            current_away
        )

        old_map = {
            normalize(name): name
            for name in historical_names[slug]
        }

        new_map = {
            normalize(name): name
            for name in current_names
        }

        old_keys = set(old_map)
        new_keys = set(new_map)

        shared = sorted(old_keys & new_keys)
        historical_only = sorted(old_keys - new_keys)
        current_only = sorted(new_keys - old_keys)

        print("Historical 2025/26 teams:", len(old_map))
        print("Current 2026/27 teams:", len(new_map))
        print("Exact normalized matches:", len(shared))

        print("\nMATCHED:")
        for key in shared:
            print(
                f"  {old_map[key]}  <->  {new_map[key]}"
            )

        print("\nHISTORICAL ONLY:")
        for key in historical_only:
            print(" ", old_map[key])

        print("\nCURRENT ONLY:")
        for key in current_only:
            print(" ", new_map[key])

    print("\n" + "=" * 85)
    print("NAME COMPARISON COMPLETE")
    print("=" * 85)


if __name__ == "__main__":
    main()
