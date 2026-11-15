from pathlib import Path
import re
import unicodedata
import pandas as pd


INPUT_FILE = Path(
    "data/goal_prediction/xg_data/processed/xgtables/"
    "historical_understat/five_league_historical_xg_2017_2025.csv"
)

OUTPUT_DIR = Path(
    "data/goal_prediction/xg_data/reports/historical_team_audit"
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


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_FILE)

    records = []

    for (league, slug, season), group in df.groupby(
        ["league", "league_slug", "season_label"]
    ):
        names = (
            set(group["home"].dropna().astype(str).str.strip())
            | set(group["away"].dropna().astype(str).str.strip())
        )

        for name in sorted(names):
            records.append({
                "league": league,
                "league_slug": slug,
                "season": season,
                "team_name": name,
                "normalized_name": normalize(name),
            })

    inventory = pd.DataFrame(records)

    # Find normalized identities that have multiple original
    # spellings across different seasons of the same league.
    variants = (
        inventory.groupby(
            ["league", "league_slug", "normalized_name"]
        )
        .agg(
            original_name_count=("team_name", "nunique"),
            original_names=(
                "team_name",
                lambda values: " | ".join(sorted(set(values)))
            ),
            seasons=(
                "season",
                lambda values: " | ".join(sorted(set(values)))
            ),
            season_count=("season", "nunique"),
        )
        .reset_index()
    )

    variants = variants[
        variants["original_name_count"] > 1
    ].copy()

    # Check fixture ID uniqueness.
    duplicate_ids = pd.DataFrame()

    if "fixture_id" in df.columns:
        duplicate_ids = df[
            df["fixture_id"].duplicated(keep=False)
        ].sort_values("fixture_id")

    inventory_file = (
        OUTPUT_DIR / "historical_team_names_by_season.csv"
    )

    variants_file = (
        OUTPUT_DIR / "historical_team_name_variants.csv"
    )

    duplicates_file = (
        OUTPUT_DIR / "historical_duplicate_fixture_ids.csv"
    )

    inventory.to_csv(inventory_file, index=False)
    variants.to_csv(variants_file, index=False)
    duplicate_ids.to_csv(duplicates_file, index=False)

    print("=" * 85)
    print("HISTORICAL TEAM NAME CONSISTENCY AUDIT")
    print("=" * 85)

    print("\nUNIQUE TEAM NAME RECORDS:", len(inventory))
    print("CROSS-SEASON SPELLING VARIANTS:", len(variants))
    print("DUPLICATE FIXTURE ID ROWS:", len(duplicate_ids))

    print("\nCROSS-SEASON NAME VARIANTS:")

    if variants.empty:
        print("No punctuation/accent normalization variants detected.")
    else:
        print(
            variants[
                [
                    "league",
                    "original_names",
                    "seasons",
                    "season_count",
                ]
            ].to_string(index=False)
        )

    print("\nTEAM NAME INVENTORY BY LEAGUE:")
    print(
        inventory.groupby("league")["team_name"]
        .nunique()
        .to_string()
    )

    print("\nOUTPUT FILES:")
    print(inventory_file.resolve())
    print(variants_file.resolve())
    print(duplicates_file.resolve())

    print("\nAUDIT COMPLETE")


if __name__ == "__main__":
    main()
