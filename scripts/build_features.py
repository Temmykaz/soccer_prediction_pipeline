
from pathlib import Path

import pandas as pd

from soccer_pipeline.features.form_features import build_form_features
from soccer_pipeline.features.elo_features import build_elo_features


def main():
    project_root = Path(__file__).resolve().parents[1]

    input_path = (
        project_root
        / "data"
        / "processed"
        / "epl_historical_matches.csv"
    )

    output_path = (
        project_root
        / "data"
        / "processed"
        / "epl_features.csv"
    )

    print("Loading historical EPL matches...")
    matches = pd.read_csv(input_path)

    print(f"Loaded {len(matches):,} matches.")

    print("\nBuilding historical form features...")
    featured_matches = build_form_features(
        matches,
        window=5,
    )

    print("Building pre-match Elo features...")
    featured_matches = build_elo_features(
        featured_matches,
        initial_rating=1500.0,
        k_factor=20.0,
        home_advantage=60.0,
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    featured_matches.to_csv(
        output_path,
        index=False,
    )

    print("\nFeature generation completed successfully.")
    print(f"Original rows: {len(matches):,}")
    print(f"Output rows: {len(featured_matches):,}")
    print(f"Original columns: {len(matches.columns)}")
    print(f"Output columns: {len(featured_matches.columns)}")
    print(
        f"New columns: "
        f"{len(featured_matches.columns) - len(matches.columns)}"
    )

    print(f"\nSaved dataset to: {output_path}")

    feature_columns = [
        "home_team_last5_matches",
        "home_team_last5_points",
        "away_team_last5_matches",
        "away_team_last5_points",
        "home_team_elo",
        "away_team_elo",
        "elo_difference",
    ]

    print("\nSample generated features:")
    print(
        featured_matches[feature_columns]
        .head(10)
        .to_string(index=False)
    )

    print("\nElo feature summary:")
    print(
        featured_matches[
            [
                "home_team_elo",
                "away_team_elo",
                "elo_difference",
            ]
        ].describe().round(2)
    )


if __name__ == "__main__":
    main()
