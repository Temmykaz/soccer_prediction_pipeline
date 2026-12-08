from pathlib import Path
import json

import pandas as pd


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"
LEAGUE_DATA_DIR = DATA_DIR / "leagues"
OUTPUT_DIR = DATA_DIR / "goal_prediction"

LEAGUES = {
    "epl": "Premier League",
    "laliga": "La Liga",
    "bundesliga": "Bundesliga",
    "serie_a": "Serie A",
    "ligue_1": "Ligue 1",
    "championship": "EFL Championship",
    "eredivisie": "Eredivisie",
    "primeira_liga": "Primeira Liga",
    "pro_league": "Belgian Pro League",
    "super_lig": "Super Lig",
    "scottish_premiership": "Scottish Premiership",
}

TARGET_COLUMNS = [
    "full_time_home_goals",
    "full_time_away_goals",
]

DATE_COLUMN = "match_date"

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15


# ============================================================
# EPL FEATURE CONFIGURATION
# ============================================================

EPL_FEATURES = [
    "home_team",
    "away_team",
    "match_month",
    "match_day_of_week",

    "home_team_last5_matches",
    "home_team_last5_points",
    "home_team_last5_wins",
    "home_team_last5_draws",
    "home_team_last5_losses",
    "home_team_last5_goals_for",
    "home_team_last5_goals_against",
    "home_team_last5_goal_difference",

    "away_team_last5_matches",
    "away_team_last5_points",
    "away_team_last5_wins",
    "away_team_last5_draws",
    "away_team_last5_losses",
    "away_team_last5_goals_for",
    "away_team_last5_goals_against",
    "away_team_last5_goal_difference",

    "home_team_home_last5_matches",
    "home_team_home_last5_points",
    "home_team_home_last5_wins",
    "home_team_home_last5_draws",
    "home_team_home_last5_losses",
    "home_team_home_last5_goals_for",
    "home_team_home_last5_goals_against",
    "home_team_home_last5_goal_difference",

    "away_team_away_last5_matches",
    "away_team_away_last5_points",
    "away_team_away_last5_wins",
    "away_team_away_last5_draws",
    "away_team_away_last5_losses",
    "away_team_away_last5_goals_for",
    "away_team_away_last5_goals_against",
    "away_team_away_last5_goal_difference",

    "home_team_elo",
    "away_team_elo",
    "elo_difference",
]


# ============================================================
# DATA LOADING
# ============================================================

def load_league_data(league):

    if league == "epl":

        file_path = (
            DATA_DIR
            / "processed"
            / "epl_features.csv"
        )

    else:

        file_path = (
            LEAGUE_DATA_DIR
            / league
            / "processed"
            / "match_features.csv"
        )

    if not file_path.exists():

        raise FileNotFoundError(
            f"Dataset not found for {league}: {file_path}"
        )

    df = pd.read_csv(file_path)

    required_columns = [
        DATE_COLUMN,
        "home_team",
        "away_team",
        *TARGET_COLUMNS,
    ]

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"{league}: Missing columns: {missing}"
        )

    return df


# ============================================================
# DATA VALIDATION
# ============================================================

def validate_league_data(df, league):

    df = df.copy()

    df[DATE_COLUMN] = pd.to_datetime(
        df[DATE_COLUMN],
        errors="coerce",
    )

    # Generate calendar features when absent.
    if "match_month" not in df.columns:

        df["match_month"] = (
            df[DATE_COLUMN].dt.month
        )

    if "match_day_of_week" not in df.columns:

        df["match_day_of_week"] = (
            df[DATE_COLUMN].dt.day_of_week
        )

    df = df.dropna(
        subset=[
            DATE_COLUMN,
            "home_team",
            "away_team",
            *TARGET_COLUMNS,
        ]
    ).copy()

    for column in TARGET_COLUMNS:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    df = df.dropna(
        subset=TARGET_COLUMNS
    ).copy()

    for column in TARGET_COLUMNS:

        valid_goals = (
            (df[column] >= 0)
            & (df[column] % 1 == 0)
        )

        df = df.loc[valid_goals].copy()

        df[column] = df[column].astype(int)

    df = df[
        df["home_team"] != df["away_team"]
    ].copy()

    df = df.sort_values(
        DATE_COLUMN
    ).reset_index(drop=True)

    if len(df) < 100:

        raise ValueError(
            f"{league}: Insufficient valid matches: {len(df)}"
        )

    if df.duplicated(
        subset=[
            DATE_COLUMN,
            "home_team",
            "away_team",
        ]
    ).any():

        raise ValueError(
            f"{league}: Duplicate fixtures detected."
        )

    print(
        f"{league}: {len(df):,} valid matches"
    )

    return df


# ============================================================
# FEATURE SELECTION
# ============================================================

def select_features(df, league):

    excluded_columns = {
        DATE_COLUMN,
        "season",
        "target",
        *TARGET_COLUMNS,
    }

    if league == "epl":

        feature_columns = EPL_FEATURES.copy()

    else:

        feature_columns = [
            column
            for column in df.columns
            if column not in excluded_columns
        ]

    missing = [
        column
        for column in feature_columns
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"{league}: Missing approved features: {missing}"
        )

    if not feature_columns:

        raise ValueError(
            f"{league}: No usable features found."
        )

    return feature_columns


# ============================================================
# CHRONOLOGICAL DATA SPLITTING
# ============================================================

def split_league_data(df):

    unique_dates = (
        df[DATE_COLUMN]
        .drop_duplicates()
        .sort_values()
        .reset_index(drop=True)
    )

    total_dates = len(unique_dates)

    train_end = int(total_dates * TRAIN_RATIO)

    validation_end = int(
        total_dates * (TRAIN_RATIO + VALIDATION_RATIO)
    )

    if train_end == 0 or validation_end >= total_dates:
        raise ValueError("Insufficient unique dates for splitting.")

    train_cutoff = unique_dates.iloc[train_end - 1]
    validation_cutoff = unique_dates.iloc[validation_end - 1]

    train = df[
        df[DATE_COLUMN] <= train_cutoff
    ].copy()

    validation = df[
        (df[DATE_COLUMN] > train_cutoff)
        & (df[DATE_COLUMN] <= validation_cutoff)
    ].copy()

    test = df[
        df[DATE_COLUMN] > validation_cutoff
    ].copy()

    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("One or more chronological splits are empty.")

    return train, validation, test


# ============================================================
# SAVE DATASETS
# ============================================================

def save_league_datasets(
    league,
    train,
    validation,
    test,
    feature_columns,
):

    output_dir = OUTPUT_DIR / league

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    selected_columns = [
        DATE_COLUMN,
        "home_team",
        "away_team",
        *[
            column
            for column in feature_columns
            if column not in {
                DATE_COLUMN,
                "home_team",
                "away_team",
            }
        ],
        *TARGET_COLUMNS,
    ]

    for name, dataset in [
        ("train", train),
        ("validation", validation),
        ("test", test),
    ]:

        output_file = (
            output_dir / f"goal_{name}.csv"
        )

        dataset[selected_columns].to_csv(
            output_file,
            index=False,
        )

    metadata = {

        "league": league,

        "total_matches": (
            len(train)
            + len(validation)
            + len(test)
        ),

        "training_matches": len(train),
        "validation_matches": len(validation),
        "test_matches": len(test),

        "features": feature_columns,

        "feature_count": len(feature_columns),

        "target_columns": TARGET_COLUMNS,

        "split_method": "chronological",

        "train_date_range": [
            str(train[DATE_COLUMN].min()),
            str(train[DATE_COLUMN].max()),
        ],

        "validation_date_range": [
            str(validation[DATE_COLUMN].min()),
            str(validation[DATE_COLUMN].max()),
        ],

        "test_date_range": [
            str(test[DATE_COLUMN].min()),
            str(test[DATE_COLUMN].max()),
        ],
    }

    with open(
        output_dir / "metadata.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
        )

    return metadata


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_metadata = {}

    print("=" * 65)
    print("FIVE-LEAGUE GOAL DATASET PREPARATION")
    print("=" * 65)

    for league, league_name in LEAGUES.items():

        print(
            f"\nPreparing {league_name}..."
        )

        df = load_league_data(league)

        df = validate_league_data(
            df,
            league,
        )

        feature_columns = select_features(
            df,
            league,
        )

        train, validation, test = split_league_data(
            df
        )

        metadata = save_league_datasets(
            league,
            train,
            validation,
            test,
            feature_columns,
        )

        all_metadata[league] = metadata

        print(
            f"Training:   {len(train):,}"
        )

        print(
            f"Validation: {len(validation):,}"
        )

        print(
            f"Test:       {len(test):,}"
        )

        print(
            f"Features:   {len(feature_columns)}"
        )

        print(
            f"Saved: data/goal_prediction/{league}"
        )

    with open(
        OUTPUT_DIR / "all_leagues_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            all_metadata,
            file,
            indent=4,
        )

    print("\n" + "=" * 65)
    print("DATASET PREPARATION COMPLETED")
    print("=" * 65)

    print(
        f"\nOutput directory: {OUTPUT_DIR}"
    )


if __name__ == "__main__":

    main()
