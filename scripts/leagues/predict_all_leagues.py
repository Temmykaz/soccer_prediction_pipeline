from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

LEAGUES = [
    "laliga",
    "bundesliga",
    "serie_a",
    "ligue_1",
    "championship",
    "eredivisie",
    "primeira_liga",
    "pro_league",
    "super_lig",
    "scottish_premiership",
]

OUTCOMES = ["H", "D", "A"]

EXCLUDED_COLUMNS = {
    "home_team",
    "away_team",
    "match_date",
    "season",
    "target",
    "full_time_result",
    "full_time_home_goals",
    "full_time_away_goals",
}


def get_feature_columns(model, metadata, fixture_df):
    """
    Recover the exact feature order used during model training.
    """

    # Prefer the feature names stored by the trained pipeline.
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)

    # Try the final classifier inside the pipeline.
    if hasattr(model, "named_steps"):
        classifier = model.named_steps.get("classifier")

        if classifier is not None:
            if hasattr(classifier, "feature_names_in_"):
                return list(classifier.feature_names_in_)

    # Try saved training metadata.
    if isinstance(metadata, dict):
        columns = metadata.get("feature_columns")

        if columns:
            return list(columns)

    # Fallback: numeric fixture columns only.
    numeric_columns = fixture_df.select_dtypes(
        include=[np.number]
    ).columns.tolist()

    return [
        column
        for column in numeric_columns
        if column not in EXCLUDED_COLUMNS
    ]


def predict_league(slug):
    print("\n" + "=" * 75)
    print(f"PREDICTING: {slug.upper()}")
    print("=" * 75)

    league_dir = ROOT / "data" / "leagues" / slug

    fixture_path = (
        league_dir
        / "processed"
        / "upcoming_fixture_features.csv"
    )

    training_path = (
        league_dir
        / "processed"
        / "match_features.csv"
    )

    model_dir = ROOT / "models" / "leagues" / slug

    model_path = model_dir / "random_forest_model.joblib"

    metadata_path = model_dir / "model_metrics.json"

    # Check required files.
    required_files = [
        fixture_path,
        training_path,
        model_path,
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required file not found: {file_path}"
            )

    # Load upcoming fixtures and trained model.
    fixtures = pd.read_csv(fixture_path)

    if fixtures.empty:
        raise ValueError(
            f"No upcoming fixtures found for {slug}."
        )

    model = joblib.load(model_path)

    # Load metadata if available.
    metadata = {}

    if metadata_path.exists():
        metadata = json.loads(
            metadata_path.read_text(encoding="utf-8")
        )

    # Recover exact model input columns.
    feature_columns = get_feature_columns(
        model,
        metadata,
        fixtures,
    )

    if not feature_columns:
        raise ValueError(
            f"Could not identify model features for {slug}."
        )

    missing_columns = [
        column
        for column in feature_columns
        if column not in fixtures.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing model features for {slug}: "
            f"{missing_columns}"
        )

    # Prepare model input in the original training order.
    X = fixtures[feature_columns].copy()

    for column in feature_columns:
        X[column] = pd.to_numeric(
            X[column],
            errors="coerce",
        )

    # Generate probabilities.
    probabilities = model.predict_proba(X)

    # Recover the model's actual class order.
    if hasattr(model, "named_steps"):
        model_classes = (
            model.named_steps["classifier"].classes_
        )
    else:
        model_classes = model.classes_

    model_classes = [
        str(label).upper()
        for label in model_classes
    ]

    # Convert probabilities into H, D, A order.
    ordered_probabilities = np.zeros(
        (len(fixtures), 3),
        dtype=float,
    )

    for index, outcome in enumerate(OUTCOMES):

        if outcome not in model_classes:
            raise ValueError(
                f"{slug} model is missing class {outcome}."
            )

        original_index = model_classes.index(outcome)

        ordered_probabilities[:, index] = (
            probabilities[:, original_index]
        )

    # Build prediction output.
    predictions = fixtures[
        [
            column
            for column in [
                "match_date",
                "kickoff_time",
                "home_team",
                "away_team",
            ]
            if column in fixtures.columns
        ]
    ].copy()

    predictions["league"] = slug

    predictions["home_probability"] = (
        ordered_probabilities[:, 0]
    )

    predictions["draw_probability"] = (
        ordered_probabilities[:, 1]
    )

    predictions["away_probability"] = (
        ordered_probabilities[:, 2]
    )

    predictions["predicted_outcome"] = np.array(
        OUTCOMES
    )[np.argmax(ordered_probabilities, axis=1)]

    predictions["prediction_confidence"] = (
        np.max(ordered_probabilities, axis=1)
    )

    # Add training information.
    training_df = pd.read_csv(training_path)

    training_df["match_date"] = pd.to_datetime(
        training_df["match_date"],
        errors="coerce",
    )

    training_end = (
        training_df["match_date"].max()
    )

    predictions["model_training_end"] = (
        training_end.strftime("%Y-%m-%d")
        if pd.notna(training_end)
        else None
    )

    predictions["historical_matches_used"] = (
        len(training_df)
    )

    # Format dates.
    predictions["match_date"] = pd.to_datetime(
        predictions["match_date"],
        errors="coerce",
    ).dt.strftime("%Y-%m-%d")

    # Round probability values for readability.
    probability_columns = [
        "home_probability",
        "draw_probability",
        "away_probability",
        "prediction_confidence",
    ]

    predictions[probability_columns] = (
        predictions[probability_columns].round(4)
    )

    # Save individual league predictions.
    output_dir = league_dir / "predictions"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = (
        output_dir / "upcoming_predictions_2627.csv"
    )

    predictions.to_csv(
        output_path,
        index=False,
    )

    print(f"Upcoming fixtures: {len(predictions)}")
    print(f"Model features: {len(feature_columns)}")
    print(f"Training matches: {len(training_df)}")

    print("\nPREDICTIONS")

    display_columns = [
        "match_date",
        "home_team",
        "away_team",
        "home_probability",
        "draw_probability",
        "away_probability",
        "predicted_outcome",
    ]

    print(
        predictions[display_columns].to_string(
            index=False
        )
    )

    print(f"\nSaved: {output_path}")

    return predictions


def main():
    all_predictions = []

    for league in LEAGUES:
        try:
            predictions = predict_league(league)

            all_predictions.append(predictions)

        except Exception as error:
            print(f"\nERROR in {league.upper()}: {error}")

    if not all_predictions:
        raise SystemExit(
            "No league predictions were generated."
        )

    # Combine all league predictions.
    combined = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    combined["match_date"] = pd.to_datetime(
        combined["match_date"],
        errors="coerce",
    )

    combined = combined.sort_values(
        ["match_date", "league", "home_team"]
    ).reset_index(drop=True)

    combined["match_date"] = (
        combined["match_date"].dt.strftime("%Y-%m-%d")
    )

    # Save combined predictions.
    output_dir = ROOT / "data" / "predictions"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = (
        output_dir / "multi_league_predictions_2627.csv"
    )

    combined.to_csv(
        output_path,
        index=False,
    )

    print("\n" + "=" * 75)
    print("MULTI-LEAGUE PREDICTION SUMMARY")
    print("=" * 75)

    print(
        combined.groupby("league").size().to_string()
    )

    print(f"\nTotal predicted fixtures: {len(combined)}")
    print(f"Saved combined predictions: {output_path}")

    if len(all_predictions) != len(LEAGUES):
        print(
            "\nWARNING: Some leagues failed. "
            "Check the errors above."
        )
    else:
        print("\nALL FOUR LEAGUES PROCESSED SUCCESSFULLY.")


if __name__ == "__main__":
    main()