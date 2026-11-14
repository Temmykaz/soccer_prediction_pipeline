from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

OLD_FILE = ROOT / "data/processed/epl_features.csv"
NEW_FILE = ROOT / "data/processed/epl_features_with_2627_validation.csv"
MODEL_FILE = ROOT / "models/calibrated_market_hybrid_random_forest.joblib"

old = pd.read_csv(OLD_FILE)
new = pd.read_csv(NEW_FILE)

keys = ["match_date", "home_team", "away_team"]

for df in [old, new]:
    df["match_date"] = pd.to_datetime(
        df["match_date"], errors="coerce"
    ).dt.strftime("%Y-%m-%d")

print("=" * 65)
print("FEATURE VALIDATION")
print("=" * 65)

print("Original feature rows:", len(old))
print("New feature rows:", len(new))

print("\nDuplicate historical keys:")
print("Original:", old.duplicated(keys).sum())
print("New:", new.iloc[:len(old)].duplicated(keys).sum())

# Identify engineered features.
feature_columns = [
    c for c in new.columns
    if "last5_" in c
    or c in [
        "home_team_elo",
        "away_team_elo",
        "elo_difference",
    ]
]

# Compare the historical portion using match identifiers.
historical_new = new[new["season_code"].astype(str) != "2627"].copy()

comparison = old[keys + feature_columns].merge(
    historical_new[keys + feature_columns],
    on=keys,
    how="inner",
    suffixes=("_old", "_new"),
    validate="one_to_one",
)

print("\nHistorical matches successfully matched:", len(comparison))

if len(comparison) != len(old):
    print("WARNING: Historical match count differs after matching.")

print("\nFEATURE-BY-FEATURE COMPARISON")

for col in feature_columns:
    old_col = col + "_old"
    new_col = col + "_new"

    if old_col not in comparison.columns:
        continue

    old_values = pd.to_numeric(comparison[old_col], errors="coerce")
    new_values = pd.to_numeric(comparison[new_col], errors="coerce")

    same = (
        old_values.eq(new_values)
        | (old_values.isna() & new_values.isna())
    )

    differences = (~same).sum()

    if differences:
        numeric_diff = (old_values - new_values).abs()
        max_diff = numeric_diff.max()
    else:
        max_diff = 0

    print(
        f"{col}: differences={differences}, "
        f"max_difference={max_diff}"
    )

print("\n" + "=" * 65)
print("MODEL FEATURE COMPATIBILITY")
print("=" * 65)

bundle = joblib.load(MODEL_FILE)
model_features = bundle["feature_columns"]

missing_columns = [
    c for c in model_features
    if c not in new.columns
]

print("Model expects:", len(model_features), "features")
print("Missing model columns:", missing_columns)

if not missing_columns:
    print("All expected model columns exist.")

print("\nMissing values in model features:")

for col in model_features:
    missing = new[col].isna().sum()

    if missing:
        print(f"{col}: {missing} missing values")

print("\n" + "=" * 65)
print("2026/27 FEATURE CHECK")
print("=" * 65)

current = new[new["season_code"].astype(str) == "2627"]

print("2026/27 rows:", len(current))

for col in feature_columns:
    print(
        f"{col}: "
        f"{current[col].notna().sum()} populated values"
    )

print("\nValidation inspection completed.")