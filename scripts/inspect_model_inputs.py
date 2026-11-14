from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

model_path = ROOT / "models/calibrated_market_hybrid_random_forest.joblib"
old_path = ROOT / "data/processed/epl_features.csv"
new_path = ROOT / "data/processed/epl_features_with_2627_validation.csv"

bundle = joblib.load(model_path)

old = pd.read_csv(old_path, nrows=5)
new = pd.read_csv(new_path, nrows=5)

print("=" * 60)
print("EXISTING MODEL INPUTS")
print("=" * 60)

for i, column in enumerate(bundle["feature_columns"], 1):
    print(f"{i:02d}. {column}")

print("\n" + "=" * 60)
print("OLD DATASET: MODEL INPUT AVAILABILITY")
print("=" * 60)

for column in bundle["feature_columns"]:
    print(f"{column}: {column in old.columns}")

print("\n" + "=" * 60)
print("NEW DATASET: MODEL INPUT AVAILABILITY")
print("=" * 60)

for column in bundle["feature_columns"]:
    print(f"{column}: {column in new.columns}")

print("\n" + "=" * 60)
print("AVAILABLE TRAINING SCRIPTS")
print("=" * 60)

scripts = ROOT / "scripts"

for file in sorted(scripts.glob("*.py")):
    print(file.name)

print("\nInspection completed.")