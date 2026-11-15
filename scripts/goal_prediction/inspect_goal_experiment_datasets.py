from pathlib import Path
import pandas as pd
import json

ROOT = Path("data/goal_prediction")

print("=" * 90)
print("EXISTING GOAL MODEL DATASET INVENTORY")
print("=" * 90)

for league_dir in sorted(ROOT.iterdir()):
    if not league_dir.is_dir():
        continue

    print(f"\n{'=' * 75}")
    print("LEAGUE:", league_dir.name)

    for split in ["goal_train.csv", "goal_validation.csv", "goal_test.csv"]:
        path = league_dir / split

        if not path.exists():
            continue

        df = pd.read_csv(path)

        print(f"\n{split}")
        print("Rows:", len(df))
        print("Columns:", len(df.columns))
        print("First 25 columns:", df.columns.tolist()[:25])

        date_cols = [
            c for c in df.columns
            if "date" in c.lower()
        ]

        for col in date_cols:
            dates = pd.to_datetime(df[col], errors="coerce")
            if dates.notna().any():
                print(
                    f"{col}:",
                    dates.min(),
                    "to",
                    dates.max()
                )

        print("Possible target columns:", [
            c for c in df.columns
            if any(x in c.lower() for x in [
                "goal", "score", "target"
            ])
        ])

    metadata_files = list(league_dir.glob("*metadata*.json"))

    for metadata_file in metadata_files:
        print("\nMETADATA:", metadata_file.name)

        try:
            with open(metadata_file, "r", encoding="utf-8") as f:
                metadata = json.load(f)

            print(json.dumps(metadata, indent=2)[:4000])
        except Exception as exc:
            print("Could not read metadata:", exc)

print("\nINVENTORY COMPLETE")
