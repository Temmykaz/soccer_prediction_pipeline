"""Run local Football-Data.co.uk EPL CSV ingestion."""

from pathlib import Path
import json
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from soccer_pipeline.data_ingestion.football_data import save_historical_dataset


def main() -> int:
    raw = PROJECT_ROOT / "data" / "raw" / "football_data"
    processed = PROJECT_ROOT / "data" / "processed"

    try:
        report = save_historical_dataset(raw, processed)
    except Exception as exc:
        print(f"Ingestion failed: {exc}")
        return 1

    print("Ingestion completed.")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())