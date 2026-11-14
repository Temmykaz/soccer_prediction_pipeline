# Milestone 2: Football-Data.co.uk ingestion

This milestone reads EPL (`E0`) CSV files that you download and save locally.
It does not scrape the site or make network requests. Raw files are never
modified.

## Download and folder layout

Use the Premier League section at https://www.football-data.co.uk/englandm.php.
Download the E0 CSV for each season you want to use, subject to the source's
current availability and terms.

Save files like this:

```text
data/raw/football_data/1011/E0.csv
data/raw/football_data/1112/E0.csv
data/raw/football_data/1213/E0.csv
```

Use the four-digit season code for each folder. Keep the original CSV filename.

## Install and run

Add `pandas>=2.2,<4.0` as a new line in `requirements.txt` if it is not
already listed, then run from the project root with `.venv` active:

```powershell
pip install -r requirements.txt
pip install -e .
python scripts/ingest_football_data.py
```

Outputs:

- `data/processed/epl_historical_matches.csv`
- `data/processed/epl_data_quality_report.json`

## Data handling

- Missing values stay missing; they are not replaced with zero.
- Duplicate fixtures are reported, not automatically deleted.
- Optional columns vary by season and remain null when unavailable.
- Historical odds are source snapshots, not necessarily closing odds.
- Later feature engineering must exclude post-match statistics from
  pre-match predictions to prevent data leakage.

This milestone performs ingestion and quality reporting only; it does not
train a model or produce predictions.
