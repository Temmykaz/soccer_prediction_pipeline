import pandas as pd
import pytest

from soccer_pipeline.data_ingestion.football_data import (
    build_historical_dataset, load_season_csv,
)


def make_csv(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,FTR\n"
        "E0,15/08/2010,Team A,Team B,2,1,H\n"
        "E0,16/08/2010,Team C,Team D,0,0,D\n",
        encoding="utf-8",
    )


def test_load_season_standardises_columns(tmp_path):
    path = tmp_path / "1011" / "E0.csv"
    make_csv(path)
    frame = load_season_csv(path)
    assert len(frame) == 2
    assert frame.loc[0, "home_team"] == "Team A"
    assert frame.loc[0, "full_time_home_goals"] == 2
    assert frame.loc[0, "season_code"] == "1011"
    assert pd.api.types.is_datetime64_any_dtype(frame["match_date"])


def test_build_dataset_reports_duplicates(tmp_path):
    raw = tmp_path / "raw"
    make_csv(raw / "1011" / "E0.csv")
    make_csv(raw / "1112" / "E0.csv")
    frame, report = build_historical_dataset(raw)
    assert len(frame) == 4
    assert report["files_loaded"] == 2
    assert report["duplicate_fixture_rows"] == 4
    assert report["invalid_or_missing_score_rows"] == 0


def test_missing_required_columns_raise_error(tmp_path):
    path = tmp_path / "1011" / "E0.csv"
    path.parent.mkdir(parents=True)
    path.write_text("Date,HomeTeam,AwayTeam\n15/08/2010,A,B\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required"):
        load_season_csv(path)
