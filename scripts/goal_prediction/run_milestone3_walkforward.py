"""Milestone 3: season-by-season walk-forward goal-model validation.

Uses the project's chronological goal_train/validation/test CSVs, reassembled
by match date into historical seasons. For each fold, the previous season is
validation and the following season is test. All model fitting is restricted
to matches before the relevant period. Calibration is fitted on the earlier
part of validation and selected on its later part, then refitted on all
validation predictions before being applied to the future test season.

This script writes only to data/goal_prediction/milestone3_reports/ and never
loads, overwrites, or deploys the live model binaries.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "goal_prediction"
OUTPUT_DIR = DATA_DIR / "milestone3_reports"
LEAGUES = ["epl", "laliga", "bundesliga", "serie_a", "ligue_1"]
TEST_SEASONS = [2023, 2024, 2025]
MIN_TRAIN_MATCHES = 2500
MIN_VALIDATION_MATCHES = 200
MODEL_NAMES = ["poisson_regression", "random_forest", "dixon_coles"]


def load_support():
    support_path = Path(__file__).with_name("milestone3_support.py")
    spec = importlib.util.spec_from_file_location("milestone3_support", support_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load model support module: {support_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


S = load_support()


def safe(value):
    value = float(value)
    return value if math.isfinite(value) else None


def load_all_seasons(league):
    folder = DATA_DIR / league
    frames = []
    for split in ("train", "validation", "test"):
        path = folder / f"goal_{split}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing dataset: {path}")
        frame = pd.read_csv(path)
        frame["_source_split"] = split
        frames.append(frame)
    metadata_path = folder / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing metadata: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    data = pd.concat(frames, ignore_index=True)
    required = set(metadata["features"] + [
        "match_date", "home_team", "away_team",
        S.HOME_TARGET, S.AWAY_TARGET,
    ])
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"{league}: missing required columns: {missing}")
    data["match_date"] = pd.to_datetime(data["match_date"], errors="coerce")
    if data["match_date"].isna().any():
        raise ValueError(f"{league}: invalid match_date values.")
    if data[[S.HOME_TARGET, S.AWAY_TARGET]].isna().any().any():
        raise ValueError(f"{league}: missing actual goal values.")
    data = data.sort_values(["match_date", "home_team", "away_team"]).reset_index(drop=True)
    # The three source splits should be disjoint. Fail instead of silently
    # inflating historical evaluation with duplicate fixtures.
    key = ["match_date", "home_team", "away_team"]
    duplicated = data.duplicated(key, keep=False)
    if duplicated.any():
        examples = data.loc[duplicated, key].head(5).to_dict("records")
        raise ValueError(f"{league}: duplicate fixtures across split files: {examples}")
    dates = data["match_date"]
    data["_season"] = dates.dt.year - (dates.dt.month < 8).astype(int)
    return data, metadata


def split_for_fold(data, test_season):
    validation_season = test_season - 1
    train = data[data["_season"] < validation_season].copy()
    validation = data[data["_season"] == validation_season].copy()
    test = data[data["_season"] == test_season].copy()
    for frame in (train, validation, test):
        frame.sort_values("match_date", inplace=True)
        frame.reset_index(drop=True, inplace=True)
    if len(train) < MIN_TRAIN_MATCHES:
        raise ValueError(f"Insufficient pre-validation history: {len(train)} matches")
    if len(validation) < MIN_VALIDATION_MATCHES:
        raise ValueError(f"Validation season {validation_season} has only {len(validation)} matches")
    if len(test) < MIN_VALIDATION_MATCHES:
        raise ValueError(f"Test season {test_season} has only {len(test)} matches")
    if not (train.match_date.max() < validation.match_date.min()
            and validation.match_date.max() < test.match_date.min()):
        raise ValueError("Chronological fold boundaries overlap or are out of order")
    return train, validation, test


def fit_candidates(train, metadata):
    fitted = S.fit_feature_models(train, metadata)
    dc = S.DixonColes().fit(train)
    fitted["dixon_coles"] = dc
    return fitted


def predict_candidates(models, train, frame, metadata):
    result = S.predict_feature_models(
        {name: models[name] for name in ("poisson_regression", "random_forest")},
        train, frame, metadata,
    )
    result["dixon_coles"] = models["dixon_coles"].predict(frame)
    return result


def outcome_labels(frame):
    h = frame[S.HOME_TARGET].to_numpy(dtype=float)
    a = frame[S.AWAY_TARGET].to_numpy(dtype=float)
    return np.where(h > a, 0, np.where(h == a, 1, 2)).astype(int)


def probabilities_for(h, a, rho):
    return S.outcome_probs(np.asarray(h), np.asarray(a), rho)


def multiclass_logloss(y, p):
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0))))


def brier(y, p):
    return float(np.mean(np.sum((p - np.eye(3)[y]) ** 2, axis=1)))


def fit_temp(p, y):
    return S.fit_temperature(p, y)


def fit_logistic(p, y):
    if len(np.unique(y)) < 3:
        return None
    model = LogisticRegression(C=1.0, max_iter=2000, random_state=42)
    model.fit(np.log(np.clip(p, 1e-8, 1.0)), y)
    return model


def apply_logistic(model, p):
    raw = model.predict_proba(np.log(np.clip(p, 1e-8, 1.0)))
    aligned = np.zeros((len(p), 3), dtype=float)
    for source_col, cls in enumerate(model.classes_):
        aligned[:, int(cls)] = raw[:, source_col]
    return aligned / aligned.sum(axis=1, keepdims=True)


def goal_metrics(frame, h, a):
    actual_h = frame[S.HOME_TARGET].to_numpy(dtype=float)
    actual_a = frame[S.AWAY_TARGET].to_numpy(dtype=float)
    mae_h = mean_absolute_error(actual_h, h)
    mae_a = mean_absolute_error(actual_a, a)
    rmse_h = mean_squared_error(actual_h, h) ** 0.5
    rmse_a = mean_squared_error(actual_a, a) ** 0.5
    return {
        "matches": int(len(frame)),
        "home_goals_mae": float(mae_h),
        "away_goals_mae": float(mae_a),
        "combined_goals_mae": float((mae_h + mae_a) / 2),
        "home_goals_rmse": float(rmse_h),
        "away_goals_rmse": float(rmse_a),
        "combined_goals_rmse": float((rmse_h + rmse_a) / 2),
    }


def probability_metrics(frame, h, a, rho):
    y = outcome_labels(frame)
    p = probabilities_for(h, a, rho)
    return {
        "outcome_log_loss": multiclass_logloss(y, p),
        "outcome_brier_score": brier(y, p),
        "outcome_accuracy": float(np.mean(np.argmax(p, axis=1) == y)),
        "mean_home_probability": float(p[:, 0].mean()),
        "mean_draw_probability": float(p[:, 1].mean()),
        "mean_away_probability": float(p[:, 2].mean()),
    }, p, y


def choose_calibration(p_cal, y_cal, p_select, y_select):
    candidates = [{"method": "none", "validation_log_loss": multiclass_logloss(y_select, p_select)}]
    temp = fit_temp(p_cal, y_cal)
    candidates.append({
        "method": "temperature", "temperature": temp,
        "validation_log_loss": multiclass_logloss(y_select, S.apply_temperature(p_select, temp)),
    })
    logistic = fit_logistic(p_cal, y_cal)
    if logistic is not None:
        p_log = apply_logistic(logistic, p_select)
        candidates.append({"method": "logistic", "validation_log_loss": multiclass_logloss(y_select, p_log)})
    chosen = min(candidates, key=lambda x: x["validation_log_loss"])
    return chosen, candidates


def apply_calibration(method, p_cal, y_cal, p_target, chosen_method):
    if chosen_method == "none":
        return p_target, {"method": "none"}
    if chosen_method == "temperature":
        temperature = fit_temp(p_cal, y_cal)
        return S.apply_temperature(p_target, temperature), {
            "method": "temperature", "temperature": float(temperature),
        }
    logistic = fit_logistic(p_cal, y_cal)
    if logistic is None:
        return p_target, {"method": "none", "fallback_reason": "calibration data lacked all three outcomes"}
    return apply_logistic(logistic, p_target), {"method": "logistic"}


def run_fold(league, data, metadata, test_season):
    train, validation, test = split_for_fold(data, test_season)
    # Split validation chronologically: early block fits calibrators; later
    # block chooses model/calibration method. No test outcomes enter selection.
    cut = max(1, int(len(validation) * 0.60))
    val_cal = validation.iloc[:cut].copy()
    val_select = validation.iloc[cut:].copy()
    if len(val_cal) < 75 or len(val_select) < 75:
        raise ValueError("Validation season too small for two-stage calibration selection")

    pre_val_models = fit_candidates(train, metadata)
    val_predictions = predict_candidates(pre_val_models, train, validation, metadata)
    cal_predictions = predict_candidates(pre_val_models, train, val_cal, metadata)
    select_predictions = predict_candidates(pre_val_models, train, val_select, metadata)

    validation_rows = []
    for name in MODEL_NAMES:
        vh, va = val_predictions[name]
        rho = float(pre_val_models[name].rho) if name == "dixon_coles" else 0.0
        gm = goal_metrics(val_select, select_predictions[name][0], select_predictions[name][1])
        pm, p_select, y_select = probability_metrics(val_select, *select_predictions[name], rho)
        validation_rows.append({"league": league, "test_season": test_season,
                                "validation_season": test_season - 1, "model": name,
                                **gm, **pm})
    validation_table = pd.DataFrame(validation_rows).sort_values(
        ["combined_goals_mae", "outcome_log_loss"], ascending=[True, True]
    )
    selected_model = str(validation_table.iloc[0]["model"])

    selected_rho = float(pre_val_models[selected_model].rho) if selected_model == "dixon_coles" else 0.0
    p_cal = probabilities_for(*cal_predictions[selected_model], selected_rho)
    p_select = probabilities_for(*select_predictions[selected_model], selected_rho)
    y_cal = outcome_labels(val_cal)
    y_select = outcome_labels(val_select)
    calibration_choice, calibration_candidates = choose_calibration(
        p_cal, y_cal, p_select, y_select
    )

    # Refit each candidate on all information available before the test season.
    pre_test = pd.concat([train, validation], ignore_index=True).sort_values("match_date")
    test_models = fit_candidates(pre_test, metadata)
    test_predictions = predict_candidates(test_models, pre_test, test, metadata)
    test_rows = []
    for name in MODEL_NAMES:
        h, a = test_predictions[name]
        rho = float(test_models[name].rho) if name == "dixon_coles" else 0.0
        gm = goal_metrics(test, h, a)
        pm, _, _ = probability_metrics(test, h, a, rho)
        test_rows.append({"league": league, "test_season": test_season,
                          "model": name, "validation_selected": name == selected_model,
                          **gm, **pm})

    selected_h, selected_a = test_predictions[selected_model]
    final_rho = float(test_models[selected_model].rho) if selected_model == "dixon_coles" else 0.0
    p_test = probabilities_for(selected_h, selected_a, final_rho)
    # Fit the selected calibrator on the complete validation prediction series,
    # then apply it once to the future test season.
    p_val_full = probabilities_for(*val_predictions[selected_model], selected_rho)
    final_calibrated, calibration_fit = apply_calibration(
        calibration_choice["method"], p_val_full, outcome_labels(validation),
        p_test, calibration_choice["method"],
    )
    y_test = outcome_labels(test)
    original_ll = multiclass_logloss(y_test, p_test)
    calibrated_ll = multiclass_logloss(y_test, final_calibrated)
    calibration_fit.update({
        "validation_selection_candidates": calibration_candidates,
        "validation_selected_method": calibration_choice["method"],
        "validation_selected_log_loss": calibration_choice["validation_log_loss"],
        "test_original_log_loss": original_ll,
        "test_calibrated_log_loss": calibrated_ll,
        "test_original_brier": brier(y_test, p_test),
        "test_calibrated_brier": brier(y_test, final_calibrated),
        "test_calibration_improved_log_loss": bool(calibrated_ll < original_ll),
    })
    test_rows.append({"league": league, "test_season": test_season,
                      "model": f"{selected_model}_calibrated", "validation_selected": True,
                      "matches": int(len(test)), "outcome_log_loss": calibrated_ll,
                      "outcome_brier_score": brier(y_test, final_calibrated),
                      "outcome_accuracy": float(np.mean(np.argmax(final_calibrated, axis=1) == y_test)),
                      "combined_goals_mae": goal_metrics(test, selected_h, selected_a)["combined_goals_mae"],
                      "combined_goals_rmse": goal_metrics(test, selected_h, selected_a)["combined_goals_rmse"]})

    return validation_rows, test_rows, {
        "league": league, "test_season": test_season,
        "validation_season": test_season - 1,
        "train_matches": int(len(train)), "validation_matches": int(len(validation)),
        "validation_calibration_fit_matches": int(len(val_cal)),
        "validation_selection_matches": int(len(val_select)),
        "test_matches": int(len(test)),
        "train_end": str(train.match_date.max().date()),
        "validation_start": str(validation.match_date.min().date()),
        "validation_end": str(validation.match_date.max().date()),
        "test_start": str(test.match_date.min().date()),
        "test_end": str(test.match_date.max().date()),
        "selected_model": selected_model,
        "calibration": calibration_fit,
    }


def run_league(league):
    print(f"\n{'='*72}\nMILESTONE 3 WALK-FORWARD: {league.upper()}\n{'='*72}")
    data, metadata = load_all_seasons(league)
    val_rows, test_rows, fold_reports = [], [], []
    for season in TEST_SEASONS:
        print(f"  Fold: validation {season-1}/{str(season)[-2:]} -> test season {season}/{str(season+1)[-2:]}")
        vr, tr, report = run_fold(league, data, metadata, season)
        val_rows.extend(vr); test_rows.extend(tr); fold_reports.append(report)
        selected = report["selected_model"]
        print(f"    selected={selected}; test matches={report['test_matches']}; "
              f"calibration={report['calibration']['method']}; "
              f"original LL={report['calibration']['test_original_log_loss']:.4f}; "
              f"calibrated LL={report['calibration']['test_calibrated_log_loss']:.4f}")
    league_dir = OUTPUT_DIR / league
    league_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(val_rows).to_csv(league_dir / "walkforward_validation_metrics.csv", index=False)
    pd.DataFrame(test_rows).to_csv(league_dir / "walkforward_test_metrics.csv", index=False)
    (league_dir / "walkforward_fold_report.json").write_text(
        json.dumps(fold_reports, indent=2), encoding="utf-8"
    )
    return val_rows, test_rows, fold_reports


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    all_val, all_test, summary_rows, errors = [], [], [], []
    for league in LEAGUES:
        try:
            val, test, folds = run_league(league)
            all_val.extend(val); all_test.extend(test)
            for fold in folds:
                summary_rows.append({
                    "league": league, "test_season": fold["test_season"],
                    "selected_model": fold["selected_model"],
                    "test_matches": fold["test_matches"],
                    "calibration_method": fold["calibration"]["method"],
                    "original_log_loss": fold["calibration"]["test_original_log_loss"],
                    "calibrated_log_loss": fold["calibration"]["test_calibrated_log_loss"],
                    "calibration_improved": fold["calibration"]["test_calibration_improved_log_loss"],
                })
        except Exception as exc:
            errors.append({"league": league, "error": str(exc), "traceback": traceback.format_exc()})
            print(f"ERROR {league}: {exc}")
    if all_val:
        pd.DataFrame(all_val).to_csv(OUTPUT_DIR / "all_leagues_walkforward_validation.csv", index=False)
    if all_test:
        pd.DataFrame(all_test).to_csv(OUTPUT_DIR / "all_leagues_walkforward_test.csv", index=False)
    if summary_rows:
        readiness = pd.DataFrame(summary_rows)
        readiness.to_csv(OUTPUT_DIR / "walkforward_production_readiness.csv", index=False)
        # Summarize model selection consistency and untouched test performance
        # across seasons; these aggregates are descriptive, not a new selection
        # step and do not feed back into any fold.
        test_frame = pd.DataFrame(all_test)
        raw_candidates = test_frame[test_frame["model"].isin(MODEL_NAMES)].copy()
        if not raw_candidates.empty:
            stability = raw_candidates.groupby(["league", "model"], as_index=False).agg(
                folds_tested=("test_season", "nunique"),
                mean_test_goals_mae=("combined_goals_mae", "mean"),
                std_test_goals_mae=("combined_goals_mae", "std"),
                mean_test_outcome_log_loss=("outcome_log_loss", "mean"),
                std_test_outcome_log_loss=("outcome_log_loss", "std"),
                mean_test_brier=("outcome_brier_score", "mean"),
            )
            selected_counts = readiness.groupby(["league", "selected_model"]).size().rename("validation_selection_count").reset_index().rename(columns={"selected_model": "model"})
            stability = stability.merge(selected_counts, on=["league", "model"], how="left")
            stability["validation_selection_count"] = stability["validation_selection_count"].fillna(0).astype(int)
            stability.to_csv(OUTPUT_DIR / "walkforward_model_stability.csv", index=False)
        readiness.to_csv(OUTPUT_DIR / "walkforward_production_readiness.csv", index=False)
    summary = {
        "milestone": 3,
        "method": "expanding-window season walk-forward; prior season validation; next season test",
        "test_seasons": TEST_SEASONS,
        "leagues_completed": sorted(set(r["league"] for r in summary_rows)),
        "folds_completed": len(summary_rows),
        "folds_expected": len(LEAGUES) * len(TEST_SEASONS),
        "errors": errors,
        "production_deployment_performed": False,
        "existing_models_modified": False,
        "existing_predictions_modified": False,
    }
    (OUTPUT_DIR / "milestone3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_html(summary, summary_rows)
    print("\nMILESTONE 3 FINISHED.")
    print(f"Completed folds: {summary['folds_completed']}/{summary['folds_expected']}")
    print(f"Reports: {OUTPUT_DIR}")
    if errors:
        print("Some league folds failed; inspect milestone3_summary.json.")
        return 1
    return 0


def write_html(summary, rows):
    df = pd.DataFrame(rows)
    table = df.to_html(index=False, border=0, float_format=lambda x: f"{x:.4f}") if not df.empty else "<p>No completed folds.</p>"
    html = f"""<!doctype html><html><head><meta charset='utf-8'><title>Milestone 3 Walk-Forward Report</title>
<style>body{{font:15px Segoe UI,Arial;margin:32px;color:#202124}}table{{border-collapse:collapse;width:100%}}th,td{{padding:8px;border-bottom:1px solid #ddd;text-align:left}}th{{background:#f2f4f7}}.note{{padding:12px;background:#f7f7f7}}</style></head><body>
<h1>Five-League Goal Model — Milestone 3</h1><p class='note'>Expanding-window season walk-forward validation. Model selection and calibration decisions use validation data only. Test-season outcomes are reported for audit and are not used to choose the model for that fold.</p>
<p>Completed folds: {summary['folds_completed']} / {summary['folds_expected']}</p><p>Deployment performed: No. Existing production models and predictions were not modified.</p>
<h2>Fold summary</h2>{table}</body></html>"""
    (OUTPUT_DIR / "milestone3_summary.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
