"""
Milestone 2: Five-League Goal Model Backtesting, Comparison and Calibration.

This module is deliberately isolated from the live prediction pipeline.
It reads the existing chronological train/validation/test CSVs and writes
only to data/goal_prediction/milestone2_reports/.

Protocol:
- Fit candidate models on the existing training split only.
- Use validation data for model selection and probability temperature scaling.
- Evaluate the selected and competing models once on the untouched test split.
- Never loads, modifies, or overwrites the project's deployed model binaries.
"""
from __future__ import annotations

import json
import math
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import poisson
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "goal_prediction"
OUTPUT_DIR = DATA_DIR / "milestone2_reports"
LEAGUES = ["epl", "laliga", "bundesliga", "serie_a", "ligue_1"]
HOME_TARGET = "full_time_home_goals"
AWAY_TARGET = "full_time_away_goals"
MAX_GOALS = 10
RANDOM_STATE = 42
MODEL_NAMES = ["poisson_regression", "random_forest", "dixon_coles"]


def safe_float(value):
    value = float(value)
    return value if math.isfinite(value) else None


def load_league(league):
    folder = DATA_DIR / league
    paths = {name: folder / f"goal_{name}.csv"
             for name in ("train", "validation", "test")}
    meta_path = folder / "metadata.json"
    for path in [*paths.values(), meta_path]:
        if not path.exists():
            raise FileNotFoundError(f"Required input is missing: {path}")
    frames = {name: pd.read_csv(path) for name, path in paths.items()}
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    features = metadata.get("features", [])
    if not features:
        raise ValueError(f"{league}: metadata feature list is empty.")
    required = set(features + [HOME_TARGET, AWAY_TARGET, "match_date",
                                "home_team", "away_team"])
    for split, frame in frames.items():
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"{league}/{split}: missing columns {missing}")
        frame["match_date"] = pd.to_datetime(frame["match_date"], errors="coerce")
        if frame["match_date"].isna().any():
            raise ValueError(f"{league}/{split}: invalid match dates.")
        if frame[[HOME_TARGET, AWAY_TARGET]].isna().any().any():
            raise ValueError(f"{league}/{split}: missing target values.")
        if (frame[[HOME_TARGET, AWAY_TARGET]] < 0).any().any():
            raise ValueError(f"{league}/{split}: negative goal values.")
        frame.sort_values("match_date", inplace=True)
        frame.reset_index(drop=True, inplace=True)
    # Enforce chronological separation rather than silently accepting overlap.
    max_train = frames["train"]["match_date"].max()
    min_val = frames["validation"]["match_date"].min()
    max_val = frames["validation"]["match_date"].max()
    min_test = frames["test"]["match_date"].min()
    if not (max_train < min_val and max_val < min_test):
        raise ValueError(
            f"{league}: splits are not strictly chronological "
            f"(train max={max_train}, validation={min_val}..{max_val}, "
            f"test min={min_test})."
        )
    return frames, metadata


def prepare_xy(train, frame, feature_cols):
    x_train = train[feature_cols].copy()
    x_frame = frame[feature_cols].copy()
    numeric = [c for c in feature_cols if pd.api.types.is_numeric_dtype(x_train[c])]
    categorical = [c for c in feature_cols if c not in numeric]
    for c in numeric:
        x_train[c] = pd.to_numeric(x_train[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
        x_frame[c] = pd.to_numeric(x_frame[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    for c in categorical:
        x_train[c] = x_train[c].fillna("UNKNOWN").astype(str)
        x_frame[c] = x_frame[c].fillna("UNKNOWN").astype(str)
    return x_train, x_frame, numeric, categorical


def make_preprocessor(numeric, categorical):
    transformers = []
    if numeric:
        transformers.append(("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric))
    if categorical:
        transformers.append(("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical))
    return ColumnTransformer(transformers, remainder="drop")


def fit_feature_models(train, metadata):
    feature_cols = metadata["features"]
    x_train, _, numeric, categorical = prepare_xy(train, train, feature_cols)
    fitted = {}
    for model_name in ("poisson_regression", "random_forest"):
        fitted[model_name] = {}
        for side, target in (("home", HOME_TARGET), ("away", AWAY_TARGET)):
            if model_name == "poisson_regression":
                estimator = PoissonRegressor(alpha=0.5, max_iter=1000)
            else:
                estimator = RandomForestRegressor(
                    n_estimators=120, max_depth=15, min_samples_leaf=5,
                    max_features=0.8, n_jobs=1, random_state=RANDOM_STATE,
                )
            pipe = Pipeline([
                ("preprocessor", make_preprocessor(numeric, categorical)),
                ("model", estimator),
            ])
            pipe.fit(x_train, train[target].astype(float))
            fitted[model_name][side] = pipe
    return fitted


def predict_feature_models(models, train, frame, metadata):
    x_train, x_frame, _, _ = prepare_xy(train, frame, metadata["features"])
    predictions = {}
    for name, pair in models.items():
        h = np.clip(pair["home"].predict(x_frame), 0.03, 8.0)
        a = np.clip(pair["away"].predict(x_frame), 0.03, 8.0)
        predictions[name] = (h, a)
    return predictions


class DixonColes:
    """Regularized attack/defence Dixon-Coles model fitted on train results."""
    def __init__(self, ridge=0.015):
        self.ridge = ridge

    @staticmethod
    def tau(x, y, lam, mu, rho):
        if x == 0 and y == 0:
            return 1.0 - (lam * mu * rho)
        if x == 0 and y == 1:
            return 1.0 + (lam * rho)
        if x == 1 and y == 0:
            return 1.0 + (mu * rho)
        if x == 1 and y == 1:
            return 1.0 - rho
        return 1.0

    def fit(self, frame):
        teams = sorted(set(frame.home_team.astype(str)) | set(frame.away_team.astype(str)))
        self.team_index = {team: i for i, team in enumerate(teams)}
        n = len(teams)
        hi = frame.home_team.astype(str).map(self.team_index).to_numpy()
        ai = frame.away_team.astype(str).map(self.team_index).to_numpy()
        hg = frame[HOME_TARGET].to_numpy(dtype=int)
        ag = frame[AWAY_TARGET].to_numpy(dtype=int)
        # Parameterization: attack[0:n], defence[0:n], log home advantage,
        # log baseline, rho. Sum-to-zero constraints are applied by penalty.
        initial = np.r_[np.zeros(2*n), np.log(1.25), np.log(1.30), -0.05]
        from scipy.special import gammaln
        def objective_and_gradient(p):
            attack = p[:n]
            defence = p[n:2*n]
            log_home_adv = np.clip(p[2*n], -2, 2)
            log_base = np.clip(p[2*n+1], -2, 2)
            home_adv = np.exp(log_home_adv)
            base = np.exp(log_base)
            rho = p[2*n+2]
            eta_h = log_base + log_home_adv + attack[hi] - defence[ai]
            eta_a = log_base + attack[ai] - defence[hi]
            lam = np.clip(np.exp(np.clip(eta_h, -5, 2.1)), 0.03, 8)
            mu = np.clip(np.exp(np.clip(eta_a, -5, 2.1)), 0.03, 8)
            tau = np.ones(len(hg), dtype=float)
            dlogtau_lam = np.zeros(len(hg), dtype=float)
            dlogtau_mu = np.zeros(len(hg), dtype=float)
            dlogtau_rho = np.zeros(len(hg), dtype=float)
            m00 = (hg == 0) & (ag == 0)
            m01 = (hg == 0) & (ag == 1)
            m10 = (hg == 1) & (ag == 0)
            m11 = (hg == 1) & (ag == 1)
            tau[m00] = 1 - lam[m00] * mu[m00] * rho
            tau[m01] = 1 + lam[m01] * rho
            tau[m10] = 1 + mu[m10] * rho
            tau[m11] = 1 - rho
            if (tau <= 1e-8).any() or not np.isfinite(tau).all():
                return 1e12, np.zeros_like(p)
            dlogtau_lam[m00] = -lam[m00] * mu[m00] * rho / tau[m00]
            dlogtau_mu[m00] = -lam[m00] * mu[m00] * rho / tau[m00]
            dlogtau_rho[m00] = -lam[m00] * mu[m00] / tau[m00]
            dlogtau_lam[m01] = lam[m01] * rho / tau[m01]
            dlogtau_rho[m01] = lam[m01] / tau[m01]
            dlogtau_mu[m10] = mu[m10] * rho / tau[m10]
            dlogtau_rho[m10] = mu[m10] / tau[m10]
            dlogtau_rho[m11] = -1.0 / tau[m11]
            logp = (hg * np.log(lam) - lam - gammaln(hg + 1)
                    + ag * np.log(mu) - mu - gammaln(ag + 1) + np.log(tau))
            penalty = self.ridge * (np.sum(attack**2) + np.sum(defence**2))
            mean_a, mean_d = np.mean(attack), np.mean(defence)
            penalty += 2.0 * (mean_a**2 + mean_d**2)
            loss = float(-np.sum(logp) + penalty)

            # Derivatives of the negative log likelihood with respect to log rates.
            gh = lam - hg - dlogtau_lam
            ga = mu - ag - dlogtau_mu
            grad = np.zeros_like(p)
            grad[:n] = np.bincount(hi, weights=gh, minlength=n) + np.bincount(ai, weights=ga, minlength=n)
            grad[n:2*n] = -np.bincount(ai, weights=gh, minlength=n) - np.bincount(hi, weights=ga, minlength=n)
            grad[:n] += 2 * self.ridge * attack + 4 * mean_a / n
            grad[n:2*n] += 2 * self.ridge * defence + 4 * mean_d / n
            grad[2*n] = np.sum(gh)
            grad[2*n+1] = np.sum(gh + ga)
            grad[2*n+2] = -np.sum(dlogtau_rho)
            return loss, grad
        bounds = [( -2.5, 2.5)] * (2*n) + [(-1.0, 1.0), (-1.0, 1.0), (-0.20, 0.20)]
        result = minimize(objective_and_gradient, initial, method="L-BFGS-B", jac=True, bounds=bounds,
                          options={"maxiter": 500, "ftol": 1e-9})
        if not result.success and not np.isfinite(result.fun):
            raise RuntimeError(f"Dixon-Coles optimization failed: {result.message}")
        p = result.x
        self.attack = p[:n]
        self.defence = p[n:2*n]
        self.home_adv = float(np.exp(p[2*n]))
        self.base = float(np.exp(p[2*n+1]))
        self.rho = float(p[2*n+2])
        self.optimization_success = bool(result.success)
        self.optimization_message = str(result.message)
        return self

    def predict(self, frame):
        default_attack = float(np.mean(self.attack))
        default_defence = float(np.mean(self.defence))
        hteams = frame.home_team.astype(str)
        ateams = frame.away_team.astype(str)
        ha = np.array([self.attack[self.team_index[t]] if t in self.team_index else default_attack for t in hteams])
        hd = np.array([self.defence[self.team_index[t]] if t in self.team_index else default_defence for t in hteams])
        aa = np.array([self.attack[self.team_index[t]] if t in self.team_index else default_attack for t in ateams])
        ad = np.array([self.defence[self.team_index[t]] if t in self.team_index else default_defence for t in ateams])
        home = np.clip(self.base * self.home_adv * np.exp(np.clip(ha - ad, -3, 3)), 0.03, 8)
        away = np.clip(self.base * np.exp(np.clip(aa - hd, -3, 3)), 0.03, 8)
        return home, away


def score_matrix(lam, mu, rho=0.0):
    scores = np.arange(MAX_GOALS + 1)
    hp = poisson.pmf(scores, lam)
    ap = poisson.pmf(scores, mu)
    mat = np.outer(hp, ap)
    if rho:
        mat[0, 0] *= DixonColes.tau(0, 0, lam, mu, rho)
        mat[0, 1] *= DixonColes.tau(0, 1, lam, mu, rho)
        mat[1, 0] *= DixonColes.tau(1, 0, lam, mu, rho)
        mat[1, 1] *= DixonColes.tau(1, 1, lam, mu, rho)
    mat = np.maximum(mat, 0)
    total = mat.sum()
    if total <= 0 or not np.isfinite(total):
        mat = np.zeros((MAX_GOALS+1, MAX_GOALS+1))
        mat[0, 0] = 1.0
    else:
        mat /= total
    return mat


def outcome_probs(h, a, rho=0.0):
    result = np.zeros((len(h), 3), dtype=float)
    for i, (lh, la) in enumerate(zip(h, a)):
        m = score_matrix(float(lh), float(la), rho)
        result[i] = [np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()]
        # np.tril counts rows >= cols (home score >= away): reverse H/A order.
        result[i] = [np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()]
    return np.clip(result, 1e-12, 1.0)


def fit_temperature(probs, y):
    # Scalar temperature on log probabilities; optimize validation log loss.
    logits = np.log(np.clip(probs, 1e-12, 1.0))
    def loss(temp):
        z = logits / temp
        z -= z.max(axis=1, keepdims=True)
        q = np.exp(z)
        q /= q.sum(axis=1, keepdims=True)
        return float(-np.mean(np.log(np.clip(q[np.arange(len(y)), y], 1e-12, 1))))
    opt = minimize_scalar(loss, bounds=(0.5, 3.0), method="bounded")
    return float(opt.x)


def apply_temperature(probs, temp):
    z = np.log(np.clip(probs, 1e-12, 1.0)) / temp
    z -= z.max(axis=1, keepdims=True)
    q = np.exp(z)
    return q / q.sum(axis=1, keepdims=True)


def evaluate_goals(frame, h, a):
    ah = frame[HOME_TARGET].to_numpy(dtype=float)
    aa = frame[AWAY_TARGET].to_numpy(dtype=float)
    mae_h = mean_absolute_error(ah, h)
    mae_a = mean_absolute_error(aa, a)
    rmse_h = mean_squared_error(ah, h) ** 0.5
    rmse_a = mean_squared_error(aa, a) ** 0.5
    # Mean Poisson deviance, using non-negative predictions.
    def dev(y, pred):
        pred = np.clip(pred, 1e-9, None)
        term = np.where(y == 0, pred, y * np.log(np.maximum(y, 1e-9) / pred) - y + pred)
        return float(2 * np.mean(term))
    return {
        "home_goals_mae": float(mae_h), "away_goals_mae": float(mae_a),
        "combined_goals_mae": float((mae_h + mae_a) / 2),
        "home_goals_rmse": float(rmse_h), "away_goals_rmse": float(rmse_a),
        "combined_goals_rmse": float((rmse_h + rmse_a) / 2),
        "home_poisson_deviance": dev(ah, h), "away_poisson_deviance": dev(aa, a),
        "matches": int(len(frame)),
    }


def evaluate_probabilities(frame, h, a, rho, temperature=None):
    y = np.where(frame[HOME_TARGET].to_numpy() > frame[AWAY_TARGET].to_numpy(), 0,
        np.where(frame[HOME_TARGET].to_numpy() == frame[AWAY_TARGET].to_numpy(), 1, 2))
    p = outcome_probs(h, a, rho)
    if temperature is not None:
        p = apply_temperature(p, temperature)
    logloss = -np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)))
    onehot = np.eye(3)[y]
    brier = np.mean(np.sum((p - onehot)**2, axis=1))
    accuracy = np.mean(np.argmax(p, axis=1) == y)
    confidence = p.max(axis=1)
    correct = (np.argmax(p, axis=1) == y).astype(float)
    ece = 0.0
    bins = []
    edges = np.linspace(0, 1, 11)
    for lo, hi_edge in zip(edges[:-1], edges[1:]):
        mask = (confidence >= lo) & ((confidence < hi_edge) if hi_edge < 1 else (confidence <= hi_edge))
        if mask.any():
            avg_conf = float(confidence[mask].mean())
            avg_acc = float(correct[mask].mean())
            ece += mask.mean() * abs(avg_conf - avg_acc)
            bins.append({"lower": float(lo), "upper": float(hi_edge),
                         "count": int(mask.sum()), "mean_confidence": avg_conf,
                         "accuracy": avg_acc})
    # Joint scoreline log loss and exact score accuracy.
    losses, exact = [], 0
    for i, (lh, la) in enumerate(zip(h, a)):
        mat = score_matrix(float(lh), float(la), rho)
        gh, ga = int(frame.iloc[i][HOME_TARGET]), int(frame.iloc[i][AWAY_TARGET])
        prob = mat[gh, ga] if gh <= MAX_GOALS and ga <= MAX_GOALS else 1e-12
        losses.append(-np.log(max(float(prob), 1e-12)))
        if np.unravel_index(np.argmax(mat), mat.shape) == (gh, ga):
            exact += 1
    return {
        "outcome_log_loss": float(logloss), "outcome_brier_score": float(brier),
        "outcome_accuracy": float(accuracy), "expected_calibration_error": float(ece),
        "scoreline_log_loss": float(np.mean(losses)),
        "exact_score_accuracy": float(exact / len(frame)),
        "calibration_bins": bins,
    }, p, y


def run_league(league):
    print(f"\n{'='*72}\nMILESTONE 2 BACKTEST: {league.upper()}\n{'='*72}")
    frames, metadata = load_league(league)
    train, validation, test = frames["train"], frames["validation"], frames["test"]
    print(f"Matches: train={len(train):,}, validation={len(validation):,}, test={len(test):,}")
    feature_models = fit_feature_models(train, metadata)
    val_predictions = predict_feature_models(feature_models, train, validation, metadata)
    test_predictions = predict_feature_models(feature_models, train, test, metadata)
    dc = DixonColes().fit(train)
    val_predictions["dixon_coles"] = dc.predict(validation)
    test_predictions["dixon_coles"] = dc.predict(test)
    rho_by_model = {"poisson_regression": 0.0, "random_forest": 0.0, "dixon_coles": dc.rho}

    validation_rows = []
    temperatures = {}
    for name in MODEL_NAMES:
        vh, va = val_predictions[name]
        goals = evaluate_goals(validation, vh, va)
        probs = outcome_probs(vh, va, rho_by_model[name])
        y_val = np.where(validation[HOME_TARGET].to_numpy() > validation[AWAY_TARGET].to_numpy(), 0,
                  np.where(validation[HOME_TARGET].to_numpy() == validation[AWAY_TARGET].to_numpy(), 1, 2))
        temp = fit_temperature(probs, y_val)
        temperatures[name] = temp
        prob_metrics, _, _ = evaluate_probabilities(validation, vh, va, rho_by_model[name])
        validation_rows.append({"league": league, "model": name, **goals,
                                "validation_outcome_log_loss": prob_metrics["outcome_log_loss"],
                                "validation_scoreline_log_loss": prob_metrics["scoreline_log_loss"],
                                "validation_temperature": temp})
    val_df = pd.DataFrame(validation_rows)
    # Validation-only selection. Combined goals MAE primary; H/D/A log loss tie-break.
    val_df.sort_values(["combined_goals_mae", "validation_outcome_log_loss"],
                       ascending=[True, True], inplace=True)
    selected = str(val_df.iloc[0]["model"])
    print(f"Validation-selected model: {selected}")

    test_rows, prediction_frames, calibration_payload = [], [], {}
    for name in MODEL_NAMES:
        th, ta = test_predictions[name]
        goal_metrics = evaluate_goals(test, th, ta)
        raw_metrics, raw_p, y_test = evaluate_probabilities(test, th, ta, rho_by_model[name])
        cal_metrics, cal_p, _ = evaluate_probabilities(
            test, th, ta, rho_by_model[name], temperatures[name])
        row = {"league": league, "model": name, "validation_selected": name == selected,
               **goal_metrics,
               "test_outcome_log_loss": raw_metrics["outcome_log_loss"],
               "test_outcome_brier_score": raw_metrics["outcome_brier_score"],
               "test_outcome_accuracy": raw_metrics["outcome_accuracy"],
               "test_scoreline_log_loss": raw_metrics["scoreline_log_loss"],
               "test_exact_score_accuracy": raw_metrics["exact_score_accuracy"],
               "test_calibrated_outcome_log_loss": cal_metrics["outcome_log_loss"],
               "test_calibrated_brier_score": cal_metrics["outcome_brier_score"],
               "test_calibrated_accuracy": cal_metrics["outcome_accuracy"],
               "test_calibrated_ece": cal_metrics["expected_calibration_error"],
               "validation_temperature": temperatures[name],
               "dixon_coles_rho": dc.rho if name == "dixon_coles" else 0.0}
        test_rows.append(row)
        if name == selected:
            calibration_payload = {
                "selected_model": selected,
                "validation_temperature": temperatures[name],
                "test_raw_calibration_bins": raw_metrics["calibration_bins"],
                "test_calibrated_calibration_bins": cal_metrics["calibration_bins"],
            }
        out = test[["match_date", "home_team", "away_team", HOME_TARGET, AWAY_TARGET]].copy()
        out["model"] = name
        out["predicted_home_goals"] = th
        out["predicted_away_goals"] = ta
        out["home_win_probability"] = raw_p[:, 0]
        out["draw_probability"] = raw_p[:, 1]
        out["away_win_probability"] = raw_p[:, 2]
        out["calibrated_home_win_probability"] = cal_p[:, 0]
        out["calibrated_draw_probability"] = cal_p[:, 1]
        out["calibrated_away_win_probability"] = cal_p[:, 2]
        prediction_frames.append(out)

    test_df = pd.DataFrame(test_rows).sort_values(
        ["combined_goals_mae", "test_outcome_log_loss"])
    league_dir = OUTPUT_DIR / league
    league_dir.mkdir(parents=True, exist_ok=True)
    val_df.to_csv(league_dir / "validation_model_comparison.csv", index=False)
    test_df.to_csv(league_dir / "test_model_comparison.csv", index=False)
    pd.concat(prediction_frames, ignore_index=True).to_csv(
        league_dir / "test_match_predictions.csv", index=False)
    (league_dir / "calibration_report.json").write_text(
        json.dumps(calibration_payload, indent=2), encoding="utf-8")
    report = {
        "league": league, "train_matches": len(train),
        "validation_matches": len(validation), "test_matches": len(test),
        "train_date_range": [str(train.match_date.min().date()), str(train.match_date.max().date())],
        "validation_date_range": [str(validation.match_date.min().date()), str(validation.match_date.max().date())],
        "test_date_range": [str(test.match_date.min().date()), str(test.match_date.max().date())],
        "selected_model_by_validation": selected,
        "dixon_coles": {"rho": dc.rho, "home_advantage_multiplier": dc.home_adv,
                        "baseline_goals": dc.base, "optimizer_success": dc.optimization_success,
                        "optimizer_message": dc.optimization_message},
        "validation_comparison": val_df.to_dict(orient="records"),
        "test_comparison": test_df.to_dict(orient="records"),
        "calibration": calibration_payload,
        "protocol": "Fit on train; select and temperature-calibrate on validation; evaluate on untouched test.",
    }
    (league_dir / "league_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(test_df[["model", "combined_goals_mae", "test_outcome_log_loss",
                   "test_scoreline_log_loss", "test_calibrated_outcome_log_loss"]].to_string(index=False))
    return report, test_rows


def write_html(summary):
    rows = []
    for r in summary:
        for m in r["test_comparison"]:
            rows.append(f"<tr><td>{r['league']}</td><td>{m['model']}</td>"
                        f"<td>{m['combined_goals_mae']:.4f}</td>"
                        f"<td>{m['combined_goals_rmse']:.4f}</td>"
                        f"<td>{m['test_outcome_log_loss']:.4f}</td>"
                        f"<td>{m['test_calibrated_outcome_log_loss']:.4f}</td>"
                        f"<td>{m['test_scoreline_log_loss']:.4f}</td>"
                        f"<td>{'YES' if m['validation_selected'] else ''}</td></tr>")
    html = """<!doctype html><html><head><meta charset="utf-8">
<title>Five-League Goal Model Validation</title>
<style>body{font:15px Arial;margin:32px;color:#222}table{border-collapse:collapse;width:100%}
th,td{border:1px solid #ddd;padding:8px;text-align:left}th{background:#eee}
.note{max-width:1000px;line-height:1.5}</style></head><body>
<h1>Five-League Goal Model Validation & Calibration</h1>
<p class="note">Chronological out-of-sample protocol: models are fitted on training splits;
validation splits are used for model selection and probability temperature scaling;
test splits are held out for final evaluation. The selected model is not retrained on
validation before test, preserving a clean untouched test evaluation.</p>
<table><thead><tr><th>League</th><th>Model</th><th>Goals MAE</th><th>Goals RMSE</th>
<th>H/D/A log loss</th><th>Calibrated H/D/A log loss</th><th>Scoreline log loss</th>
<th>Selected on validation</th></tr></thead><tbody>""" + "".join(rows) + """</tbody></table>
<p>Lower MAE, RMSE, log loss and Brier scores are better. Higher outcome accuracy and exact-score accuracy are better.
The calibrated figures use a scalar temperature learned on validation only.</p></body></html>"""
    (OUTPUT_DIR / "milestone2_summary.html").write_text(html, encoding="utf-8")


def main():
    print("="*72)
    print("FIVE-LEAGUE GOAL MODEL VALIDATION, BACKTESTING & CALIBRATION")
    print("="*72)
    print("Existing deployed models and prediction outputs will NOT be modified.")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    all_reports, all_rows = [], []
    errors = []
    for league in LEAGUES:
        try:
            report, rows = run_league(league)
            all_reports.append(report)
            all_rows.extend(rows)
        except Exception as exc:
            errors.append({"league": league, "error": str(exc),
                           "traceback": traceback.format_exc()})
            print(f"ERROR in {league}: {exc}", file=sys.stderr)
            traceback.print_exc()
    if not all_reports:
        raise RuntimeError("No league completed successfully. See console traceback.")
    pd.DataFrame(all_rows).to_csv(OUTPUT_DIR / "all_leagues_test_comparison.csv", index=False)
    selections = pd.DataFrame([
        {"league": r["league"], "selected_model": r["selected_model_by_validation"],
         "train_matches": r["train_matches"], "validation_matches": r["validation_matches"],
         "test_matches": r["test_matches"]}
        for r in all_reports
    ])
    selections.to_csv(OUTPUT_DIR / "league_model_selection.csv", index=False)
    (OUTPUT_DIR / "milestone2_summary.json").write_text(
        json.dumps({"completed_leagues": [r["league"] for r in all_reports],
                    "failed_leagues": errors, "selection": selections.to_dict(orient="records")},
                   indent=2), encoding="utf-8")
    write_html(all_reports)
    if errors:
        print(f"\nCompleted {len(all_reports)}/{len(LEAGUES)} leagues. Errors: {len(errors)}")
        raise SystemExit(2)
    print("\nMILESTONE 2 COMPLETED SUCCESSFULLY.")
    print(f"Reports saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
