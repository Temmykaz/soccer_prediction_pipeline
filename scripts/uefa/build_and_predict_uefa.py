"""
UEFA European Competitions (Champions League, Europa League, Conference League)
Cross-League Feature Builder, Model Trainer, and Prediction Generator.
"""

from __future__ import annotations

from collections import deque
from io import BytesIO
from pathlib import Path
from urllib.request import Request, urlopen
import unicodedata
import re

import numpy as np
import pandas as pd
from scipy.stats import poisson
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[2]
BASE_OM = "https://raw.githubusercontent.com/oladeeayo/open-matchday/master/data"

UEFA_COMPETITIONS = {
    "champions_league": {
        "name": "Champions League",
        "folder": "UEFA_1_champions-league",
    },
    "europa_league": {
        "name": "Europa League",
        "folder": "UEFA_1_europa-league",
    },
    "conference_league": {
        "name": "Conference League",
        "folder": "UEFA_1_conference-league",
    },
}

DOMESTIC_LEAGUES = [
    "laliga", "bundesliga", "serie_a", "ligue_1",
    "championship", "eredivisie", "primeira_liga",
    "pro_league", "super_lig", "scottish_premiership",
]

WINDOW = 5
INITIAL_ELO = 1500.0
ELO_K = 20.0
HOME_ADVANTAGE = 60.0
MAX_GOALS = 6

FEATURE_COLS = [
    "home_elo", "away_elo", "elo_diff", "elo_home_prob",
    "home_pts_l5", "home_gf_l5", "home_ga_l5", "home_gd_l5",
    "away_pts_l5", "away_gf_l5", "away_ga_l5", "away_gd_l5",
    "home_home_gf_l5", "home_home_ga_l5",
    "away_away_gf_l5", "away_away_ga_l5",
    "diff_pts_l5", "diff_gd_l5",
]


def _canon(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
    s = s.lower().strip()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    tokens = [t for t in s.split() if t not in {"fc", "cf", "sc", "sk", "ac", "as", "rc", "rcd", "sv", "vfb", "vfl", "tsg", "ogc", "afc", "bk", "fk", "nk", "gnk", "paok"}]
    return " ".join(tokens) if tokens else s


CANON_OVERRIDES = {
    "bayern munchen": "bayern munich",
    "fc bayern munchen": "bayern munich",
    "paris saint germain": "paris sg",
    "psg": "paris sg",
    "internazionale": "inter",
    "inter milan": "inter",
    "atletico de madrid": "ath madrid",
    "atletico madrid": "ath madrid",
    "athletic club": "ath bilbao",
    "manchester united": "man united",
    "manchester city": "man city",
    "newcastle united": "newcastle",
    "nottingham forest": "nott m forest",
    "tottenham hotspur": "tottenham",
    "sporting cp": "sp lisbon",
    "sc braga": "sp braga",
    "sl benfica": "benfica",
    "fc porto": "porto",
    "psv": "psv eindhoven",
    "az": "az alkmaar",
    "borussia dortmund": "dortmund",
    "bayer 04 leverkusen": "leverkusen",
    "bayer leverkusen": "leverkusen",
    "eintracht frankfurt": "ein frankfurt",
    "stade brestois 29": "brest",
    "olympique lyonnais": "lyon",
    "olympique de marseille": "marseille",
    "losc lille": "lille",
    "heart of midlothian": "hearts",
}


def download_csv(url: str) -> pd.DataFrame:
    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(req, timeout=20) as resp:
        return pd.read_csv(BytesIO(resp.read()))


def load_all_domestic_history() -> pd.DataFrame:
    frames = []
    epl_path = ROOT / "data" / "processed" / "epl_historical_matches_with_2627_validation.csv"
    if epl_path.exists():
        epl = pd.read_csv(epl_path)
        cols = ["match_date", "home_team", "away_team", "full_time_home_goals", "full_time_away_goals", "full_time_result"]
        if set(cols).issubset(epl.columns):
            df = epl[cols].copy()
            df["comp"] = "epl"
            frames.append(df)

    for lg in DOMESTIC_LEAGUES:
        p = ROOT / "data" / "leagues" / lg / "processed" / "combined_results.csv"
        if p.exists():
            df = pd.read_csv(p)
            cols = ["match_date", "home_team", "away_team", "full_time_home_goals", "full_time_away_goals", "full_time_result"]
            if set(cols).issubset(df.columns):
                sub = df[cols].copy()
                sub["comp"] = lg
                frames.append(sub)

    all_df = pd.concat(frames, ignore_index=True)
    all_df["match_date"] = pd.to_datetime(all_df["match_date"], errors="coerce")
    all_df = all_df.dropna(subset=["match_date", "home_team", "away_team", "full_time_home_goals", "full_time_away_goals"])
    return all_df.sort_values("match_date").reset_index(drop=True)


def _club_key(name: str) -> str:
    c = _canon(name)
    return CANON_OVERRIDES.get(c, c)


def _new_state():
    return {
        "overall": deque(maxlen=WINDOW),
        "home": deque(maxlen=WINDOW),
        "away": deque(maxlen=WINDOW),
        "elo": INITIAL_ELO,
    }


def _summarize(hist):
    if not hist:
        return 0.0, 1.2, 1.2
    pts = float(sum(x[0] for x in hist))
    gf = float(np.mean([x[1] for x in hist]))
    ga = float(np.mean([x[2] for x in hist]))
    return pts, gf, ga


def _extract_features(hk: str, ak: str, states: dict) -> dict:
    hs = states.setdefault(hk, _new_state())
    as_ = states.setdefault(ak, _new_state())

    h_pts, h_gf, h_ga = _summarize(hs["overall"])
    a_pts, a_gf, a_ga = _summarize(as_["overall"])
    _, hh_gf, hh_ga = _summarize(hs["home"])
    _, aa_gf, aa_ga = _summarize(as_["away"])

    h_elo = hs["elo"]
    a_elo = as_["elo"]
    elo_diff = h_elo - a_elo
    elo_prob = 1.0 / (1.0 + 10.0 ** (-((elo_diff + HOME_ADVANTAGE) / 400.0)))

    return {
        "home_elo": h_elo,
        "away_elo": a_elo,
        "elo_diff": elo_diff,
        "elo_home_prob": elo_prob,
        "home_pts_l5": h_pts,
        "home_gf_l5": h_gf,
        "home_ga_l5": h_ga,
        "home_gd_l5": h_gf - h_ga,
        "away_pts_l5": a_pts,
        "away_gf_l5": a_gf,
        "away_ga_l5": a_ga,
        "away_gd_l5": a_gf - a_ga,
        "home_home_gf_l5": hh_gf,
        "home_home_ga_l5": hh_ga,
        "away_away_gf_l5": aa_gf,
        "away_away_ga_l5": aa_ga,
        "diff_pts_l5": h_pts - a_pts,
        "diff_gd_l5": (h_gf - h_ga) - (a_gf - a_ga),
    }


def _update_states(hk: str, ak: str, hg: int, ag: int, states: dict) -> None:
    hs = states.setdefault(hk, _new_state())
    as_ = states.setdefault(ak, _new_state())

    if hg > ag:
        hp, ap, actual_h = 3, 0, 1.0
    elif hg < ag:
        hp, ap, actual_h = 0, 3, 0.0
    else:
        hp, ap, actual_h = 1, 1, 0.5

    hs["overall"].append((hp, hg, ag))
    hs["home"].append((hp, hg, ag))
    as_["overall"].append((ap, ag, hg))
    as_["away"].append((ap, ag, hg))

    exp_h = 1.0 / (1.0 + 10.0 ** (-((hs["elo"] - as_["elo"] + HOME_ADVANTAGE) / 400.0)))
    hs["elo"] += ELO_K * (actual_h - exp_h)
    as_["elo"] += ELO_K * ((1.0 - actual_h) - (1.0 - exp_h))


def main() -> None:
    print("=" * 65)
    print("UEFA COMPETITIONS CROSS-LEAGUE PIPELINE (UCL / UEL / UECL)")
    print("=" * 65)

    # 1. Load domestic history + UEFA 26/27 results
    dom_df = load_all_domestic_history()
    uefa_results_frames = []
    uefa_fixtures = {}

    for slug, info in UEFA_COMPETITIONS.items():
        folder = info["folder"]
        res_df = download_csv(f"{BASE_OM}/{folder}/results_2627.csv")
        fix_df = download_csv(f"{BASE_OM}/{folder}/fixtures_2627.csv")

        res_norm = pd.DataFrame({
            "match_date": pd.to_datetime(res_df["date"], errors="coerce"),
            "home_team": res_df["home"].astype(str).str.strip(),
            "away_team": res_df["away"].astype(str).str.strip(),
            "full_time_home_goals": pd.to_numeric(res_df["ft_home"], errors="coerce"),
            "full_time_away_goals": pd.to_numeric(res_df["ft_away"], errors="coerce"),
            "full_time_result": res_df["ft_result"].astype(str).str.strip().str.upper(),
            "comp": slug,
        }).dropna()
        uefa_results_frames.append(res_norm)

        fix_norm = pd.DataFrame({
            "match_date": pd.to_datetime(fix_df["date"], errors="coerce"),
            "home_team": fix_df["home"].astype(str).str.strip(),
            "away_team": fix_df["away"].astype(str).str.strip(),
        }).dropna()
        uefa_fixtures[slug] = fix_norm
        print(f"{info['name']}: {len(res_norm)} results, {len(fix_norm)} upcoming fixtures")

    all_history = pd.concat([dom_df] + uefa_results_frames, ignore_index=True)
    all_history = all_history.sort_values("match_date").reset_index(drop=True)

    # 2. Walk chronologically to build club states & training rows (last 6 seasons for fast, modern fit)
    states = {}
    rows = []
    cutoff = pd.Timestamp("2020-08-01")

    for _, r in all_history.iterrows():
        hk = _club_key(r["home_team"])
        ak = _club_key(r["away_team"])
        hg = int(r["full_time_home_goals"])
        ag = int(r["full_time_away_goals"])
        res = str(r["full_time_result"]).strip().upper()

        if r["match_date"] >= cutoff:
            feat = _extract_features(hk, ak, states)
            feat["hg"] = hg
            feat["ag"] = ag
            feat["res"] = res
            rows.append(feat)

        _update_states(hk, ak, hg, ag, states)

    train_df = pd.DataFrame(rows)
    X_train = train_df[FEATURE_COLS]
    print(f"\nCross-league training dataset: {len(train_df):,} matches")

    # 3. Train unified Poisson xG models + Random Forest 1X2 classifier
    home_poisson = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("reg", PoissonRegressor(alpha=0.5, max_iter=1000)),
    ])
    away_poisson = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("reg", PoissonRegressor(alpha=0.5, max_iter=1000)),
    ])
    clf_1x2 = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("rf", RandomForestClassifier(n_estimators=250, max_depth=12, min_samples_leaf=10, n_jobs=-1, random_state=42)),
    ])

    home_poisson.fit(X_train, train_df["hg"])
    away_poisson.fit(X_train, train_df["ag"])
    clf_1x2.fit(X_train, train_df["res"])
    print("Trained Cross-League UEFA Poisson xG & 1X2 models successfully.")

    # 4. Predict upcoming UEFA fixtures
    uefa_goal_frames = []
    uefa_score_frames = []
    uefa_1x2_frames = []
    classes = list(clf_1x2.named_steps["rf"].classes_)

    for slug, info in UEFA_COMPETITIONS.items():
        fix = uefa_fixtures[slug].sort_values("match_date").reset_index(drop=True)
        if fix.empty:
            continue

        feats = pd.DataFrame([_extract_features(_club_key(r["home_team"]), _club_key(r["away_team"]), states) for _, r in fix.iterrows()])
        pred_hg = np.clip(home_poisson.predict(feats[FEATURE_COLS]), 0.15, 5.5)
        pred_ag = np.clip(away_poisson.predict(feats[FEATURE_COLS]), 0.15, 5.5)
        probs_1x2 = clf_1x2.predict_proba(feats[FEATURE_COLS])

        h_idx, d_idx, a_idx = classes.index("H"), classes.index("D"), classes.index("A")
        goal_rows = []
        outcome_rows = []

        for i, r in fix.iterrows():
            lam_h = float(pred_hg[i])
            lam_a = float(pred_ag[i])

            # Scoreline matrix 0..MAX_GOALS
            scores = []
            ph_sum, pd_sum, pa_sum = 0.0, 0.0, 0.0
            for hg_i in range(MAX_GOALS + 1):
                p_hg = poisson.pmf(hg_i, lam_h)
                for ag_i in range(MAX_GOALS + 1):
                    p = float(p_hg * poisson.pmf(ag_i, lam_a))
                    scores.append((hg_i, ag_i, p))
                    if hg_i > ag_i:
                        ph_sum += p
                    elif hg_i == ag_i:
                        pd_sum += p
                    else:
                        pa_sum += p

            tot_p = ph_sum + pd_sum + pa_sum
            ph_norm, pd_norm, pa_norm = ph_sum / tot_p, pd_sum / tot_p, pa_sum / tot_p
            scores.sort(key=lambda x: x[2], reverse=True)

            for hg_i, ag_i, p in scores:
                uefa_score_frames.append({
                    "league": slug,
                    "league_name": info["name"],
                    "match_date": r["match_date"].strftime("%Y-%m-%d"),
                    "home_team": r["home_team"],
                    "away_team": r["away_team"],
                    "home_goals": hg_i,
                    "away_goals": ag_i,
                    "score": f"{hg_i}-{ag_i}",
                    "probability": p / tot_p,
                })

            goal_rows.append({
                "league": slug,
                "league_name": info["name"],
                "match_date": r["match_date"].strftime("%Y-%m-%d"),
                "home_team": r["home_team"],
                "away_team": r["away_team"],
                "goal_model": "cross_league_poisson",
                "expected_home_goals": lam_h,
                "expected_away_goals": lam_a,
                "home_probability": ph_norm,
                "draw_probability": pd_norm,
                "away_probability": pa_norm,
                "most_likely_score": f"{scores[0][0]}-{scores[0][1]}",
                "most_likely_score_probability": scores[0][2] / tot_p,
                "second_most_likely_score": f"{scores[1][0]}-{scores[1][1]}",
                "second_score_probability": scores[1][2] / tot_p,
                "third_most_likely_score": f"{scores[2][0]}-{scores[2][1]}",
                "third_score_probability": scores[2][2] / tot_p,
            })

            p_h = float(probs_1x2[i, h_idx])
            p_d = float(probs_1x2[i, d_idx])
            p_a = float(probs_1x2[i, a_idx])
            best_lbl = ["H", "D", "A"][int(np.argmax([p_h, p_d, p_a]))]
            outcome_rows.append({
                "match_date": r["match_date"].strftime("%Y-%m-%d"),
                "home_team": r["home_team"],
                "away_team": r["away_team"],
                "home_probability": p_h,
                "draw_probability": p_d,
                "away_probability": p_a,
                "predicted_outcome": best_lbl,
                "prediction_confidence": max(p_h, p_d, p_a),
                "league": slug,
            })

        out_1x2_path = ROOT / "data" / "leagues" / slug / "predictions" / "upcoming_predictions_2627.csv"
        out_1x2_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(outcome_rows).to_csv(out_1x2_path, index=False)

        uefa_goal_frames.extend(goal_rows)
        uefa_1x2_frames.extend(outcome_rows)

    # 5. Merge UEFA predictions into combined goal & 1X2 prediction files
    goal_pred_path = ROOT / "data" / "goal_prediction" / "predictions" / "five_league_goal_predictions_2627.csv"
    if goal_pred_path.exists():
        base_gp = pd.read_csv(goal_pred_path)
        base_gp = base_gp[~base_gp["league"].isin(UEFA_COMPETITIONS.keys())]
        merged_gp = pd.concat([base_gp, pd.DataFrame(uefa_goal_frames)], ignore_index=True)
        merged_gp.to_csv(goal_pred_path, index=False)
        print(f"Updated {goal_pred_path.name}: {len(merged_gp)} total rows (incl. {len(uefa_goal_frames)} UEFA)")

    score_pred_path = ROOT / "data" / "goal_prediction" / "predictions" / "five_league_scoreline_probabilities_2627.csv"
    if score_pred_path.exists():
        base_sp = pd.read_csv(score_pred_path)
        base_sp = base_sp[~base_sp["league"].isin(UEFA_COMPETITIONS.keys())]
        merged_sp = pd.concat([base_sp, pd.DataFrame(uefa_score_frames)], ignore_index=True)
        merged_sp.to_csv(score_pred_path, index=False)
        print(f"Updated {score_pred_path.name}: {len(merged_sp)} total rows")

    ml_pred_path = ROOT / "data" / "predictions" / "multi_league_predictions_2627.csv"
    if ml_pred_path.exists():
        base_ml = pd.read_csv(ml_pred_path)
        base_ml = base_ml[~base_ml["league"].isin(UEFA_COMPETITIONS.keys())]
        merged_ml = pd.concat([base_ml, pd.DataFrame(uefa_1x2_frames)], ignore_index=True)
        merged_ml.to_csv(ml_pred_path, index=False)
        print(f"Updated {ml_pred_path.name}: {len(merged_ml)} total rows (incl. {len(uefa_1x2_frames)} UEFA)")


if __name__ == "__main__":
    main()
