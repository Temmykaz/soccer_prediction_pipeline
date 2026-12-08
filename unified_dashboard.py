"""
Unified Soccer Prediction & Analytics Hub (Flagship Edition)
A centralized sports intelligence portal uniting match outcome forecasting (H/D/A),
bivariate goal expectations (xG), exact scoreline probability matrices,
and walk-forward model backtesting.
"""

from pathlib import Path
import json
import subprocess
import sys
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from dashboard_ui_theme import (
    CUSTOM_CSS,
    LEAGUE_CONFIG,
    clean_html,
    get_league_badge_html,
    render_prob_bar,
    render_form_badges,
    get_plotly_dark_layout,
    merge_actual_results,
    render_actual_result_badge,
    load_test_predictions_all_leagues,
    sync_live_actual_results,
    auto_sync_actual_results_if_stale,
    render_sync_sidebar_widget,
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Soccer Intelligence Portal | 2026/27",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

ROOT = Path(__file__).resolve().parent

# Automatically sync latest completed match results when stale (> 30 min)
if "auto_synced_once" not in st.session_state:
    _sync_info = auto_sync_actual_results_if_stale(ROOT, max_age_minutes=30)
    if _sync_info and _sync_info.get("added_rows", 0) > 0:
        st.cache_data.clear()
    st.session_state["auto_synced_once"] = True

# Goal Analytics Paths
GOAL_PRED_FILE = ROOT / "data" / "goal_prediction" / "predictions" / "five_league_goal_predictions_2627.csv"
SCORELINES_FILE = ROOT / "data" / "goal_prediction" / "predictions" / "five_league_scoreline_probabilities_2627.csv"
HISTORY_FILE = ROOT / "data" / "goal_prediction" / "history" / "actual_results.csv"
M2_TEST_FILE = ROOT / "models" / "goal_prediction" / "test_evaluation" / "five_league_test_comparison.csv"
M3_TEST_FILE = ROOT / "data" / "goal_prediction" / "milestone3_reports" / "all_leagues_walkforward_test.csv"

# 1X2 Outcome Paths
PREDICTIONS_DIR = ROOT / "data" / "predictions"
UPDATER_SCRIPT = ROOT / "scripts" / "auto_update_pipeline.py"
STATUS_FILE = PREDICTIONS_DIR / "update_status.json"

LEAGUE_FILES = {
    "Champions League": ROOT / "data/leagues/champions_league/predictions/upcoming_predictions_2627.csv",
    "Europa League": ROOT / "data/leagues/europa_league/predictions/upcoming_predictions_2627.csv",
    "Conference League": ROOT / "data/leagues/conference_league/predictions/upcoming_predictions_2627.csv",
    "Premier League": PREDICTIONS_DIR / "upcoming_predictions_2627.csv",
    "La Liga": ROOT / "data/leagues/laliga/predictions/upcoming_predictions_2627.csv",
    "Bundesliga": ROOT / "data/leagues/bundesliga/predictions/upcoming_predictions_2627.csv",
    "Serie A": ROOT / "data/leagues/serie_a/predictions/upcoming_predictions_2627.csv",
    "Ligue 1": ROOT / "data/leagues/ligue_1/predictions/upcoming_predictions_2627.csv",
    "EFL Championship": ROOT / "data/leagues/championship/predictions/upcoming_predictions_2627.csv",
    "Eredivisie": ROOT / "data/leagues/eredivisie/predictions/upcoming_predictions_2627.csv",
    "Primeira Liga": ROOT / "data/leagues/primeira_liga/predictions/upcoming_predictions_2627.csv",
    "Belgian Pro League": ROOT / "data/leagues/pro_league/predictions/upcoming_predictions_2627.csv",
    "Super Lig": ROOT / "data/leagues/super_lig/predictions/upcoming_predictions_2627.csv",
    "Scottish Premiership": ROOT / "data/leagues/scottish_premiership/predictions/upcoming_predictions_2627.csv",
}

LEAGUE_NAMES = {
    "epl": "Premier League",
    "laliga": "La Liga",
    "bundesliga": "Bundesliga",
    "serie_a": "Serie A",
    "ligue_1": "Ligue 1",
    "champions_league": "Champions League",
    "europa_league": "Europa League",
    "conference_league": "Conference League",
    "championship": "EFL Championship",
    "eredivisie": "Eredivisie",
    "primeira_liga": "Primeira Liga",
    "pro_league": "Belgian Pro League",
    "super_lig": "Super Lig",
    "scottish_premiership": "Scottish Premiership",
}


# ============================================================
# DATA LOADERS WITH CACHING
# ============================================================

@st.cache_data
def load_goal_predictions():
    if not GOAL_PRED_FILE.exists():
        return pd.DataFrame()
    df = pd.read_csv(GOAL_PRED_FILE)
    df["match_date"] = pd.to_datetime(df["match_date"], errors="coerce")
    df["league_display"] = df["league"].map(LEAGUE_NAMES).fillna(df["league"])
    df["total_xg"] = df["expected_home_goals"] + df["expected_away_goals"]
    df["fixture_id"] = (
        df["match_date"].dt.strftime("%Y-%m-%d")
        + "|"
        + df["league_display"].astype(str)
        + "|"
        + df["home_team"].astype(str)
        + "|"
        + df["away_team"].astype(str)
    )
    return df


@st.cache_data
def load_scorelines():
    if not SCORELINES_FILE.exists():
        return pd.DataFrame()
    df = pd.read_csv(SCORELINES_FILE)
    df["match_date"] = pd.to_datetime(df["match_date"], errors="coerce")
    df["league_display"] = df["league"].map(LEAGUE_NAMES).fillna(df["league"])
    return df


@st.cache_data
def load_actual_results():
    if not HISTORY_FILE.exists():
        return pd.DataFrame()
    df = pd.read_csv(HISTORY_FILE)
    df["match_date"] = pd.to_datetime(df["match_date"], errors="coerce").dt.normalize()
    df["actual_home_goals"] = pd.to_numeric(df["actual_home_goals"], errors="coerce")
    df["actual_away_goals"] = pd.to_numeric(df["actual_away_goals"], errors="coerce")
    df["home_team"] = df["home_team"].astype(str).str.strip()
    df["away_team"] = df["away_team"].astype(str).str.strip()
    return df


@st.cache_data
def load_outcome_predictions():
    frames = []
    for league, path in LEAGUE_FILES.items():
        if path.exists():
            try:
                df = pd.read_csv(path)
                df["league"] = league
                df["match_date"] = pd.to_datetime(df["match_date"], errors="coerce")
                for col in ["home_probability", "draw_probability", "away_probability", "prediction_confidence"]:
                    if col in df.columns:
                        df[col] = pd.to_numeric(df[col], errors="coerce")
                frames.append(df)
            except Exception:
                pass
    if frames:
        return pd.concat(frames, ignore_index=True)
    return pd.DataFrame()


def get_last_five(history, league, team, fixture_date):
    if history.empty:
        return pd.DataFrame()
    league_key = str(league).strip().lower()
    fixture_date = pd.to_datetime(fixture_date).normalize()
    team_key = str(team).strip().casefold()

    h = history.copy()
    h["_l"] = h["league"].astype(str).str.strip().str.lower()
    matches = h[
        (h["match_date"] < fixture_date)
        & (h["home_team"].str.casefold() == team_key) | (h["away_team"].str.casefold() == team_key)
    ].sort_values("match_date", ascending=False).head(5)

    res = []
    for _, m in matches.iterrows():
        is_h = m["home_team"].strip().casefold() == team_key
        opp = m["away_team"] if is_h else m["home_team"]
        gf = int(m["actual_home_goals"]) if is_h else int(m["actual_away_goals"])
        ga = int(m["actual_away_goals"]) if is_h else int(m["actual_home_goals"])
        res.append({
            "Date": m["match_date"].strftime("%d %b %Y"),
            "Opponent": opp,
            "Venue": "Home" if is_h else "Away",
            "Score": f"{gf}-{ga}",
            "Result": "W" if gf > ga else ("L" if gf < ga else "D"),
        })
    return pd.DataFrame(res)


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

st.sidebar.markdown(
    clean_html(
        """
        <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 20px;">
            <span style="font-size: 2.1rem;">⚽</span>
            <div>
                <div style="font-size: 1.25rem; font-weight: 800; color: #f8fafc; letter-spacing: -0.02em;">Soccer AI Hub</div>
                <div style="font-size: 0.75rem; color: #38bdf8; font-weight: 600;">ENTERPRISE ANALYTICS</div>
            </div>
        </div>
        """
    ),
    unsafe_allow_html=True,
)

nav_section = st.sidebar.radio(
    "Navigation Mode",
    [
        "🎯 Goal & Scoreline Analytics",
        "🏆 1X2 Match Outcomes",
        "🔬 Heatmap & Match Simulation",
        "✅ Actual vs. Predicted Results",
        "📈 Walk-Forward Model Verification",
        "⚙️ Pipeline Management",
    ],
    index=0,
)

st.sidebar.divider()

render_sync_sidebar_widget(ROOT)


# ============================================================
# MODULE 1: GOAL & SCORELINE ANALYTICS
# ============================================================

if nav_section == "🎯 Goal & Scoreline Analytics":
    goal_df = load_goal_predictions()
    score_df = load_scorelines()
    actual_df = load_actual_results()

    if goal_df.empty:
        st.error("Goal predictions file not found.")
        st.stop()

    goal_df = merge_actual_results(goal_df, actual_df)

    # Sidebar Filter
    st.sidebar.markdown("### Match Filters")
    leagues = ["All Leagues"] + sorted(goal_df["league_display"].unique().tolist())
    sel_league = st.sidebar.selectbox("Filter League", leagues)
    
    view_df = goal_df.copy()
    if sel_league != "All Leagues":
        view_df = view_df[view_df["league_display"] == sel_league]

    q_search = st.sidebar.text_input("🔍 Search Club")
    if q_search.strip():
        m = (
            view_df["home_team"].str.contains(q_search, case=False, na=False)
            | view_df["away_team"].str.contains(q_search, case=False, na=False)
        )
        view_df = view_df[m]

    # Hero Banner
    st.markdown(
        clean_html("""
        <div class="hero-banner">
            <h1 class="hero-title">⚽ Five-League Goal Expectancy & Scorelines</h1>
            <div class="hero-subtitle">
                Bivariate Poisson & Dixon-Coles goal expectation models calibrated for Europe's top 5 domestic leagues.
            </div>
        </div>
        """),
        unsafe_allow_html=True,
    )

    # Metric Row
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.markdown(clean_html(f'<div class="kpi-card"><div class="kpi-label">Fixtures</div><div class="kpi-value">{len(view_df):,}</div><div class="kpi-caption">Active dataset</div></div>'), unsafe_allow_html=True)
    m2.markdown(clean_html(f'<div class="kpi-card"><div class="kpi-label">Avg Home xG</div><div class="kpi-value" style="color:#10b981;">{view_df["expected_home_goals"].mean():.2f}</div><div class="kpi-caption">Per fixture</div></div>'), unsafe_allow_html=True)
    m3.markdown(clean_html(f'<div class="kpi-card"><div class="kpi-label">Avg Away xG</div><div class="kpi-value" style="color:#f43f5e;">{view_df["expected_away_goals"].mean():.2f}</div><div class="kpi-caption">Per fixture</div></div>'), unsafe_allow_html=True)
    m4.markdown(clean_html(f'<div class="kpi-card"><div class="kpi-label">Total Match xG</div><div class="kpi-value" style="color:#38bdf8;">{view_df["total_xg"].mean():.2f}</div><div class="kpi-caption">Combined goal line</div></div>'), unsafe_allow_html=True)
    m5.markdown(clean_html(f'<div class="kpi-card"><div class="kpi-label">Home Win Lean</div><div class="kpi-value" style="color:#fbbf24;">{view_df["home_probability"].mean()*100:.1f}%</div><div class="kpi-caption">League average</div></div>'), unsafe_allow_html=True)

    st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)

    # Cards vs Grid
    c_mode = st.radio("Display Mode", ["🎮 Visual Match Cards", "📋 Data Grid"], horizontal=True)

    if c_mode == "🎮 Visual Match Cards":
        batch_size = 12
        pages = max(1, int(np.ceil(len(view_df) / batch_size)))
        p = st.selectbox(f"Page (showing {len(view_df)} matches across {pages} pages)", range(1, pages + 1))
        current = view_df.iloc[(p - 1) * batch_size : min(p * batch_size, len(view_df))]

        col_a, col_b = st.columns(2)
        for i, (_, row) in enumerate(current.iterrows()):
            t_col = col_a if i % 2 == 0 else col_b
            with t_col:
                badge = get_league_badge_html(row["league_display"])
                p_bar = render_prob_bar(row["home_probability"]*100, row["draw_probability"]*100, row["away_probability"]*100)
                st.markdown(
                    clean_html(f"""
                    <div class="match-card">
                        <div class="match-header">
                            <div>{badge}</div>
                            <div class="match-date-badge">📅 {row['match_date'].strftime('%a, %d %b %Y')}</div>
                            <div style="font-size: 0.75rem; color: #38bdf8; font-weight: 700;">Combined xG: {row['total_xg']:.2f}</div>
                        </div>
                        <div class="match-teams-row">
                            <div class="team-block home">
                                <div class="team-title">{row['home_team']}</div>
                                <div class="team-xg">Exp. Goals: {row['expected_home_goals']:.2f}</div>
                            </div>
                            <div class="vs-pill">VS</div>
                            <div class="team-block away">
                                <div class="team-title">{row['away_team']}</div>
                                <div class="team-xg">Exp. Goals: {row['expected_away_goals']:.2f}</div>
                            </div>
                        </div>
                        {p_bar}
                        <div class="score-chips-row">
                            <span style="font-size: 0.75rem; color: #94a3b8; font-weight: 600;">Score:</span>
                            <span class="score-chip top">{row['most_likely_score']} ({row.get('most_likely_score_probability', 0)*100:.1f}%)</span>
                            <span class="score-chip">{row.get('second_most_likely_score', '')} ({row.get('second_score_probability', 0)*100:.1f}%)</span>
                            <span class="score-chip">{row.get('third_most_likely_score', '')} ({row.get('third_score_probability', 0)*100:.1f}%)</span>
                        </div>
                        {render_actual_result_badge(row)}
                    </div>
                    """),
                    unsafe_allow_html=True,
                )
    else:
        disp_df = view_df[["match_date", "league_display", "home_team", "away_team", "expected_home_goals", "expected_away_goals", "total_xg", "home_probability", "draw_probability", "away_probability", "predicted_outcome", "most_likely_score"]].copy()
        disp_df["match_date"] = disp_df["match_date"].dt.strftime("%Y-%m-%d")
        disp_df["Actual FT"] = view_df["actual_score_str"].fillna("Pending").values
        disp_df["1X2 Status"] = view_df["is_correct"].map({True: "✓ 1X2 Hit", False: "✗ 1X2 Miss"}).fillna("Pending").values
        st.dataframe(
            disp_df.rename(columns={
                "match_date": "Date", "league_display": "League", "home_team": "Home", "away_team": "Away",
                "expected_home_goals": "Home xG", "expected_away_goals": "Away xG", "total_xg": "Total xG",
                "predicted_outcome": "1X2 Pick", "most_likely_score": "Top Score"
            }),
            width="stretch",
            hide_index=True,
            column_config={
                "home_probability": st.column_config.ProgressColumn("Home %", format="%.1f%%", min_value=0.0, max_value=1.0),
                "draw_probability": st.column_config.ProgressColumn("Draw %", format="%.1f%%", min_value=0.0, max_value=1.0),
                "away_probability": st.column_config.ProgressColumn("Away %", format="%.1f%%", min_value=0.0, max_value=1.0),
            }
        )


# ============================================================
# MODULE 2: 1X2 MATCH OUTCOMES
# ============================================================

elif nav_section == "🏆 1X2 Match Outcomes":
    outcome_df = load_outcome_predictions()

    if outcome_df.empty:
        st.error("No 1X2 outcome predictions found.")
        st.stop()

    st.markdown(
        clean_html("""
        <div class="hero-banner">
            <h1 class="hero-title">🏆 1X2 Match Outcome Forecasts</h1>
            <div class="hero-subtitle">
                Calibrated Home/Draw/Away match outcome probabilities across all five leagues.
            </div>
        </div>
        """),
        unsafe_allow_html=True,
    )

    o_leagues = ["All Leagues"] + sorted(outcome_df["league"].unique().tolist())
    o_sel = st.selectbox("League", o_leagues)
    filtered_o = outcome_df.copy()
    if o_sel != "All Leagues":
        filtered_o = filtered_o[filtered_o["league"] == o_sel]

    # Metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(clean_html(f'<div class="kpi-card"><div class="kpi-label">Fixtures</div><div class="kpi-value">{len(filtered_o):,}</div></div>'), unsafe_allow_html=True)
    c2.markdown(clean_html(f'<div class="kpi-card"><div class="kpi-label">Home Favored</div><div class="kpi-value" style="color:#10b981;">{(filtered_o["predicted_outcome"]=="H").sum()}</div></div>'), unsafe_allow_html=True)
    c3.markdown(clean_html(f'<div class="kpi-card"><div class="kpi-label">Draw Favored</div><div class="kpi-value" style="color:#f59e0b;">{(filtered_o["predicted_outcome"]=="D").sum()}</div></div>'), unsafe_allow_html=True)
    c4.markdown(clean_html(f'<div class="kpi-card"><div class="kpi-label">Away Favored</div><div class="kpi-value" style="color:#f43f5e;">{(filtered_o["predicted_outcome"]=="A").sum()}</div></div>'), unsafe_allow_html=True)

    st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)

    # Outcomes Table
    disp_o = filtered_o[["match_date", "league", "home_team", "away_team", "home_probability", "draw_probability", "away_probability", "predicted_outcome", "prediction_confidence"]].copy()
    disp_o["match_date"] = disp_o["match_date"].dt.strftime("%Y-%m-%d")
    st.dataframe(
        disp_o.rename(columns={"match_date": "Date", "home_team": "Home", "away_team": "Away", "predicted_outcome": "Pick"}),
        width="stretch",
        hide_index=True,
        column_config={
            "home_probability": st.column_config.ProgressColumn("Home %", format="%.1f%%", min_value=0.0, max_value=1.0),
            "draw_probability": st.column_config.ProgressColumn("Draw %", format="%.1f%%", min_value=0.0, max_value=1.0),
            "away_probability": st.column_config.ProgressColumn("Away %", format="%.1f%%", min_value=0.0, max_value=1.0),
            "prediction_confidence": st.column_config.ProgressColumn("Top Prob", format="%.1f%%", min_value=0.0, max_value=1.0),
        }
    )


# ============================================================
# MODULE 3: HEATMAP & MATCH SIMULATION
# ============================================================

elif nav_section == "🔬 Heatmap & Match Simulation":
    goal_df = load_goal_predictions()
    score_df = load_scorelines()
    actual_df = load_actual_results()

    st.markdown(
        clean_html("""
        <div class="hero-banner">
            <h1 class="hero-title">🔬 Joint Scoreline Probability Matrix</h1>
            <div class="hero-subtitle">
                Interactive bivariate scoreline probability heatmap and goal line market calculations.
            </div>
        </div>
        """),
        unsafe_allow_html=True,
    )

    fixture_ids = goal_df["fixture_id"].tolist()
    labels = {
        row["fixture_id"]: f"{row['match_date'].strftime('%Y-%m-%d')} | {row['league_display']} | {row['home_team']} vs {row['away_team']}"
        for _, row in goal_df.iterrows()
    }

    sel_id = st.selectbox("Choose Fixture", fixture_ids, format_func=lambda x: labels[x])
    match = goal_df[goal_df["fixture_id"] == sel_id].iloc[0]

    # Scores
    f_scores = score_df[
        (score_df["league_display"] == match["league_display"])
        & (score_df["match_date"] == match["match_date"])
        & (score_df["home_team"] == match["home_team"])
        & (score_df["away_team"] == match["away_team"])
    ].copy()

    # Match Inspector Header
    st.markdown(
        clean_html(f"""
        <div class="match-inspector-card">
            <div class="match-inspector-header">
                <div>{get_league_badge_html(match['league_display'])}</div>
                <div style="color: #94a3b8; font-size: 0.85rem;">📅 {match['match_date'].strftime('%A, %d %B %Y')}</div>
            </div>
            <div class="inspector-teams-row">
                <div class="inspector-team-home">
                    <div class="inspector-team-title">{match['home_team']}</div>
                    <div style="font-size: 0.85rem; color: #10b981; font-weight: 600;">Exp. Goals: {match['expected_home_goals']:.2f}</div>
                </div>
                <div class="inspector-vs-block">
                    <div class="inspector-xg-score">
                        {match['expected_home_goals']:.2f} <span style="color: #94a3b8; font-size: 1.1rem;">xG</span> {match['expected_away_goals']:.2f}
                    </div>
                    <div style="font-size: 0.8rem; color: #94a3b8;">Total xG: {match['total_xg']:.2f}</div>
                </div>
                <div class="inspector-team-away">
                    <div class="inspector-team-title">{match['away_team']}</div>
                    <div style="font-size: 0.85rem; color: #f43f5e; font-weight: 600;">Exp. Goals: {match['expected_away_goals']:.2f}</div>
                </div>
            </div>
        </div>
        """),
        unsafe_allow_html=True,
    )

    if not f_scores.empty:
        btts = f_scores[(f_scores["home_goals"] > 0) & (f_scores["away_goals"] > 0)]["probability"].sum() * 100
        o25 = f_scores[(f_scores["home_goals"] + f_scores["away_goals"]) > 2.5]["probability"].sum() * 100

        # Matrix
        matrix = f_scores.pivot_table(index="home_goals", columns="away_goals", values="probability", aggfunc="sum", fill_value=0.0)
        matrix = matrix.sort_index().sort_index(axis=1)
        matrix = matrix.loc[0:min(6, matrix.shape[0]-1), 0:min(6, matrix.shape[1]-1)]
        z_vals = matrix.values * 100

        fig = go.Figure(
            data=go.Heatmap(
                z=z_vals,
                x=[f"Away {i}" for i in matrix.columns],
                y=[f"Home {i}" for i in matrix.index],
                colorscale=[[0, "#0f172a"], [0.2, "#1e293b"], [0.4, "#0284c7"], [0.7, "#d97706"], [1, "#f59e0b"]],
                hovertemplate="<b>%{y} - %{x}</b><br>Probability: <b>%{z:.2f}%</b><extra></extra>",
            )
        )
        l = get_plotly_dark_layout(f"{match['home_team']} vs {match['away_team']} Probability Heatmap", height=450)
        l["yaxis"]["autorange"] = "reversed"
        fig.update_layout(l)
        st.plotly_chart(fig, width="stretch")

        s1, s2, s3 = st.columns(3)
        s1.markdown(clean_html(f'<div class="kpi-card"><div class="kpi-label">Top Scoreline</div><div class="kpi-value" style="color:#34d399;">{match["most_likely_score"]}</div><div class="kpi-caption">Prob: {match.get("most_likely_score_probability", 0)*100:.1f}%</div></div>'), unsafe_allow_html=True)
        s2.markdown(clean_html(f'<div class="kpi-card"><div class="kpi-label">Over 2.5 Goals</div><div class="kpi-value" style="color:#38bdf8;">{o25:.1f}%</div><div class="kpi-caption">Under: {100-o25:.1f}%</div></div>'), unsafe_allow_html=True)
        s3.markdown(clean_html(f'<div class="kpi-card"><div class="kpi-label">Both Teams To Score</div><div class="kpi-value" style="color:#fbbf24;">{btts:.1f}%</div><div class="kpi-caption">{"BTTS Favored" if btts >= 50 else "Under Favored"}</div></div>'), unsafe_allow_html=True)


# ============================================================
# MODULE: ACTUAL VS. PREDICTED RESULTS AUDIT
# ============================================================

elif nav_section == "✅ Actual vs. Predicted Results":
    st.markdown(
        clean_html("""
        <div class="hero-banner">
            <h1 class="hero-title">✅ Actual vs. Predicted Match Results</h1>
            <div class="hero-subtitle">
                Side-by-side audit of predicted xG & outcome lean against actual full-time match results.
            </div>
        </div>
        """),
        unsafe_allow_html=True,
    )

    goal_df = merge_actual_results(load_goal_predictions(), load_actual_results())
    played_upcoming = goal_df[goal_df["actual_score_str"].notna()].copy()
    if not played_upcoming.empty:
        hit_rate_up = played_upcoming["is_correct"].mean() * 100
        st.success(f"Matched {len(played_upcoming)} completed 2026/27 fixtures with actual results! (Live 1X2 Hit Rate: {hit_rate_up:.1f}% — {int(played_upcoming['is_correct'].sum())}/{len(played_upcoming)})")
        live_disp = played_upcoming.copy()
        live_disp["Date"] = live_disp["match_date"].dt.strftime("%Y-%m-%d")
        live_disp["Pred xG"] = live_disp["expected_home_goals"].round(2).astype(str) + " - " + live_disp["expected_away_goals"].round(2).astype(str)
        live_disp["Hit/Miss"] = live_disp["is_correct"].map({True: "✓ Hit", False: "✗ Miss"})
        st.dataframe(
            live_disp[["Date", "league_display", "home_team", "away_team", "Pred xG", "most_likely_score", "actual_score_str", "predicted_outcome", "actual_result", "Hit/Miss"]].rename(
                columns={"league_display": "League", "home_team": "Home", "away_team": "Away", "most_likely_score": "Top Score", "actual_score_str": "Actual FT", "predicted_outcome": "Pred", "actual_result": "Actual"}
            ),
            width="stretch",
            hide_index=True,
        )
        st.divider()
    else:
        st.info("No 2026/27 fixtures have been played/recorded in `actual_results.csv` yet. Click '🔄 Sync Live Match Results' in the sidebar.")

    test_preds_df = load_test_predictions_all_leagues(ROOT)
    if test_preds_df.empty:
        st.warning("No out-of-sample test prediction files found.")
    else:
        af1, af2, af3 = st.columns([1.2, 1.2, 1.0])
        with af1:
            a_leagues = ["All Leagues"] + sorted(test_preds_df["league_display"].unique().tolist())
            sel_a_league = st.selectbox("Audit League", a_leagues, key="u_audit_league")
        with af2:
            sel_a_team = st.text_input("Filter Club", placeholder="e.g. Arsenal, Real Madrid...", key="u_audit_team")
        with af3:
            sel_a_status = st.selectbox("Outcome Status", ["All", "✓ Hits Only", "✗ Misses Only"], key="u_audit_status")

        audit_view = test_preds_df.copy()
        if sel_a_league != "All Leagues":
            audit_view = audit_view[audit_view["league_display"] == sel_a_league]
        if sel_a_team.strip():
            qt = sel_a_team.strip()
            audit_view = audit_view[
                audit_view["home_team"].str.contains(qt, case=False, na=False)
                | audit_view["away_team"].str.contains(qt, case=False, na=False)
            ]
        if sel_a_status == "✓ Hits Only":
            audit_view = audit_view[audit_view["is_correct"] == True]
        elif sel_a_status == "✗ Misses Only":
            audit_view = audit_view[audit_view["is_correct"] == False]

        ak1, ak2, ak3, ak4 = st.columns(4)
        total_eval = len(audit_view)
        hit_pct = (audit_view["is_correct"].mean() * 100) if total_eval > 0 else 0.0
        mae_tot = audit_view["total_goal_error"].mean() if total_eval > 0 else 0.0
        avg_pred_xg = (audit_view["pred_home_xg"] + audit_view["pred_away_xg"]).mean() if total_eval > 0 else 0.0
        avg_act_g = (audit_view["actual_home_goals"] + audit_view["actual_away_goals"]).mean() if total_eval > 0 else 0.0

        ak1.markdown(clean_html(f'<div class="kpi-card"><div class="kpi-label">Evaluated Matches</div><div class="kpi-value">{total_eval:,}</div><div class="kpi-caption">Test set matches</div></div>'), unsafe_allow_html=True)
        ak2.markdown(clean_html(f'<div class="kpi-card"><div class="kpi-label">Outcome Hit Rate</div><div class="kpi-value" style="color:#10b981;">{hit_pct:.1f}%</div><div class="kpi-caption">1X2 lean accuracy</div></div>'), unsafe_allow_html=True)
        ak3.markdown(clean_html(f'<div class="kpi-card"><div class="kpi-label">Total Goals MAE</div><div class="kpi-value" style="color:#38bdf8;">{mae_tot:.2f}</div><div class="kpi-caption">Avg goal diff</div></div>'), unsafe_allow_html=True)
        ak4.markdown(clean_html(f'<div class="kpi-card"><div class="kpi-label">Pred xG vs Actual</div><div class="kpi-value" style="color:#fbbf24; font-size:1.35rem;">{avg_pred_xg:.2f} / {avg_act_g:.2f}</div><div class="kpi-caption">Avg goals/match</div></div>'), unsafe_allow_html=True)

        st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)

        disp_audit = audit_view.copy()
        disp_audit["Date"] = disp_audit["match_date"].dt.strftime("%Y-%m-%d")
        disp_audit["Predicted xG"] = disp_audit["pred_home_xg"].round(2).astype(str) + " - " + disp_audit["pred_away_xg"].round(2).astype(str)
        disp_audit["Actual FT"] = disp_audit["actual_home_goals"].astype(int).astype(str) + " - " + disp_audit["actual_away_goals"].astype(int).astype(str)
        disp_audit["Hit/Miss"] = disp_audit["is_correct"].map({True: "✓ Hit", False: "✗ Miss"})

        st.dataframe(
            disp_audit[["Date", "league_display", "home_team", "away_team", "Predicted xG", "Actual FT", "predicted_lean", "actual_result", "Hit/Miss"]].rename(
                columns={"league_display": "League", "home_team": "Home", "away_team": "Away", "predicted_lean": "Pred Lean", "actual_result": "Actual"}
            ),
            width="stretch",
            hide_index=True,
            height=520,
        )


# ============================================================
# MODULE 4: WALK-FORWARD MODEL VERIFICATION
# ============================================================

elif nav_section == "📈 Walk-Forward Model Verification":
    st.markdown(
        clean_html("""
        <div class="hero-banner">
            <h1 class="hero-title">📈 Model Backtesting & Evaluation Suite</h1>
            <div class="hero-subtitle">
                Independent out-of-sample test results and expanding-window walk-forward validation across all 5 leagues.
            </div>
        </div>
        """),
        unsafe_allow_html=True,
    )

    if M2_TEST_FILE.exists():
        st.markdown("### Milestone 2: Independent Test Benchmark")
        df_m2 = pd.read_csv(M2_TEST_FILE)
        st.dataframe(df_m2, width="stretch", hide_index=True)

    if M3_TEST_FILE.exists():
        st.markdown("### Milestone 3: Expanding-Window Walk-Forward Test Results")
        df_m3 = pd.read_csv(M3_TEST_FILE)
        st.dataframe(df_m3, width="stretch", hide_index=True)


# ============================================================
# MODULE 5: PIPELINE MANAGEMENT
# ============================================================

elif nav_section == "⚙️ Pipeline Management":
    st.markdown(
        clean_html("""
        <div class="hero-banner">
            <h1 class="hero-title">⚙️ Pipeline Health & Data Operations</h1>
            <div class="hero-subtitle">
                System telemetry, automated scraper status, and data pipeline triggers.
            </div>
        </div>
        """),
        unsafe_allow_html=True,
    )

    if STATUS_FILE.exists():
        with open(STATUS_FILE, "r", encoding="utf-8") as f:
            status_data = json.load(f)
        st.json(status_data)

    st.markdown("### Manual Data Synchronization")
    if st.button("Trigger Auto-Update Pipeline", width="stretch"):
        with st.spinner("Running update pipeline..."):
            res = subprocess.run([sys.executable, str(UPDATER_SCRIPT)], cwd=ROOT, capture_output=True, text=True)
            if res.returncode == 0:
                st.success("Pipeline refreshed successfully!")
            else:
                st.error("Pipeline run failed.")
                st.code(res.stderr)


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    clean_html("""
    <div style="border-top: 1px solid rgba(255, 255, 255, 0.08); margin-top: 40px; padding-top: 18px; text-align: center; color: #94a3b8; font-size: 0.85rem;">
        ⚽ Soccer Prediction & Analytics Hub • Enterprise Edition • 2026/27 Season
    </div>
    """),
    unsafe_allow_html=True,
)

