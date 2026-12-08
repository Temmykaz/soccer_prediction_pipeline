"""
Multi-League Soccer Prediction Dashboard (Modernized Edition)
Five-League Match Outcome (H/D/A) Forecasting & Data Management Center
Covers Premier League, La Liga, Bundesliga, Serie A, and Ligue 1.
"""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px

from dashboard_ui_theme import (
    CUSTOM_CSS,
    LEAGUE_CONFIG,
    clean_html,
    get_league_badge_html,
    render_prob_bar,
    get_plotly_dark_layout,
    merge_actual_results,
    render_actual_result_badge,
    sync_live_actual_results,
    auto_sync_actual_results_if_stale,
    render_sync_sidebar_widget,
)


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

# Automatically sync latest completed match results when stale (> 30 min)
if "auto_synced_once" not in st.session_state:
    _sync_info = auto_sync_actual_results_if_stale(ROOT, max_age_minutes=30)
    if _sync_info and _sync_info.get("added_rows", 0) > 0:
        st.cache_data.clear()
    st.session_state["auto_synced_once"] = True
PREDICTIONS_DIR = ROOT / "data" / "predictions"
UPDATER_SCRIPT = ROOT / "scripts" / "auto_update_pipeline.py"
STATUS_FILE = PREDICTIONS_DIR / "update_status.json"

LEAGUE_FILES = {
    "Champions League": ROOT / "data/leagues/champions_league/predictions/upcoming_predictions_2627.csv",
    "Europa League": ROOT / "data/leagues/europa_league/predictions/upcoming_predictions_2627.csv",
    "Conference League": ROOT / "data/leagues/conference_league/predictions/upcoming_predictions_2627.csv",
    "EPL": PREDICTIONS_DIR / "upcoming_predictions_2627.csv",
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

REQUIRED_COLUMNS = [
    "match_date",
    "home_team",
    "away_team",
    "home_probability",
    "draw_probability",
    "away_probability",
    "predicted_outcome",
    "prediction_confidence",
]


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Multi-League Forecasts | Five-League Predictions",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Apply UI Theme
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ============================================================
# UPDATE ENGINE
# ============================================================

def run_update_pipeline():
    """Execute background update pipeline."""
    if not UPDATER_SCRIPT.exists():
        return {
            "success": False,
            "return_code": None,
            "stdout": "",
            "stderr": f"Updater script not found: {UPDATER_SCRIPT}",
        }

    try:
        result = subprocess.run(
            [sys.executable, str(UPDATER_SCRIPT)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=3600,
            check=False,
        )

        return {
            "success": result.returncode == 0,
            "return_code": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr,
        }

    except subprocess.TimeoutExpired:
        return {
            "success": False,
            "return_code": None,
            "stdout": "",
            "stderr": "The update exceeded the one-hour time limit.",
        }

    except Exception as exc:
        return {
            "success": False,
            "return_code": None,
            "stdout": "",
            "stderr": str(exc),
        }


# ============================================================
# SESSION STATE & REFRESH
# ============================================================

if "pipeline_result" not in st.session_state:
    st.session_state.pipeline_result = None


def load_update_status():
    if not STATUS_FILE.exists():
        return None
    try:
        with open(STATUS_FILE, "r", encoding="utf-8") as file:
            return json.load(file)
    except Exception:
        return None


# Sidebar Header
st.sidebar.markdown(
    clean_html(
        """
        <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 15px;">
            <span style="font-size: 1.8rem;">🏆</span>
            <div>
                <div style="font-size: 1.15rem; font-weight: 800; color: #f8fafc; letter-spacing: -0.02em;">Multi-League Hub</div>
                <div style="font-size: 0.75rem; color: #38bdf8; font-weight: 600;">H/D/A PROBABILITIES</div>
            </div>
        </div>
        """
    ),
    unsafe_allow_html=True,
)

# Manual Refresh in Sidebar
st.sidebar.markdown("### Data Management")
render_sync_sidebar_widget(ROOT)

manual_refresh = st.sidebar.button(
    "🔄 Full Data Refresh",
    help="Download latest match data, recalculate features and regenerate model predictions.",
    width="stretch",
)

if manual_refresh:
    with st.spinner("Executing update pipeline across all leagues..."):
        update_result = run_update_pipeline()
    st.session_state.pipeline_result = update_result
    st.cache_data.clear()
    st.rerun()

pipeline_result = st.session_state.pipeline_result
if pipeline_result is not None:
    if pipeline_result["success"]:
        st.sidebar.success("Update completed successfully.")
    else:
        st.sidebar.error("Update encountered errors. See logs below.")
    with st.sidebar.expander("Update execution logs"):
        st.write(f"Return code: {pipeline_result['return_code']}")
        if pipeline_result["stdout"]:
            st.text_area("Stdout", pipeline_result["stdout"][-3000:], height=150)
        if pipeline_result["stderr"]:
            st.text_area("Stderr", pipeline_result["stderr"][-1500:], height=100)


# ============================================================
# LOAD PREDICTIONS
# ============================================================

@st.cache_data
def load_predictions():
    frames = []
    errors = []

    for league, file_path in LEAGUE_FILES.items():
        if not file_path.exists():
            errors.append(f"{league}: prediction file not found at {file_path}")
            continue

        try:
            df = pd.read_csv(file_path)
            missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
            if missing:
                errors.append(f"{league}: missing required columns {missing}")
                continue

            df["league"] = league
            df["match_date"] = pd.to_datetime(df["match_date"], errors="coerce")
            prob_cols = ["home_probability", "draw_probability", "away_probability", "prediction_confidence"]
            for col in prob_cols:
                df[col] = pd.to_numeric(df[col], errors="coerce")

            df = df.dropna(subset=["match_date", "home_probability", "draw_probability", "away_probability"]).copy()
            frames.append(df)
        except Exception as exc:
            errors.append(f"{league}: {exc}")

    if frames:
        combined = pd.concat(frames, ignore_index=True)
        combined = combined.sort_values(["match_date", "league", "home_team"]).reset_index(drop=True)
    else:
        combined = pd.DataFrame()

    return combined, errors


predictions, load_errors = load_predictions()

if not predictions.empty:
    actual_path = ROOT / "data" / "goal_prediction" / "history" / "actual_results.csv"
    actual_df = pd.read_csv(actual_path) if actual_path.exists() else pd.DataFrame()
    predictions = merge_actual_results(predictions, actual_df)

if predictions.empty:
    st.error("No prediction data could be loaded.")
    for err in load_errors:
        st.warning(err)
    st.stop()


# ============================================================
# SIDEBAR FILTERS
# ============================================================

st.sidebar.markdown("### Match Filters")

available_leagues = [l for l in LEAGUE_FILES if l in predictions["league"].unique()]
selected_leagues = st.sidebar.multiselect(
    "Leagues",
    options=available_leagues,
    default=available_leagues,
)

filtered = predictions[predictions["league"].isin(selected_leagues)].copy()
if filtered.empty:
    st.warning("No fixtures match the selected leagues.")
    st.stop()

# Date Filter
min_date = filtered["match_date"].min().date()
max_date = filtered["match_date"].max().date()
selected_dates = st.sidebar.date_input(
    "Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

if isinstance(selected_dates, (tuple, list)) and len(selected_dates) == 2:
    s_date, e_date = selected_dates
    filtered = filtered[filtered["match_date"].dt.date.between(s_date, e_date)]

# Search Filter
search = st.sidebar.text_input("🔍 Search Club")
if search.strip():
    mask = (
        filtered["home_team"].str.contains(search, case=False, na=False)
        | filtered["away_team"].str.contains(search, case=False, na=False)
    )
    filtered = filtered[mask]

# Quick Outcome Filter
st.sidebar.markdown("### Outcome Presets")
outcome_preset = st.sidebar.radio(
    "Filter by Probability Profile",
    [
        "All Fixtures",
        "Strong Home Wins (>50%)",
        "Draw Opportunities (>28%)",
        "Away Upsets / Favs (>40%)",
        "High Confidence Picks (>60%)",
    ],
    index=0,
)

if outcome_preset == "Strong Home Wins (>50%)":
    filtered = filtered[filtered["home_probability"] >= 0.50]
elif outcome_preset == "Draw Opportunities (>28%)":
    filtered = filtered[filtered["draw_probability"] >= 0.28]
elif outcome_preset == "Away Upsets / Favs (>40%)":
    filtered = filtered[filtered["away_probability"] >= 0.40]
elif outcome_preset == "High Confidence Picks (>60%)":
    filtered = filtered[filtered["prediction_confidence"] >= 0.60]

if filtered.empty:
    st.warning("No matches match your filter criteria.")
    st.stop()


# ============================================================
# HERO BANNER
# ============================================================

status = load_update_status()
last_update = status.get("updated_at_utc", "Recent") if status else "Recent"

st.markdown(
    clean_html(f"""
    <div class="hero-banner">
        <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 15px;">
            <div>
                <h1 class="hero-title">🏆 Multi-League Match Outcome Forecasts</h1>
                <div class="hero-subtitle">
                    Independent calibrated Random Forest & logistic probability models for 1X2 market outcomes across Europe's top 5 leagues.
                </div>
            </div>
            <div style="display: flex; gap: 10px; align-items: center;">
                <span style="background: rgba(16, 185, 129, 0.15); border: 1px solid rgba(16, 185, 129, 0.35); color: #34d399; padding: 6px 14px; border-radius: 20px; font-size: 0.82rem; font-weight: 700;">
                    UPDATED: {last_update}
                </span>
            </div>
        </div>
    </div>
    """),
    unsafe_allow_html=True,
)


# ============================================================
# KPI STATS
# ============================================================

n_matches = len(filtered)
n_leagues = filtered["league"].nunique()
n_home = int((filtered["predicted_outcome"] == "H").sum())
n_draw = int((filtered["predicted_outcome"] == "D").sum())
n_away = int((filtered["predicted_outcome"] == "A").sum())
avg_conf = filtered["prediction_confidence"].mean() * 100

c1, c2, c3, c4, c5 = st.columns(5)
with c1:
    st.markdown(
        clean_html(f"""
        <div class="kpi-card">
            <div class="kpi-label">Fixtures</div>
            <div class="kpi-value">{n_matches:,}</div>
            <div class="kpi-caption">{n_leagues} leagues selected</div>
        </div>
        """),
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        clean_html(f"""
        <div class="kpi-card">
            <div class="kpi-label">Home Favored</div>
            <div class="kpi-value" style="color: #10b981;">{n_home}</div>
            <div class="kpi-caption">{n_home/max(1,n_matches):.1%} of matches</div>
        </div>
        """),
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        clean_html(f"""
        <div class="kpi-card">
            <div class="kpi-label">Draw Favored</div>
            <div class="kpi-value" style="color: #f59e0b;">{n_draw}</div>
            <div class="kpi-caption">{n_draw/max(1,n_matches):.1%} of matches</div>
        </div>
        """),
        unsafe_allow_html=True,
    )
with c4:
    st.markdown(
        clean_html(f"""
        <div class="kpi-card">
            <div class="kpi-label">Away Favored</div>
            <div class="kpi-value" style="color: #f43f5e;">{n_away}</div>
            <div class="kpi-caption">{n_away/max(1,n_matches):.1%} of matches</div>
        </div>
        """),
        unsafe_allow_html=True,
    )
with c5:
    st.markdown(
        clean_html(f"""
        <div class="kpi-card">
            <div class="kpi-label">Avg Confidence</div>
            <div class="kpi-value" style="color: #38bdf8;">{avg_conf:.1f}%</div>
            <div class="kpi-caption">Top outcome probability</div>
        </div>
        """),
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)


# ============================================================
# MAIN TABS
# ============================================================

tab_matches, tab_single, tab_league_breakdown = st.tabs(
    [
        "🏟️ All Match Forecasts",
        "🔍 Single Match Inspector",
        "📊 League Summary & Trends",
    ]
)


# ============================================================
# TAB 1: ALL MATCH FORECASTS
# ============================================================

with tab_matches:
    ctrl_col1, ctrl_col2 = st.columns([2, 1])
    with ctrl_col1:
        st.subheader("Upcoming Fixture Probabilities")
    with ctrl_col2:
        m_view = st.radio(
            "View Mode",
            ["🎮 Match Cards", "📋 Table View"],
            horizontal=True,
        )

    if m_view == "🎮 Match Cards":
        batch_size = 12
        pages = max(1, int(np.ceil(len(filtered) / batch_size)))
        if pages > 1:
            p = st.selectbox("Select Page", range(1, pages + 1), format_func=lambda x: f"Page {x} of {pages}")
        else:
            p = 1

        batch = filtered.iloc[(p - 1) * batch_size : min(p * batch_size, len(filtered))]

        g1, g2 = st.columns(2)
        for i, (_, row) in enumerate(batch.iterrows()):
            col = g1 if i % 2 == 0 else g2
            with col:
                badge = get_league_badge_html(row["league"])
                p_bar = render_prob_bar(
                    row["home_probability"] * 100,
                    row["draw_probability"] * 100,
                    row["away_probability"] * 100,
                )
                outcome_text = "Home Win" if row["predicted_outcome"] == "H" else ("Away Win" if row["predicted_outcome"] == "A" else "Draw")
                outcome_color = "#10b981" if row["predicted_outcome"] == "H" else ("#f43f5e" if row["predicted_outcome"] == "A" else "#f59e0b")

                card = f"""
                <div class="match-card">
                    <div class="match-header">
                        <div>{badge}</div>
                        <div class="match-date-badge">📅 {row['match_date'].strftime('%a, %d %b %Y')}</div>
                        <div style="background: rgba(255,255,255,0.06); color: {outcome_color}; padding: 2px 8px; border-radius: 6px; font-weight: 700; font-size: 0.75rem;">
                            Pick: {outcome_text} ({row['prediction_confidence']:.1%})
                        </div>
                    </div>
                    <div class="match-teams-row">
                        <div class="team-block home">
                            <div class="team-title">{row['home_team']}</div>
                        </div>
                        <div class="vs-pill">VS</div>
                        <div class="team-block away">
                            <div class="team-title">{row['away_team']}</div>
                        </div>
                    </div>
                    {p_bar}
                    {render_actual_result_badge(row)}
                </div>
                """
                st.markdown(clean_html(card), unsafe_allow_html=True)

    else:
        # Table view
        disp = filtered[
            [
                "match_date",
                "league",
                "home_team",
                "away_team",
                "home_probability",
                "draw_probability",
                "away_probability",
                "predicted_outcome",
                "prediction_confidence",
            ]
        ].copy()
        disp["match_date"] = disp["match_date"].dt.strftime("%Y-%m-%d")
        disp["Actual FT"] = filtered["actual_score_str"].fillna("Pending").values
        disp["Status"] = filtered["is_correct"].map({True: "✓ Hit", False: "✗ Miss"}).fillna("Pending").values

        st.dataframe(
            disp.rename(
                columns={
                    "match_date": "Date",
                    "league": "League",
                    "home_team": "Home",
                    "away_team": "Away",
                    "predicted_outcome": "Pick",
                    "prediction_confidence": "Confidence",
                }
            ),
            width="stretch",
            hide_index=True,
            column_config={
                "home_probability": st.column_config.ProgressColumn("Home %", format="%.1f%%", min_value=0.0, max_value=1.0),
                "draw_probability": st.column_config.ProgressColumn("Draw %", format="%.1f%%", min_value=0.0, max_value=1.0),
                "away_probability": st.column_config.ProgressColumn("Away %", format="%.1f%%", min_value=0.0, max_value=1.0),
                "Confidence": st.column_config.ProgressColumn("Top Prob", format="%.1f%%", min_value=0.0, max_value=1.0),
            },
        )

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
    st.download_button(
        "📥 Download Filtered Match Forecasts (CSV)",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="multi_league_match_forecasts_2026_27.csv",
        mime="text/csv",
    )


# ============================================================
# TAB 2: SINGLE MATCH INSPECTOR
# ============================================================

with tab_single:
    st.subheader("🔍 Single Match Probability Deep Dive")

    match_labels = [
        f"{row['match_date'].strftime('%Y-%m-%d')} | {row['league']} | {row['home_team']} vs {row['away_team']}"
        for _, row in filtered.iterrows()
    ]
    idx = st.selectbox("Select Match", range(len(match_labels)), format_func=lambda i: match_labels[i])
    match = filtered.iloc[idx]

    l_badge = get_league_badge_html(match["league"])
    st.markdown(
        clean_html(f"""
        <div class="match-inspector-card">
            <div class="match-inspector-header">
                <div>{l_badge}</div>
                <div style="color: #94a3b8; font-size: 0.85rem;">📅 {match['match_date'].strftime('%A, %d %B %Y')}</div>
            </div>
            <div class="inspector-teams-row">
                <div class="inspector-team-home">
                    <div class="inspector-team-title">{match['home_team']}</div>
                    <div style="font-size: 0.85rem; color: #10b981; font-weight: 600;">Home Team</div>
                </div>
                <div class="inspector-vs-block">
                    <div class="vs-pill" style="font-size: 1rem; padding: 6px 14px;">VS</div>
                </div>
                <div class="inspector-team-away">
                    <div class="inspector-team-title">{match['away_team']}</div>
                    <div style="font-size: 0.85rem; color: #f43f5e; font-weight: 600;">Away Team</div>
                </div>
            </div>
        </div>
        """),
        unsafe_allow_html=True,
    )

    mp1, mp2, mp3 = st.columns(3)
    with mp1:
        st.markdown(
            clean_html(f"""
            <div class="kpi-card">
                <div class="kpi-label">Home Win Probability</div>
                <div class="kpi-value" style="color: #10b981;">{match['home_probability']:.1%}</div>
                <div class="kpi-caption">{match['home_team']} advantage</div>
            </div>
            """),
            unsafe_allow_html=True,
        )
    with mp2:
        st.markdown(
            clean_html(f"""
            <div class="kpi-card">
                <div class="kpi-label">Draw Probability</div>
                <div class="kpi-value" style="color: #f59e0b;">{match['draw_probability']:.1%}</div>
                <div class="kpi-caption">Level score probability</div>
            </div>
            """),
            unsafe_allow_html=True,
        )
    with mp3:
        st.markdown(
            clean_html(f"""
            <div class="kpi-card">
                <div class="kpi-label">Away Win Probability</div>
                <div class="kpi-value" style="color: #f43f5e;">{match['away_probability']:.1%}</div>
                <div class="kpi-caption">{match['away_team']} victory</div>
            </div>
            """),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)

    prob_df = pd.DataFrame({
        "Outcome": ["Home Win", "Draw", "Away Win"],
        "Probability": [match["home_probability"] * 100, match["draw_probability"] * 100, match["away_probability"] * 100],
    })

    fig_prob = px.bar(
        prob_df,
        x="Outcome",
        y="Probability",
        color="Outcome",
        text="Probability",
        color_discrete_map={"Home Win": "#10b981", "Draw": "#f59e0b", "Away Win": "#f43f5e"},
    )
    fig_prob.update_traces(texttemplate="%{y:.1f}%", textposition="outside")
    p_layout = get_plotly_dark_layout("1X2 Outcome Probabilities", height=320)
    p_layout["yaxis"]["range"] = [0, max(prob_df["Probability"]) * 1.25]
    p_layout["showlegend"] = False
    fig_prob.update_layout(p_layout)
    st.plotly_chart(fig_prob, width="stretch")


# ============================================================
# TAB 3: LEAGUE SUMMARY
# ============================================================

with tab_league_breakdown:
    st.subheader("📊 League Level Overview")
    league_grp = (
        filtered.groupby("league")
        .agg(
            Fixtures=("home_team", "count"),
            Avg_Home=("home_probability", "mean"),
            Avg_Draw=("draw_probability", "mean"),
            Avg_Away=("away_probability", "mean"),
            Avg_Conf=("prediction_confidence", "mean"),
        )
        .reset_index()
    )

    st.dataframe(
        league_grp.rename(
            columns={
                "league": "League",
                "Avg_Home": "Average Home %",
                "Avg_Draw": "Average Draw %",
                "Avg_Away": "Average Away %",
                "Avg_Conf": "Average Confidence %",
            }
        ),
        width="stretch",
        hide_index=True,
        column_config={
            "Average Home %": st.column_config.ProgressColumn(format="%.1f%%", min_value=0.0, max_value=1.0),
            "Average Draw %": st.column_config.ProgressColumn(format="%.1f%%", min_value=0.0, max_value=1.0),
            "Average Away %": st.column_config.ProgressColumn(format="%.1f%%", min_value=0.0, max_value=1.0),
            "Average Confidence %": st.column_config.ProgressColumn(format="%.1f%%", min_value=0.0, max_value=1.0),
        },
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    clean_html(
        """
        <div style="border-top: 1px solid rgba(255, 255, 255, 0.08); margin-top: 40px; padding-top: 18px; text-align: center; color: #94a3b8; font-size: 0.85rem;">
            ⚽ Five-League Multi-Model Forecasting Hub • 2026/27 Season
        </div>
        """
    ),
    unsafe_allow_html=True,
)
