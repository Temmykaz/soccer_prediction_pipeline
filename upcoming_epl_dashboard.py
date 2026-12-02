"""
EPL Match Prediction Dashboard (Modernized Edition)
2026/27 Season | Football-Only Random Forest Model | Home/Draw/Away Probabilities
"""

from pathlib import Path
import json

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from dashboard_ui_theme import (
    CUSTOM_CSS,
    clean_html,
    get_league_badge_html,
    render_prob_bar,
    get_plotly_dark_layout,
    merge_actual_results,
    render_actual_result_badge,
    auto_sync_actual_results_if_stale,
    render_sync_sidebar_widget,
)


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

if "auto_synced_once" not in st.session_state:
    _sync_info = auto_sync_actual_results_if_stale(ROOT, max_age_minutes=30)
    if _sync_info and _sync_info.get("added_rows", 0) > 0:
        st.cache_data.clear()
    st.session_state["auto_synced_once"] = True

PREDICTIONS_FILE = ROOT / "data" / "predictions" / "upcoming_predictions_2627.csv"
METRICS_FILE = ROOT / "models" / "football_only_final_test_metrics.json"
METADATA_FILE = ROOT / "models" / "football_only_deployment_metadata.json"


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="EPL Predictions | Premier League Hub",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data
def load_predictions(path, modified_time):
    df = pd.read_csv(path)
    required_columns = [
        "match_date",
        "home_team",
        "away_team",
        "home_probability",
        "draw_probability",
        "away_probability",
        "predicted_outcome",
        "prediction_confidence",
        "model_training_end",
        "historical_matches_used",
    ]

    missing = [c for c in required_columns if c not in df.columns]
    if missing:
        raise ValueError(f"Missing prediction columns: {missing}")

    df["match_date"] = pd.to_datetime(df["match_date"], errors="coerce")
    prob_cols = ["home_probability", "draw_probability", "away_probability"]
    for c in prob_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    return df.sort_values(["match_date", "home_team"]).reset_index(drop=True)


@st.cache_data
def load_json(path, modified_time):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


if not PREDICTIONS_FILE.exists():
    st.error(f"Prediction file not found: {PREDICTIONS_FILE}")
    st.stop()

if not METRICS_FILE.exists():
    st.error(f"Model evaluation file not found: {METRICS_FILE}")
    st.stop()

try:
    predictions = load_predictions(PREDICTIONS_FILE, PREDICTIONS_FILE.stat().st_mtime)
    metrics_data = load_json(METRICS_FILE, METRICS_FILE.stat().st_mtime)
    _actual_file = ROOT / "data" / "goal_prediction" / "history" / "actual_results.csv"
    _actual_df = pd.read_csv(_actual_file) if _actual_file.exists() else pd.DataFrame()
    predictions = merge_actual_results(predictions, _actual_df)
except Exception as error:
    st.error(f"Could not load dashboard data: {error}")
    st.stop()


# ============================================================
# HERO HEADER
# ============================================================

training_date = predictions["model_training_end"].iloc[0]
historical_matches = predictions["historical_matches_used"].iloc[0]
latest_fixture_date = predictions["match_date"].max().strftime("%d %B %Y")

st.markdown(
    clean_html(
        f"""
        <div class="hero-banner">
            <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 15px;">
                <div>
                    <h1 class="hero-title">🦁 Premier League Match Predictor</h1>
                    <div class="hero-subtitle">
                        Calibrated Random Forest model evaluating match outcomes, home advantages, and draw probability distribution | 2026/27
                    </div>
                </div>
                <div style="display: flex; gap: 10px; align-items: center;">
                    <span style="background: rgba(56, 0, 60, 0.5); border: 1px solid #00ff85; color: #00ff85; padding: 6px 14px; border-radius: 20px; font-size: 0.82rem; font-weight: 700;">
                        🦁 PREMIER LEAGUE
                    </span>
                    <span style="background: rgba(56, 189, 248, 0.15); border: 1px solid rgba(56, 189, 248, 0.35); color: #38bdf8; padding: 6px 14px; border-radius: 20px; font-size: 0.82rem; font-weight: 700;">
                        TRAINED THRU: {training_date}
                    </span>
                </div>
            </div>
        </div>
        """
    ),
    unsafe_allow_html=True,
)


# ============================================================
# KPI ROW
# ============================================================

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        clean_html(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Upcoming Fixtures</div>
                <div class="kpi-value">{len(predictions)}</div>
                <div class="kpi-caption">2026/27 campaign</div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        clean_html(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Teams Active</div>
                <div class="kpi-value" style="color: #38bdf8;">{len(set(predictions['home_team']) | set(predictions['away_team']))}</div>
                <div class="kpi-caption">Full EPL roster</div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        clean_html(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Training Matches</div>
                <div class="kpi-value" style="color: #10b981;">{int(historical_matches):,}</div>
                <div class="kpi-caption">Historical league data</div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        clean_html(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Horizon Date</div>
                <div class="kpi-value" style="font-size: 1.3rem; color: #fbbf24; margin-top: 5px;">{latest_fixture_date}</div>
                <div class="kpi-caption">Latest scheduled fixture</div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)


# ============================================================
# SIDEBAR FILTERS
# ============================================================

render_sync_sidebar_widget(ROOT)
st.sidebar.divider()
st.sidebar.markdown("### Fixture Filters")

minimum_date = predictions["match_date"].min().date()
maximum_date = predictions["match_date"].max().date()

selected_dates = st.sidebar.date_input(
    "Date Range",
    value=(minimum_date, maximum_date),
    min_value=minimum_date,
    max_value=maximum_date,
)

all_teams = sorted(set(predictions["home_team"]) | set(predictions["away_team"]))

selected_teams = st.sidebar.multiselect(
    "Filter by Club",
    options=all_teams,
    default=all_teams,
)

filtered = predictions.copy()

if isinstance(selected_dates, (tuple, list)) and len(selected_dates) == 2:
    start_date, end_date = selected_dates
    filtered = filtered[filtered["match_date"].dt.date.between(start_date, end_date)]

if selected_teams:
    filtered = filtered[
        filtered["home_team"].isin(selected_teams) | filtered["away_team"].isin(selected_teams)
    ]
else:
    filtered = filtered.iloc[0:0]


# ============================================================
# PRIMARY TABS
# ============================================================

tab_fixtures, tab_single, tab_model_metrics = st.tabs(
    [
        "🏟️ Upcoming Fixtures",
        "🔍 Single Match Inspector",
        "📊 Test Evaluation & Confusion Matrix",
    ]
)


# ============================================================
# TAB 1: UPCOMING FIXTURES
# ============================================================

with tab_fixtures:
    if filtered.empty:
        st.warning("No fixtures match your selected filters.")
    else:
        v_col1, v_col2 = st.columns([2, 1])
        with v_col1:
            st.subheader("Upcoming Premier League Matches")
        with v_col2:
            f_view = st.radio("Display View", ["🎮 Match Cards", "📋 Table Grid"], horizontal=True)

        if f_view == "🎮 Match Cards":
            batch_size = 12
            pages = max(1, int(np.ceil(len(filtered) / batch_size)))
            p = st.selectbox("Select Page", range(1, pages + 1)) if pages > 1 else 1
            batch = filtered.iloc[(p - 1) * batch_size : min(p * batch_size, len(filtered))]

            c_left, c_right = st.columns(2)
            for i, (_, row) in enumerate(batch.iterrows()):
                tgt = c_left if i % 2 == 0 else c_right
                with tgt:
                    p_bar = render_prob_bar(
                        row["home_probability"] * 100,
                        row["draw_probability"] * 100,
                        row["away_probability"] * 100,
                    )
                    pick_str = "Home Win" if row["predicted_outcome"] == "H" else ("Away Win" if row["predicted_outcome"] == "A" else "Draw")
                    pick_color = "#10b981" if row["predicted_outcome"] == "H" else ("#f43f5e" if row["predicted_outcome"] == "A" else "#f59e0b")

                    st.markdown(
                        clean_html(
                            f"""
                            <div class="match-card">
                                <div class="match-header">
                                    <div>{get_league_badge_html('Premier League')}</div>
                                    <div class="match-date-badge">📅 {row['match_date'].strftime('%a, %d %b %Y')}</div>
                                    <div style="background: rgba(255,255,255,0.06); color: {pick_color}; padding: 2px 8px; border-radius: 6px; font-weight: 700; font-size: 0.75rem;">
                                        Pick: {pick_str} ({row['prediction_confidence']:.1%})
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
                        ),
                        unsafe_allow_html=True,
                    )

        else:
            disp_df = filtered.copy()
            disp_df["Date"] = disp_df["match_date"].dt.strftime("%d %b %Y")
            disp_df["Actual FT"] = disp_df["actual_score_str"].fillna("Pending")
            disp_df["1X2 Status"] = disp_df["is_correct"].map({True: "✓ 1X2 Hit", False: "✗ 1X2 Miss"}).fillna("Pending")
            st.dataframe(
                disp_df[
                    [
                        "Date",
                        "home_team",
                        "away_team",
                        "home_probability",
                        "draw_probability",
                        "away_probability",
                        "predicted_outcome",
                        "prediction_confidence",
                        "Actual FT",
                        "1X2 Status",
                    ]
                ].rename(
                    columns={
                        "home_team": "Home Team",
                        "away_team": "Away Team",
                        "predicted_outcome": "Pick",
                        "prediction_confidence": "Top Prob",
                    }
                ),
                width="stretch",
                hide_index=True,
                column_config={
                    "home_probability": st.column_config.ProgressColumn("Home %", format="%.1f%%", min_value=0.0, max_value=1.0),
                    "draw_probability": st.column_config.ProgressColumn("Draw %", format="%.1f%%", min_value=0.0, max_value=1.0),
                    "away_probability": st.column_config.ProgressColumn("Away %", format="%.1f%%", min_value=0.0, max_value=1.0),
                    "Top Prob": st.column_config.ProgressColumn("Confidence", format="%.1f%%", min_value=0.0, max_value=1.0),
                },
            )


# ============================================================
# TAB 2: SINGLE MATCH INSPECTOR
# ============================================================

with tab_single:
    st.subheader("🔍 Single Match Inspector")
    if not filtered.empty:
        opts = filtered.reset_index(drop=True)
        lbls = [f"{r['match_date'].strftime('%d %b %Y')} | {r['home_team']} vs {r['away_team']}" for _, r in opts.iterrows()]
        sel_idx = st.selectbox("Select Match", range(len(lbls)), format_func=lambda i: lbls[i])
        fixture = opts.iloc[sel_idx]

        st.markdown(
            clean_html(
                f"""
                <div class="match-inspector-card">
                    <div class="match-inspector-header">
                        <div>{get_league_badge_html('Premier League')}</div>
                        <div style="color: #94a3b8; font-size: 0.85rem;">📅 {fixture['match_date'].strftime('%A, %d %B %Y')}</div>
                    </div>
                    <div class="inspector-teams-row">
                        <div class="inspector-team-home">
                            <div class="inspector-team-title">{fixture['home_team']}</div>
                            <div style="font-size: 0.85rem; color: #10b981; font-weight: 600;">Home Team</div>
                        </div>
                        <div class="inspector-vs-block">
                            <div class="vs-pill" style="font-size: 1rem; padding: 6px 14px;">VS</div>
                        </div>
                        <div class="inspector-team-away">
                            <div class="inspector-team-title">{fixture['away_team']}</div>
                            <div style="font-size: 0.85rem; color: #f43f5e; font-weight: 600;">Away Team</div>
                        </div>
                    </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        p_chart = go.Figure(
            data=[
                go.Bar(
                    x=["Home Win", "Draw", "Away Win"],
                    y=[fixture["home_probability"] * 100, fixture["draw_probability"] * 100, fixture["away_probability"] * 100],
                    text=[f"{fixture['home_probability'] * 100:.1f}%", f"{fixture['draw_probability'] * 100:.1f}%", f"{fixture['away_probability'] * 100:.1f}%"],
                    textposition="outside",
                    marker_color=["#10b981", "#f59e0b", "#f43f5e"],
                )
            ]
        )
        l_chart = get_plotly_dark_layout("1X2 Outcome Distribution", height=350)
        l_chart["yaxis"]["range"] = [0, max(fixture["home_probability"], fixture["draw_probability"], fixture["away_probability"]) * 125]
        p_chart.update_layout(l_chart)
        st.plotly_chart(p_chart, width="stretch")


# ============================================================
# TAB 3: TEST EVALUATION & CONFUSION MATRIX
# ============================================================

with tab_model_metrics:
    st.subheader("📊 Independent Test Set Evaluation")
    st.caption("Chronological untouched test set metrics evaluating real predictive performance.")

    model_metrics = metrics_data.get("random_forest", {})
    baseline_metrics = metrics_data.get("training_frequency_baseline", {})
    test_matches = metrics_data.get("test_matches", 0)
    test_start = metrics_data.get("test_start", "Unknown")
    test_end = metrics_data.get("test_end", "Unknown")

    st.markdown(f"**Test Window:** `{test_start}` to `{test_end}` • `{test_matches}` Matches Evaluated")

    m_col1, m_col2, m_col3, m_col4, m_col5 = st.columns(5)
    with m_col1:
        st.markdown(clean_html(f'<div class="kpi-card"><div class="kpi-label">Accuracy</div><div class="kpi-value" style="color:#10b981;">{model_metrics.get("accuracy", 0)*100:.1f}%</div><div class="kpi-caption">Overall test acc</div></div>'), unsafe_allow_html=True)
    with m_col2:
        st.markdown(clean_html(f'<div class="kpi-card"><div class="kpi-label">Balanced Acc</div><div class="kpi-value" style="color:#38bdf8;">{model_metrics.get("balanced_accuracy", 0)*100:.1f}%</div><div class="kpi-caption">Class-balanced</div></div>'), unsafe_allow_html=True)
    with m_col3:
        st.markdown(clean_html(f'<div class="kpi-card"><div class="kpi-label">Macro F1</div><div class="kpi-value" style="color:#fbbf24;">{model_metrics.get("macro_f1", 0)*100:.1f}%</div><div class="kpi-caption">Harmonic mean</div></div>'), unsafe_allow_html=True)
    with m_col4:
        st.markdown(clean_html(f'<div class="kpi-card"><div class="kpi-label">Log Loss</div><div class="kpi-value" style="color:#cbd5e1;">{model_metrics.get("log_loss", 0):.4f}</div><div class="kpi-caption">Cross-entropy</div></div>'), unsafe_allow_html=True)
    with m_col5:
        st.markdown(clean_html(f'<div class="kpi-card"><div class="kpi-label">Brier Score</div><div class="kpi-value" style="color:#818cf8;">{model_metrics.get("multiclass_brier_score", 0):.4f}</div><div class="kpi-caption">Prob error</div></div>'), unsafe_allow_html=True)

    st.divider()

    confusion_matrix = model_metrics.get("confusion_matrix")
    if confusion_matrix:
        st.markdown("#### Historical Test Confusion Matrix")
        matrix_chart = go.Figure(
            data=go.Heatmap(
                z=confusion_matrix,
                x=["Predicted Home", "Predicted Draw", "Predicted Away"],
                y=["Actual Home", "Actual Draw", "Actual Away"],
                text=confusion_matrix,
                texttemplate="%{text}",
                colorscale=[[0, "#0f172a"], [0.4, "#0284c7"], [1, "#38bdf8"]],
            )
        )
        m_layout = get_plotly_dark_layout("Actual vs Predicted Matches", height=380)
        m_layout["yaxis"]["autorange"] = "reversed"
        matrix_chart.update_layout(m_layout)
        st.plotly_chart(matrix_chart, width="stretch")


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    clean_html(
        """
        <div style="border-top: 1px solid rgba(255, 255, 255, 0.08); margin-top: 40px; padding-top: 18px; text-align: center; color: #64748b; font-size: 0.82rem;">
            🦁 Premier League Match Predictor • 2026/27 Edition
        </div>
        """
    ),
    unsafe_allow_html=True,
)
