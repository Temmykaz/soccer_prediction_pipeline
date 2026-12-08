"""
Five-League Soccer Goal & Scoreline Prediction Dashboard (Modernized Edition)
A state-of-the-art sports analytics interface for match expectancy, scoreline probabilities,
interactive heatmaps, walk-forward model evaluation, and team form tracking.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from dashboard_ui_theme import (
    CUSTOM_CSS,
    THEME,
    LEAGUE_CONFIG,
    COMPETITION_GROUPS,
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
# CONFIGURATION & PAGE SETUP
# ============================================================

st.set_page_config(
    page_title="Goal Analytics Hub | Five-League Predictions",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Apply Modern Sports Analytics UI Theme
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

ROOT = Path(__file__).resolve().parent

# Automatically sync latest completed match results when stale (> 30 min)
if "auto_synced_once" not in st.session_state:
    _sync_info = auto_sync_actual_results_if_stale(ROOT, max_age_minutes=30)
    if _sync_info and _sync_info.get("added_rows", 0) > 0:
        st.cache_data.clear()
    st.session_state["auto_synced_once"] = True
PREDICTIONS_DIR = ROOT / "data" / "goal_prediction" / "predictions"
PREDICTIONS_FILE = PREDICTIONS_DIR / "five_league_goal_predictions_2627.csv"
SCORELINES_FILE = PREDICTIONS_DIR / "five_league_scoreline_probabilities_2627.csv"
HISTORY_FILE = ROOT / "data" / "goal_prediction" / "history" / "actual_results.csv"

TEST_RESULTS_FILE = (
    ROOT
    / "models"
    / "goal_prediction"
    / "test_evaluation"
    / "five_league_test_comparison.csv"
)

MILESTONE3_TEST_FILE = (
    ROOT
    / "data"
    / "goal_prediction"
    / "milestone3_reports"
    / "all_leagues_walkforward_test.csv"
)


# ============================================================
# LEAGUE DEFINITIONS & ORDER
# ============================================================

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
    "Premier League": "Premier League",
    "La Liga": "La Liga",
    "Bundesliga": "Bundesliga",
    "Serie A": "Serie A",
    "Ligue 1": "Ligue 1",
    "Champions League": "Champions League",
    "Europa League": "Europa League",
    "Conference League": "Conference League",
    "EFL Championship": "EFL Championship",
    "Eredivisie": "Eredivisie",
    "Primeira Liga": "Primeira Liga",
    "Belgian Pro League": "Belgian Pro League",
    "Super Lig": "Super Lig",
    "Scottish Premiership": "Scottish Premiership",
}

LEAGUE_ORDER = [
    "Champions League",
    "Europa League",
    "Conference League",
    "Premier League",
    "La Liga",
    "Bundesliga",
    "Serie A",
    "Ligue 1",
    "EFL Championship",
    "Eredivisie",
    "Primeira Liga",
    "Belgian Pro League",
    "Super Lig",
    "Scottish Premiership",
]


# ============================================================
# DATA CACHING & LOADERS
# ============================================================

@st.cache_data
def load_predictions():
    df = pd.read_csv(PREDICTIONS_FILE)
    df["match_date"] = pd.to_datetime(df["match_date"], errors="coerce")
    df["league_display"] = df["league"].map(LEAGUE_NAMES).fillna(df["league"])
    return df


@st.cache_data
def load_scorelines():
    df = pd.read_csv(SCORELINES_FILE)
    df["match_date"] = pd.to_datetime(df["match_date"], errors="coerce")
    df["league_display"] = df["league"].map(LEAGUE_NAMES).fillna(df["league"])
    return df


@st.cache_data
def load_test_results():
    if TEST_RESULTS_FILE.exists():
        return pd.read_csv(TEST_RESULTS_FILE)
    return None


@st.cache_data
def load_milestone3_results():
    if MILESTONE3_TEST_FILE.exists():
        return pd.read_csv(MILESTONE3_TEST_FILE)
    return None


@st.cache_data
def load_actual_results():
    if not HISTORY_FILE.exists():
        raise FileNotFoundError(f"Historical results file not found: {HISTORY_FILE}")

    df = pd.read_csv(HISTORY_FILE)
    required = [
        "league",
        "match_date",
        "home_team",
        "away_team",
        "actual_home_goals",
        "actual_away_goals",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing historical results columns: {missing}")

    df["match_date"] = pd.to_datetime(df["match_date"], errors="coerce").dt.normalize()
    df["actual_home_goals"] = pd.to_numeric(df["actual_home_goals"], errors="coerce")
    df["actual_away_goals"] = pd.to_numeric(df["actual_away_goals"], errors="coerce")
    df = df.dropna(
        subset=[
            "match_date",
            "home_team",
            "away_team",
            "actual_home_goals",
            "actual_away_goals",
        ]
    ).copy()
    df["home_team"] = df["home_team"].astype(str).str.strip()
    df["away_team"] = df["away_team"].astype(str).str.strip()
    return df


def get_last_five_matches(history, league, team, fixture_date):
    league_aliases = {
        "epl": "premier league",
        "premier league": "premier league",
        "laliga": "la liga",
        "la liga": "la liga",
        "bundesliga": "bundesliga",
        "serie_a": "serie a",
        "serie a": "serie a",
        "ligue_1": "ligue 1",
        "ligue 1": "ligue 1",
    }
    league_key = str(league).strip().lower()
    league_key = league_aliases.get(league_key, league_key)

    history = history.copy()
    history["_league_key"] = history["league"].astype(str).str.strip().str.lower()
    history = history[history["_league_key"] == league_key]

    fixture_date = pd.to_datetime(fixture_date).normalize()
    team_key = str(team).strip().casefold()

    matches = history[
        (history["match_date"] < fixture_date)
        & (
            history["home_team"].str.casefold().eq(team_key)
            | history["away_team"].str.casefold().eq(team_key)
        )
    ].sort_values("match_date", ascending=False).head(5)

    results = []
    for _, match in matches.iterrows():
        is_home = match["home_team"].strip().casefold() == team_key
        if is_home:
            opponent = match["away_team"]
            goals_for = int(match["actual_home_goals"])
            goals_against = int(match["actual_away_goals"])
            venue = "Home"
        else:
            opponent = match["home_team"]
            goals_for = int(match["actual_away_goals"])
            goals_against = int(match["actual_home_goals"])
            venue = "Away"

        if goals_for > goals_against:
            result = "W"
        elif goals_for < goals_against:
            result = "L"
        else:
            result = "D"

        results.append({
            "Date": match["match_date"].strftime("%d %b %Y"),
            "Opponent": opponent,
            "Venue": venue,
            "Score": f"{goals_for}-{goals_against}",
            "Result": result,
            "Goals For": goals_for,
            "Goals Against": goals_against,
        })

    return pd.DataFrame(
        results,
        columns=[
            "Date",
            "Opponent",
            "Venue",
            "Score",
            "Result",
            "Goals For",
            "Goals Against",
        ],
    )


# ============================================================
# FILE VALIDATION & INGESTION
# ============================================================

if not PREDICTIONS_FILE.exists() or not SCORELINES_FILE.exists():
    st.error("Prediction data files not found. Check project data paths.")
    st.stop()

try:
    predictions = load_predictions()
    scorelines = load_scorelines()
    actual_results = load_actual_results()
    test_results = load_test_results()
    milestone3_results = load_milestone3_results()
except Exception as exc:
    st.error(f"Error loading prediction datasets: {exc}")
    st.stop()

predictions["fixture_id"] = (
    predictions["match_date"].dt.strftime("%Y-%m-%d")
    + "|"
    + predictions["league_display"].astype(str)
    + "|"
    + predictions["home_team"].astype(str)
    + "|"
    + predictions["away_team"].astype(str)
)

predictions["total_xg"] = predictions["expected_home_goals"] + predictions["expected_away_goals"]
predictions = merge_actual_results(predictions, actual_results)
predictions = predictions.sort_values(["match_date", "league_display", "home_team"]).reset_index(drop=True)


# ============================================================
# SIDEBAR FILTERS
# ============================================================

st.sidebar.markdown(
    clean_html(
        """
        <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 15px;">
            <span style="font-size: 1.8rem;">⚽</span>
            <div>
                <div style="font-size: 1.15rem; font-weight: 800; color: #f8fafc; letter-spacing: -0.02em;">Goal Analytics</div>
                <div style="font-size: 0.75rem; color: #38bdf8; font-weight: 600;">2026/27 SEASON</div>
            </div>
        </div>
        """
    ),
    unsafe_allow_html=True,
)

st.sidebar.markdown("### Match Filters")

comp_group = st.sidebar.selectbox(
    "Competition Tier",
    ["All Competitions"] + list(COMPETITION_GROUPS.keys()),
    index=0,
)

if comp_group == "All Competitions":
    group_leagues = LEAGUE_ORDER
else:
    group_leagues = COMPETITION_GROUPS[comp_group]

available_leagues = [l for l in group_leagues if l in predictions["league_display"].unique()]

selected_league = st.sidebar.selectbox(
    "Competition Filter",
    ["All in Tier"] + available_leagues,
    index=0,
)

filtered = predictions[predictions["league_display"].isin(group_leagues)].copy()
if selected_league != "All in Tier":
    filtered = filtered[filtered["league_display"] == selected_league]

# Date Range Filter
if not filtered.empty:
    min_date = filtered["match_date"].min().date()
    max_date = filtered["match_date"].max().date()

    date_range = st.sidebar.date_input(
        "Match Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )

    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        start_d, end_d = date_range
        filtered = filtered[
            (filtered["match_date"].dt.date >= start_d)
            & (filtered["match_date"].dt.date <= end_d)
        ]

# Search Filter
team_search = st.sidebar.text_input("🔍 Search Club", placeholder="e.g. Arsenal, Real Madrid...")
if team_search.strip():
    mask = (
        filtered["home_team"].str.contains(team_search, case=False, na=False)
        | filtered["away_team"].str.contains(team_search, case=False, na=False)
    )
    filtered = filtered[mask]

# Smart Quick-Filter Chips
st.sidebar.markdown("### Match Type Preset")
preset_filter = st.sidebar.radio(
    "Filter by Match Profile",
    [
        "All Fixtures",
        "High Confidence (>50% Win)",
        "Goal Fests (Total xG > 3.0)",
        "Defensive Clashes (Total xG < 2.2)",
        "Close Battles (Draw Prob > 28%)",
    ],
    index=0,
)

if preset_filter == "High Confidence (>50% Win)":
    filtered = filtered[(filtered["home_probability"] >= 0.50) | (filtered["away_probability"] >= 0.50)]
elif preset_filter == "Goal Fests (Total xG > 3.0)":
    filtered = filtered[filtered["total_xg"] >= 3.0]
elif preset_filter == "Defensive Clashes (Total xG < 2.2)":
    filtered = filtered[filtered["total_xg"] <= 2.2]
elif preset_filter == "Close Battles (Draw Prob > 28%)":
    filtered = filtered[filtered["draw_probability"] >= 0.28]

st.sidebar.divider()

render_sync_sidebar_widget(ROOT)

# Model Info in Sidebar
st.sidebar.markdown(
    clean_html("""
    <div style="background: rgba(255, 255, 255, 0.03); border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 10px; padding: 12px;">
        <div style="font-size: 0.75rem; text-transform: uppercase; color: #94a3b8; font-weight: 700;">Engine Info</div>
        <div style="font-size: 0.82rem; color: #e2e8f0; margin-top: 4px;">Five independent Poisson & Dixon-Coles goal expectation models with walk-forward temperature calibration.</div>
    </div>
    """),
    unsafe_allow_html=True,
)


# ============================================================
# HERO HEADER & STATS BANNER
# ============================================================

st.markdown(
    clean_html(f"""
    <div class="hero-banner">
        <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 15px;">
            <div>
                <h1 class="hero-title">⚽ Multi-Competition Goal Intelligence Hub</h1>
                <div class="hero-subtitle">
                    Advanced statistical expected goals (xG), full scoreline joint distributions &amp; 1X2 probabilities across UEFA European Cups and 11 Domestic Leagues | 2026/27 Season
                </div>
            </div>
            <div style="display: flex; gap: 10px; align-items: center;">
                <span style="background: rgba(56, 189, 248, 0.15); border: 1px solid rgba(56, 189, 248, 0.35); color: #38bdf8; padding: 6px 14px; border-radius: 20px; font-size: 0.82rem; font-weight: 700;">
                    LIVE SYNCED
                </span>
                <span style="background: rgba(16, 185, 129, 0.15); border: 1px solid rgba(16, 185, 129, 0.35); color: #34d399; padding: 6px 14px; border-radius: 20px; font-size: 0.82rem; font-weight: 700;">
                    14 COMPETITIONS
                </span>
            </div>
        </div>
    </div>
    """),
    unsafe_allow_html=True,
)

if filtered.empty:
    st.warning("No fixtures match your current filter criteria. Adjust your search or league selection.")
    st.stop()


# ============================================================
# TOP KPI METRIC CARDS
# ============================================================

total_fixtures = len(filtered)
total_leagues = filtered["league_display"].nunique()
avg_home_xg = filtered["expected_home_goals"].mean()
avg_away_xg = filtered["expected_away_goals"].mean()
avg_total_xg = filtered["total_xg"].mean()

k1, k2, k3, k4, k5 = st.columns(5)

with k1:
    st.markdown(
        clean_html(f"""
        <div class="kpi-card">
            <div class="kpi-label">Filtered Matches</div>
            <div class="kpi-value">{total_fixtures:,}</div>
            <div class="kpi-caption">Upcoming 2026/27 fixtures</div>
        </div>
        """),
        unsafe_allow_html=True,
    )

with k2:
    st.markdown(
        clean_html(f"""
        <div class="kpi-card">
            <div class="kpi-label">Leagues Active</div>
            <div class="kpi-value" style="color: #38bdf8;">{total_leagues}</div>
            <div class="kpi-caption">{selected_league}</div>
        </div>
        """),
        unsafe_allow_html=True,
    )

with k3:
    st.markdown(
        clean_html(f"""
        <div class="kpi-card">
            <div class="kpi-label">Avg Home xG</div>
            <div class="kpi-value" style="color: #10b981;">{avg_home_xg:.2f}</div>
            <div class="kpi-caption">Home goal expectancy</div>
        </div>
        """),
        unsafe_allow_html=True,
    )

with k4:
    st.markdown(
        clean_html(f"""
        <div class="kpi-card">
            <div class="kpi-label">Avg Away xG</div>
            <div class="kpi-value" style="color: #f43f5e;">{avg_away_xg:.2f}</div>
            <div class="kpi-caption">Away goal expectancy</div>
        </div>
        """),
        unsafe_allow_html=True,
    )

with k5:
    st.markdown(
        clean_html(f"""
        <div class="kpi-card">
            <div class="kpi-label">Avg Match Total xG</div>
            <div class="kpi-value" style="color: #fbbf24;">{avg_total_xg:.2f}</div>
            <div class="kpi-caption">Combined goal line</div>
        </div>
        """),
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)


# ============================================================
# PRIMARY DASHBOARD TABS
# ============================================================

tab_fixtures, tab_deep_dive, tab_actuals, tab_leagues, tab_eval, tab_methodology = st.tabs(
    [
        "🏟️ Fixture Match Center",
        "🔬 Deep Dive & Heatmap",
        "✅ Actual vs. Predicted Results",
        "🏆 League Macro Dynamics",
        "📊 Model Benchmarks & Validation",
        "📘 Architecture & Methodology",
    ]
)


# ============================================================
# TAB 1: FIXTURE MATCH CENTER
# ============================================================

with tab_fixtures:
    col_ctrl1, col_ctrl2 = st.columns([2, 1])
    with col_ctrl1:
        st.subheader("Upcoming Fixture Forecasts")
        st.caption("Visual match predictions with outcome splits, expected scorelines, and goal expectations.")
    with col_ctrl2:
        view_mode = st.radio(
            "Display View",
            ["🎮 Modern Match Cards", "📋 Compact Data Grid"],
            horizontal=True,
        )

    if view_mode == "🎮 Modern Match Cards":
        # Pagination to ensure lightning performance
        matches_per_page = 12
        total_pages = max(1, int(np.ceil(len(filtered) / matches_per_page)))

        if total_pages > 1:
            page = st.selectbox(
                f"Page (showing {len(filtered)} matches across {total_pages} pages)",
                options=range(1, total_pages + 1),
                format_func=lambda p: f"Page {p} of {total_pages} ({min((p-1)*matches_per_page+1, len(filtered))} - {min(p*matches_per_page, len(filtered))})",
            )
        else:
            page = 1

        start_idx = (page - 1) * matches_per_page
        end_idx = min(start_idx + matches_per_page, len(filtered))
        current_batch = filtered.iloc[start_idx:end_idx]

        # Render modern cards in 2 columns
        grid_col1, grid_col2 = st.columns(2)

        for idx, (_, row) in enumerate(current_batch.iterrows()):
            target_col = grid_col1 if idx % 2 == 0 else grid_col2
            with target_col:
                league_badge = get_league_badge_html(row["league_display"])
                h_prob = row["home_probability"] * 100
                d_prob = row["draw_probability"] * 100
                a_prob = row["away_probability"] * 100
                prob_bar_html = render_prob_bar(h_prob, d_prob, a_prob)

                # Get quick score chips
                top_score = row.get("most_likely_score", "-")
                top_prob = row.get("most_likely_score_probability", 0) * 100
                sec_score = row.get("second_most_likely_score", "-")
                sec_prob = row.get("second_score_probability", 0) * 100
                third_score = row.get("third_most_likely_score", "-")
                third_prob = row.get("third_score_probability", 0) * 100
                actual_badge_html = render_actual_result_badge(row)

                total_xg_val = row["total_xg"]
                xg_badge = "🔥 High Scoring" if total_xg_val >= 3.0 else ("🛡️ Defensive" if total_xg_val <= 2.2 else "⚖️ Balanced")

                card_html = f"""
                <div class="match-card">
                    <div class="match-header">
                        <div>{league_badge}</div>
                        <div class="match-date-badge">📅 {row['match_date'].strftime('%a, %d %b %Y')}</div>
                        <div style="font-size: 0.75rem; color: #38bdf8; font-weight: 600;">{xg_badge}</div>
                    </div>
                    <div class="match-teams-row">
                        <div class="team-block home">
                            <div class="team-title">{row['home_team']}</div>
                            <div class="team-xg">xG: {row['expected_home_goals']:.2f}</div>
                        </div>
                        <div class="vs-pill">VS</div>
                        <div class="team-block away">
                            <div class="team-title">{row['away_team']}</div>
                            <div class="team-xg">xG: {row['expected_away_goals']:.2f}</div>
                        </div>
                    </div>
                    {prob_bar_html}
                    <div class="score-chips-row">
                        <span style="font-size: 0.75rem; color: #94a3b8; font-weight: 600;">Top Scores:</span>
                        <span class="score-chip top">{top_score} ({top_prob:.1f}%)</span>
                        <span class="score-chip">{sec_score} ({sec_prob:.1f}%)</span>
                        <span class="score-chip">{third_score} ({third_prob:.1f}%)</span>
                    </div>
                    {actual_badge_html}
                </div>
                """
                st.markdown(clean_html(card_html), unsafe_allow_html=True)

    else:
        # Compact Data Grid View
        table_df = filtered.copy()
        table_df["Date"] = table_df["match_date"].dt.strftime("%Y-%m-%d")
        table_df["xG Split"] = (
            table_df["expected_home_goals"].round(2).astype(str)
            + " - "
            + table_df["expected_away_goals"].round(2).astype(str)
        )
        table_df["Home Win %"] = table_df["home_probability"]
        table_df["Draw %"] = table_df["draw_probability"]
        table_df["Away Win %"] = table_df["away_probability"]
        table_df["Total xG"] = table_df["total_xg"]
        table_df["1X2 Pick"] = table_df["predicted_outcome"]
        table_df["Actual FT"] = table_df["actual_score_str"].fillna("Pending")
        table_df["1X2 Status"] = table_df["is_correct"].map({True: "✓ 1X2 Hit", False: "✗ 1X2 Miss"}).fillna("Pending")

        view_cols = [
            "Date",
            "league_display",
            "home_team",
            "away_team",
            "xG Split",
            "Total xG",
            "Home Win %",
            "Draw %",
            "Away Win %",
            "1X2 Pick",
            "most_likely_score",
            "Actual FT",
            "1X2 Status",
        ]

        st.dataframe(
            table_df[view_cols].rename(
                columns={
                    "league_display": "League",
                    "home_team": "Home",
                    "away_team": "Away",
                    "most_likely_score": "Top Score",
                }
            ),
            width="stretch",
            hide_index=True,
            column_config={
                "Home Win %": st.column_config.ProgressColumn(
                    "Home Win %",
                    format="%.1f%%",
                    min_value=0.0,
                    max_value=1.0,
                ),
                "Draw %": st.column_config.ProgressColumn(
                    "Draw %",
                    format="%.1f%%",
                    min_value=0.0,
                    max_value=1.0,
                ),
                "Away Win %": st.column_config.ProgressColumn(
                    "Away Win %",
                    format="%.1f%%",
                    min_value=0.0,
                    max_value=1.0,
                ),
                "Total xG": st.column_config.NumberColumn(
                    "Total xG",
                    format="%.2f",
                ),
            },
        )

    # Download Button
    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
    st.download_button(
        label="📥 Export Current Filtered Predictions (CSV)",
        data=filtered.drop(columns=["fixture_id"], errors="ignore").to_csv(index=False).encode("utf-8"),
        file_name="filtered_goal_predictions_2026_27.csv",
        mime="text/csv",
    )


# ============================================================
# TAB 2: DEEP DIVE & SCORELINE HEATMAP
# ============================================================

with tab_deep_dive:
    st.subheader("🔬 Single Fixture Deep-Dive Intelligence")
    st.caption("Inspect exact joint scoreline probabilities, Both Teams To Score (BTTS), Over/Under lines, and recent team form.")

    # Fixture selector
    fixture_ids = filtered["fixture_id"].tolist()
    labels = {
        row["fixture_id"]: f"{row['match_date'].strftime('%Y-%m-%d')} | {row['league_display']} | {row['home_team']} vs {row['away_team']}"
        for _, row in filtered.iterrows()
    }

    selected_id = st.selectbox(
        "Choose Match to Analyze",
        fixture_ids,
        format_func=lambda val: labels[val],
    )

    selected = filtered[filtered["fixture_id"] == selected_id].iloc[0]

    # Find scorelines for this fixture
    fixture_scores = scorelines[
        (scorelines["league_display"] == selected["league_display"])
        & (scorelines["match_date"] == selected["match_date"])
        & (scorelines["home_team"] == selected["home_team"])
        & (scorelines["away_team"] == selected["away_team"])
    ].copy()

    # Derived Analytics: BTTS, Over/Under
    if not fixture_scores.empty:
        btts_pct = (
            fixture_scores[(fixture_scores["home_goals"] > 0) & (fixture_scores["away_goals"] > 0)][
                "probability"
            ].sum()
            * 100
        )
        over_15 = (
            fixture_scores[(fixture_scores["home_goals"] + fixture_scores["away_goals"]) > 1.5][
                "probability"
            ].sum()
            * 100
        )
        over_25 = (
            fixture_scores[(fixture_scores["home_goals"] + fixture_scores["away_goals"]) > 2.5][
                "probability"
            ].sum()
            * 100
        )
        over_35 = (
            fixture_scores[(fixture_scores["home_goals"] + fixture_scores["away_goals"]) > 3.5][
                "probability"
            ].sum()
            * 100
        )
    else:
        btts_pct = 50.0
        over_15, over_25, over_35 = 75.0, 52.0, 28.0

    # Header Card
    l_badge = get_league_badge_html(selected["league_display"])
    st.markdown(
        clean_html(f"""
        <div class="match-inspector-card">
            <div class="match-inspector-header">
                <div>{l_badge}</div>
                <div style="color: #94a3b8; font-size: 0.85rem; font-weight: 500;">📅 {selected['match_date'].strftime('%A, %d %B %Y')}</div>
                <div style="background: rgba(56, 189, 248, 0.12); color: #38bdf8; padding: 3px 10px; border-radius: 12px; font-size: 0.75rem; font-weight: 700;">
                    MODEL: {selected.get('goal_model', 'PoissonRegressor')}
                </div>
            </div>
            <div class="inspector-teams-row">
                <div class="inspector-team-home">
                    <div class="inspector-team-title">{selected['home_team']}</div>
                    <div style="font-size: 0.85rem; color: #10b981; font-weight: 600;">HOME • Exp. Goals: {selected['expected_home_goals']:.2f}</div>
                </div>
                <div class="inspector-vs-block">
                    <div class="inspector-xg-score">
                        {selected['expected_home_goals']:.2f} <span style="color: #94a3b8; font-size: 1.1rem;">xG</span> {selected['expected_away_goals']:.2f}
                    </div>
                    <div style="font-size: 0.8rem; color: #94a3b8;">Expected Combined Goals: {selected['total_xg']:.2f}</div>
                </div>
                <div class="inspector-team-away">
                    <div class="inspector-team-title">{selected['away_team']}</div>
                    <div style="font-size: 0.85rem; color: #f43f5e; font-weight: 600;">AWAY • Exp. Goals: {selected['expected_away_goals']:.2f}</div>
                </div>
            </div>
        </div>
        """),
        unsafe_allow_html=True,
    )

    # Key Probability Row
    kp1, kp2, kp3, kp4 = st.columns(4)
    with kp1:
        st.markdown(
            clean_html(f"""
            <div class="kpi-card">
                <div class="kpi-label">Top Scoreline</div>
                <div class="kpi-value" style="color: #34d399;">{selected['most_likely_score']}</div>
                <div class="kpi-caption">Prob: {selected.get('most_likely_score_probability', 0)*100:.1f}%</div>
            </div>
            """),
            unsafe_allow_html=True,
        )
    with kp2:
        st.markdown(
            clean_html(f"""
            <div class="kpi-card">
                <div class="kpi-label">Both Teams To Score</div>
                <div class="kpi-value" style="color: {'#10b981' if btts_pct >= 50 else '#f59e0b'};">{btts_pct:.1f}%</div>
                <div class="kpi-caption">{'BTTS Favored' if btts_pct >= 50 else 'Clean Sheet Likelihood High'}</div>
            </div>
            """),
            unsafe_allow_html=True,
        )
    with kp3:
        st.markdown(
            clean_html(f"""
            <div class="kpi-card">
                <div class="kpi-label">Over 2.5 Goals</div>
                <div class="kpi-value" style="color: {'#38bdf8' if over_25 >= 50 else '#94a3b8'};">{over_25:.1f}%</div>
                <div class="kpi-caption">Under 2.5: {100 - over_25:.1f}%</div>
            </div>
            """),
            unsafe_allow_html=True,
        )
    with kp4:
        st.markdown(
            clean_html(f"""
            <div class="kpi-card">
                <div class="kpi-label">Outcome Lean</div>
                <div class="kpi-value" style="font-size: 1.45rem; color: #f8fafc;">
                    {'Home Win' if selected['home_probability'] > max(selected['draw_probability'], selected['away_probability']) else ('Away Win' if selected['away_probability'] > selected['draw_probability'] else 'Draw')}
                </div>
                <div class="kpi-caption">H: {selected['home_probability']*100:.1f}% | D: {selected['draw_probability']*100:.1f}% | A: {selected['away_probability']*100:.1f}%</div>
            </div>
            """),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)

    # 2 Column layout: Outcome Bar & Goal Market Gauges
    c_left, c_right = st.columns([1, 1])

    with c_left:
        st.markdown("#### 📊 Match Outcome Probabilities")
        outcome_df = pd.DataFrame({
            "Outcome": ["Home Win", "Draw", "Away Win"],
            "Probability": [
                selected["home_probability"] * 100,
                selected["draw_probability"] * 100,
                selected["away_probability"] * 100,
            ],
            "Color": ["#10b981", "#f59e0b", "#f43f5e"]
        })

        fig_out = px.bar(
            outcome_df,
            x="Outcome",
            y="Probability",
            text="Probability",
            color="Outcome",
            color_discrete_map={
                "Home Win": "#10b981",
                "Draw": "#f59e0b",
                "Away Win": "#f43f5e"
            }
        )
        fig_out.update_traces(
            texttemplate="%{y:.1f}%",
            textposition="outside",
            marker_line_color="rgba(255,255,255,0.2)",
            marker_line_width=1.5,
        )
        layout = get_plotly_dark_layout("Win/Draw/Win Distribution", height=320)
        layout["yaxis"]["range"] = [0, max(outcome_df["Probability"]) * 1.25]
        layout["showlegend"] = False
        fig_out.update_layout(layout)
        st.plotly_chart(fig_out, width="stretch")

    with c_right:
        st.markdown("#### ⚽ Over/Under Goal Line Breakdown")
        goal_lines_df = pd.DataFrame({
            "Market": ["Over 1.5", "Over 2.5", "Over 3.5", "BTTS Yes"],
            "Probability": [over_15, over_25, over_35, btts_pct]
        })
        fig_gl = px.bar(
            goal_lines_df,
            x="Probability",
            y="Market",
            orientation="h",
            text="Probability",
            color="Probability",
            color_continuous_scale=["#3b82f6", "#06b6d4", "#10b981"]
        )
        fig_gl.update_traces(
            texttemplate="%{x:.1f}%",
            textposition="inside",
        )
        layout_gl = get_plotly_dark_layout("Goal Line Probability Estimations", height=320)
        layout_gl["xaxis"]["range"] = [0, 100]
        layout_gl["coloraxis_showscale"] = False
        fig_gl.update_layout(layout_gl)
        st.plotly_chart(fig_gl, width="stretch")

    st.divider()

    # Scoreline Heatmap
    st.markdown("#### 🎯 Scoreline Probability Matrix (0 - 6 Goals)")
    st.caption("Joint Poisson probability of exact final scoreline. Hover each cell to inspect exact percentage.")

    if not fixture_scores.empty:
        # Pivot table
        matrix = fixture_scores.pivot_table(
            index="home_goals",
            columns="away_goals",
            values="probability",
            aggfunc="sum",
            fill_value=0.0,
        )
        matrix = matrix.sort_index(ascending=True).sort_index(axis=1, ascending=True)

        # Slice to max 6 goals for readability
        max_g = min(6, matrix.shape[0] - 1)
        matrix = matrix.loc[0:max_g, 0:max_g]

        z_values = matrix.values * 100

        # Annotations text
        text_annot = []
        for row_vals in z_values:
            text_row = []
            for val in row_vals:
                text_row.append(f"{val:.1f}%" if val >= 1.0 else "")
            text_annot.append(text_row)

        fig_heat = go.Figure(
            data=go.Heatmap(
                z=z_values,
                x=[f"Away {i}" for i in matrix.columns],
                y=[f"Home {i}" for i in matrix.index],
                text=text_annot,
                texttemplate="%{text}",
                textfont={"size": 11, "family": "Fira Code, monospace", "color": "#ffffff"},
                colorscale=[
                    [0.0, "#0f172a"],
                    [0.15, "#1e293b"],
                    [0.35, "#0369a1"],
                    [0.6, "#0284c7"],
                    [0.8, "#d97706"],
                    [1.0, "#f59e0b"]
                ],
                colorbar=dict(
                    title=dict(text="Prob (%)", font=dict(color="#cbd5e1", size=11)),
                    tickfont=dict(color="#94a3b8", size=10),
                ),
                hovertemplate="<b>%{y}</b> - <b>%{x}</b><br>Probability: <b>%{z:.2f}%</b><extra></extra>",
            )
        )

        heat_layout = get_plotly_dark_layout("Exact Scoreline Heatmap", height=440)
        heat_layout["yaxis"]["autorange"] = "reversed"  # 0 at top
        fig_heat.update_layout(heat_layout)
        st.plotly_chart(fig_heat, width="stretch")

        # Top 10 Ranked Scorelines Table
        st.markdown("##### 🏆 Top 10 Most Probable Exact Scorelines")
        top_10_scores = fixture_scores.nlargest(10, "probability").copy()
        top_10_scores["Probability %"] = top_10_scores["probability"] * 100
        top_10_scores["Rank"] = range(1, len(top_10_scores) + 1)
        top_10_scores["Scoreline"] = (
            selected["home_team"] + " " + top_10_scores["scoreline"] + " " + selected["away_team"]
        )

        st.dataframe(
            top_10_scores[["Rank", "Scoreline", "Probability %"]],
            width="stretch",
            hide_index=True,
            column_config={
                "Probability %": st.column_config.ProgressColumn(
                    "Probability %",
                    format="%.2f%%",
                    min_value=0.0,
                    max_value=float(top_10_scores["Probability %"].max()) * 1.2,
                )
            },
        )
    else:
        st.info("Scoreline joint distribution matrix is not available for this specific fixture.")

    st.divider()

    # Last 5 Matches Form Tracker
    st.markdown("#### 📅 Recent Form & Head-to-Head History")
    st.caption("Matches played prior to this fixture date in the historical database.")

    h_form = get_last_five_matches(
        actual_results,
        selected["league_display"],
        selected["home_team"],
        selected["match_date"],
    )
    a_form = get_last_five_matches(
        actual_results,
        selected["league_display"],
        selected["away_team"],
        selected["match_date"],
    )

    f_col1, f_col2 = st.columns(2)
    with f_col1:
        st.markdown(f"**{selected['home_team']} (Last 5)**")
        if not h_form.empty:
            st.markdown(
                f'<div style="margin-bottom: 8px;">Form: {render_form_badges(h_form)}</div>',
                unsafe_allow_html=True,
            )
            st.dataframe(h_form, width="stretch", hide_index=True)
        else:
            st.info("No prior completed matches recorded.")

    with f_col2:
        st.markdown(f"**{selected['away_team']} (Last 5)**")
        if not a_form.empty:
            st.markdown(
                f'<div style="margin-bottom: 8px;">Form: {render_form_badges(a_form)}</div>',
                unsafe_allow_html=True,
            )
            st.dataframe(a_form, width="stretch", hide_index=True)
        else:
            st.info("No prior completed matches recorded.")


# ============================================================
# TAB: ACTUAL VS. PREDICTED RESULTS AUDIT
# ============================================================

with tab_actuals:
    st.subheader("✅ Actual vs. Predicted Match Results")
    st.caption("Inspect completed matches side-by-side: predicted xG & outcome lean vs. actual full-time scoreline.")

    # 1) Check if any upcoming 2026/27 predictions have matched actuals yet
    played_upcoming = predictions[predictions["actual_score_str"].notna()].copy()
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
        st.info("No 2026/27 scheduled fixtures have been played/recorded in `actual_results.csv` yet. Click '🔄 Sync Live Match Results' in the sidebar to download latest results.")

    test_preds_df = load_test_predictions_all_leagues(ROOT)
    if test_preds_df.empty:
        st.warning("No out-of-sample test prediction files found in `models/goal_prediction/test_evaluation/`.")
    else:
        af1, af2, af3 = st.columns([1.2, 1.2, 1.0])
        with af1:
            a_leagues = ["All Leagues"] + sorted(test_preds_df["league_display"].unique().tolist())
            sel_a_league = st.selectbox("Audit League", a_leagues, key="audit_league")
        with af2:
            sel_a_team = st.text_input("Filter Club (Audit)", placeholder="e.g. Arsenal, Bayern...", key="audit_team")
        with af3:
            sel_a_status = st.selectbox("Outcome Status", ["All", "✓ Hits Only", "✗ Misses Only"], key="audit_status")

        audit_view = test_preds_df.copy()
        if sel_a_league != "All Leagues":
            audit_view = audit_view[audit_view["league_display"] == sel_a_league]
        if sel_a_team.strip():
            q_t = sel_a_team.strip()
            audit_view = audit_view[
                audit_view["home_team"].str.contains(q_t, case=False, na=False)
                | audit_view["away_team"].str.contains(q_t, case=False, na=False)
            ]
        if sel_a_status == "✓ Hits Only":
            audit_view = audit_view[audit_view["is_correct"] == True]
        elif sel_a_status == "✗ Misses Only":
            audit_view = audit_view[audit_view["is_correct"] == False]

        # Summary KPIs
        ak1, ak2, ak3, ak4 = st.columns(4)
        total_eval = len(audit_view)
        hit_pct = (audit_view["is_correct"].mean() * 100) if total_eval > 0 else 0.0
        mae_tot = audit_view["total_goal_error"].mean() if total_eval > 0 else 0.0
        avg_pred_xg = (audit_view["pred_home_xg"] + audit_view["pred_away_xg"]).mean() if total_eval > 0 else 0.0
        avg_act_g = (audit_view["actual_home_goals"] + audit_view["actual_away_goals"]).mean() if total_eval > 0 else 0.0

        with ak1:
            st.markdown(clean_html(f'<div class="kpi-card"><div class="kpi-label">Evaluated Matches</div><div class="kpi-value">{total_eval:,}</div><div class="kpi-caption">Out-of-sample test set</div></div>'), unsafe_allow_html=True)
        with ak2:
            st.markdown(clean_html(f'<div class="kpi-card"><div class="kpi-label">Outcome Hit Rate</div><div class="kpi-value" style="color:#10b981;">{hit_pct:.1f}%</div><div class="kpi-caption">1X2 lean accuracy</div></div>'), unsafe_allow_html=True)
        with ak3:
            st.markdown(clean_html(f'<div class="kpi-card"><div class="kpi-label">Total Goals MAE</div><div class="kpi-value" style="color:#38bdf8;">{mae_tot:.2f}</div><div class="kpi-caption">Avg total goal diff</div></div>'), unsafe_allow_html=True)
        with ak4:
            st.markdown(clean_html(f'<div class="kpi-card"><div class="kpi-label">Pred xG vs Actual</div><div class="kpi-value" style="color:#fbbf24; font-size:1.35rem;">{avg_pred_xg:.2f} / {avg_act_g:.2f}</div><div class="kpi-caption">Avg goals per match</div></div>'), unsafe_allow_html=True)

        st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)

        audit_mode = st.radio("Audit Display", ["🎮 Match Cards", "📋 Comparison Table"], horizontal=True, key="audit_mode")
        if audit_mode == "🎮 Match Cards":
            a_page_size = 10
            a_pages = max(1, int(np.ceil(len(audit_view) / a_page_size)))
            a_page = st.selectbox("Audit Page", range(1, a_pages + 1), key="audit_page") if a_pages > 1 else 1
            a_batch = audit_view.iloc[(a_page - 1) * a_page_size : min(a_page * a_page_size, len(audit_view))]

            ac_left, ac_right = st.columns(2)
            for idx, (_, arow) in enumerate(a_batch.iterrows()):
                target_c = ac_left if idx % 2 == 0 else ac_right
                with target_c:
                    al_badge = get_league_badge_html(arow["league_display"])
                    status_pill = '<span class="hit-badge">✓ HIT</span>' if arow["is_correct"] else '<span class="miss-badge">✗ MISS</span>'
                    act_h = int(arow["actual_home_goals"])
                    act_a = int(arow["actual_away_goals"])
                    a_card = f"""
                    <div class="match-card">
                        <div class="match-header">
                            <div>{al_badge}</div>
                            <div class="match-date-badge">📅 {arow['match_date'].strftime('%a, %d %b %Y')}</div>
                            <div>{status_pill}</div>
                        </div>
                        <div class="match-teams-row">
                            <div class="team-block home">
                                <div class="team-title">{arow['home_team']}</div>
                                <div class="team-xg">Pred xG: {arow['pred_home_xg']:.2f}</div>
                            </div>
                            <div class="vs-pill" style="font-size: 1rem; color: #f8fafc; padding: 5px 12px;">{act_h} - {act_a}</div>
                            <div class="team-block away">
                                <div class="team-title">{arow['away_team']}</div>
                                <div class="team-xg">Pred xG: {arow['pred_away_xg']:.2f}</div>
                            </div>
                        </div>
                        <div class="actual-result-row">
                            <span class="actual-score-badge">Predicted Lean: {arow['predicted_lean']}</span>
                            <span class="actual-score-badge">Actual Result: {arow['actual_result']}</span>
                        </div>
                    </div>
                    """
                    st.markdown(clean_html(a_card), unsafe_allow_html=True)
        else:
            disp_audit = audit_view.copy()
            disp_audit["Date"] = disp_audit["match_date"].dt.strftime("%Y-%m-%d")
            disp_audit["Predicted xG"] = disp_audit["pred_home_xg"].round(2).astype(str) + " - " + disp_audit["pred_away_xg"].round(2).astype(str)
            disp_audit["Actual FT"] = disp_audit["actual_home_goals"].astype(int).astype(str) + " - " + disp_audit["actual_away_goals"].astype(int).astype(str)
            disp_audit["Hit/Miss"] = disp_audit["is_correct"].map({True: "✓ Hit", False: "✗ Miss"})

            st.dataframe(
                disp_audit[["Date", "league_display", "home_team", "away_team", "Predicted xG", "Actual FT", "predicted_lean", "actual_result", "Hit/Miss"]].rename(
                    columns={
                        "league_display": "League",
                        "home_team": "Home",
                        "away_team": "Away",
                        "predicted_lean": "Pred Lean",
                        "actual_result": "Actual",
                    }
                ),
                width="stretch",
                hide_index=True,
                height=500,
            )


# ============================================================
# TAB 3: LEAGUE MACRO DYNAMICS
# ============================================================

with tab_leagues:
    st.subheader("🏆 Five-League Macro Comparison")
    st.caption("Compare goal frequencies, home-field advantage strength, and draw propensities across Europe's top 5 leagues.")

    league_agg = (
        filtered.groupby("league_display")
        .agg(
            Fixtures=("home_team", "count"),
            Avg_Home_xG=("expected_home_goals", "mean"),
            Avg_Away_xG=("expected_away_goals", "mean"),
            Total_xG=("total_xg", "mean"),
            Home_Win_Prob=("home_probability", "mean"),
            Draw_Prob=("draw_probability", "mean"),
            Away_Win_Prob=("away_probability", "mean"),
        )
        .reset_index()
    )

    l_left, l_right = st.columns(2)

    with l_left:
        st.markdown("#### Expected Goals by League")
        xg_melted = league_agg.melt(
            id_vars="league_display",
            value_vars=["Avg_Home_xG", "Avg_Away_xG"],
            var_name="Venue",
            value_name="xG",
        )
        xg_melted["Venue"] = xg_melted["Venue"].map(
            {"Avg_Home_xG": "Home Goals", "Avg_Away_xG": "Away Goals"}
        )

        fig_l_xg = px.bar(
            xg_melted,
            x="league_display",
            y="xG",
            color="Venue",
            barmode="group",
            text="xG",
            color_discrete_map={"Home Goals": "#10b981", "Away Goals": "#f43f5e"},
        )
        fig_l_xg.update_traces(texttemplate="%{y:.2f}", textposition="outside")
        l_layout = get_plotly_dark_layout("Average Expected Goals per Match", height=350)
        l_layout["yaxis"]["range"] = [0, xg_melted["xG"].max() * 1.25]
        fig_l_xg.update_layout(l_layout)
        st.plotly_chart(fig_l_xg, width="stretch")

    with l_right:
        st.markdown("#### Outcome Probabilities Breakdown")
        prob_melted = league_agg.melt(
            id_vars="league_display",
            value_vars=["Home_Win_Prob", "Draw_Prob", "Away_Win_Prob"],
            var_name="Outcome",
            value_name="Probability",
        )
        prob_melted["Probability"] *= 100
        prob_melted["Outcome"] = prob_melted["Outcome"].map(
            {
                "Home_Win_Prob": "Home Win",
                "Draw_Prob": "Draw",
                "Away_Win_Prob": "Away Win",
            }
        )

        fig_l_prob = px.bar(
            prob_melted,
            x="league_display",
            y="Probability",
            color="Outcome",
            barmode="group",
            color_discrete_map={
                "Home Win": "#10b981",
                "Draw": "#f59e0b",
                "Away Win": "#f43f5e",
            },
        )
        p_layout = get_plotly_dark_layout("Outcome Probability Distribution (%)", height=350)
        fig_l_prob.update_layout(p_layout)
        st.plotly_chart(fig_l_prob, width="stretch")

    # Detailed League Table
    st.markdown("#### Comprehensive League Statistics")
    disp_league = league_agg.copy()
    disp_league["Home_Win_Prob"] = (disp_league["Home_Win_Prob"] * 100).round(1).astype(str) + "%"
    disp_league["Draw_Prob"] = (disp_league["Draw_Prob"] * 100).round(1).astype(str) + "%"
    disp_league["Away_Win_Prob"] = (disp_league["Away_Win_Prob"] * 100).round(1).astype(str) + "%"
    disp_league["Avg_Home_xG"] = disp_league["Avg_Home_xG"].round(2)
    disp_league["Avg_Away_xG"] = disp_league["Avg_Away_xG"].round(2)
    disp_league["Total_xG"] = disp_league["Total_xG"].round(2)

    st.dataframe(
        disp_league.rename(
            columns={
                "league_display": "League",
                "Avg_Home_xG": "Avg Home xG",
                "Avg_Away_xG": "Avg Away xG",
                "Total_xG": "Total Match xG",
                "Home_Win_Prob": "Home Win %",
                "Draw_Prob": "Draw %",
                "Away_Win_Prob": "Away Win %",
            }
        ),
        width="stretch",
        hide_index=True,
    )


# ============================================================
# TAB 4: MODEL BENCHMARKS & VALIDATION
# ============================================================

with tab_eval:
    st.subheader("📊 Model Evaluation & Out-of-Sample Verification")
    st.caption("Empirical testing comparing Poisson Regression, Dixon-Coles, and Random Forest on untouched test partitions.")

    if test_results is not None and not test_results.empty:
        st.markdown("### Milestone 2: Independent Test Set Performance")

        res_df = test_results.copy()
        res_df["League"] = res_df["league"].map(LEAGUE_NAMES).fillna(res_df["league"])
        res_df["Model"] = res_df["model"].str.replace("_", " ").str.title()

        m_col1, m_col2 = st.columns(2)
        with m_col1:
            st.markdown("#### Combined Goals Mean Absolute Error (MAE)")
            fig_mae = px.bar(
                res_df,
                x="League",
                y="combined_goals_mae",
                color="Model",
                barmode="group",
                text="combined_goals_mae",
                color_discrete_sequence=["#38bdf8", "#818cf8", "#f43f5e"],
            )
            fig_mae.update_traces(texttemplate="%{y:.3f}", textposition="outside")
            layout_mae = get_plotly_dark_layout("Combined Goals MAE (Lower is better)", height=340)
            layout_mae["yaxis"]["range"] = [0, res_df["combined_goals_mae"].max() * 1.25]
            fig_mae.update_layout(layout_mae)
            st.plotly_chart(fig_mae, width="stretch")

        with m_col2:
            st.markdown("#### Exact Scoreline Accuracy")
            fig_acc = px.bar(
                res_df,
                x="League",
                y="exact_score_accuracy",
                color="Model",
                barmode="group",
                text="exact_score_accuracy",
                color_discrete_sequence=["#10b981", "#fbbf24", "#f43f5e"],
            )
            fig_acc.update_traces(texttemplate="%{y:.1%}", textposition="outside")
            layout_acc = get_plotly_dark_layout("Exact Score Accuracy (Higher is better)", height=340)
            layout_acc["yaxis"]["range"] = [0, res_df["exact_score_accuracy"].max() * 1.35]
            fig_acc.update_layout(layout_acc)
            st.plotly_chart(fig_acc, width="stretch")

        st.markdown("#### Test Comparison Matrix")
        st.dataframe(
            res_df[
                [
                    "League",
                    "Model",
                    "home_goals_mae",
                    "away_goals_mae",
                    "combined_goals_mae",
                    "scoreline_log_loss",
                    "exact_score_accuracy",
                    "selected",
                ]
            ].round(4),
            width="stretch",
            hide_index=True,
            column_config={
                "selected": st.column_config.CheckboxColumn("Production Selected"),
                "exact_score_accuracy": st.column_config.NumberColumn("Exact Score %", format="%.2f%%"),
            },
        )
    else:
        st.info("Milestone 2 test comparison file not found.")

    if milestone3_results is not None and not milestone3_results.empty:
        st.divider()
        st.markdown("### Milestone 3: Expanding-Window Walk-Forward Backtesting")
        st.caption("Season-by-season walk-forward evaluation (2023/24, 2024/25, 2025/26) preventing future information leakage.")

        wf_df = milestone3_results.copy()
        wf_df["League"] = wf_df["league"].map(LEAGUE_NAMES).fillna(wf_df["league"])

        st.dataframe(
            wf_df.round(4),
            width="stretch",
            hide_index=True,
        )


# ============================================================
# TAB 5: ARCHITECTURE & METHODOLOGY
# ============================================================

with tab_methodology:
    st.subheader("📘 System Architecture & Mathematical Foundations")

    st.markdown(
        clean_html("""
        <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 16px; margin: 20px 0;">
            <div class="kpi-card">
                <div style="font-size: 1.1rem; font-weight: 700; color: #38bdf8; margin-bottom: 8px;">1. Bivariate Goal Engine</div>
                <div style="font-size: 0.85rem; color: #cbd5e1; line-height: 1.5;">
                    Home and Away goals are estimated using separate Poisson regression models calibrated against historical rolling offensive and defensive efficiency ratings.
                </div>
            </div>
            <div class="kpi-card">
                <div style="font-size: 1.1rem; font-weight: 700; color: #34d399; margin-bottom: 8px;">2. Scoreline Joint Distribution</div>
                <div style="font-size: 0.85rem; color: #cbd5e1; line-height: 1.5;">
                    For any scoreline (x, y), probability is computed as P(X=x) × P(Y=y), adjusted with Dixon-Coles low-score dependency parameter &tau; for 0-0, 1-0, 0-1, and 1-1.
                </div>
            </div>
            <div class="kpi-card">
                <div style="font-size: 1.1rem; font-weight: 700; color: #fbbf24; margin-bottom: 8px;">3. Walk-Forward Calibration</div>
                <div style="font-size: 0.85rem; color: #cbd5e1; line-height: 1.5;">
                    Out-of-sample temperature scaling is fitted strictly on validation partitions to correct probability overconfidence before testing on future seasons.
                </div>
            </div>
        </div>
        """),
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        ### Statistical Caveats & Limitations
        - **Poisson Independence**: Standard Poisson distributions assume independent goal counts once attack/defense parameters are specified. In low-scoring fixtures, team tactical interdependence is modeled via Dixon-Coles adjustment.
        - **Injuries & Late Lineups**: The model utilizes rolling form and historical data; unexpected last-minute tactical shifts or red cards cannot be predicted in advance.
        - **Probabilistic Interpretability**: A 70% win probability still implies that the underdog or draw occurs 3 out of 10 times.
        """
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    clean_html("""
    <div style="border-top: 1px solid rgba(255, 255, 255, 0.08); margin-top: 40px; padding-top: 18px; text-align: center; color: #94a3b8; font-size: 0.85rem;">
        ⚽ Five-League Soccer Prediction Pipeline • Built with Streamlit, Plotly & Scikit-Learn • 2026/27 Season
    </div>
    """),
    unsafe_allow_html=True,
)
