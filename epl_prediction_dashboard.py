"""
EPL Prediction Dashboard (Modernized Edition)
Walk-forward evaluation, residual modeling, and match-level prediction explorer for the Premier League.
"""

from pathlib import Path
import re
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from dashboard_ui_theme import (
    CUSTOM_CSS,
    clean_html,
    get_league_badge_html,
    get_plotly_dark_layout,
)


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="EPL Residual Backtest | Premier League",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

ROOT = Path(__file__).resolve().parent
EVAL_DIR = ROOT / "models" / "evaluation"

PREDICTION_FILE = EVAL_DIR / "walk_forward_residual_predictions.csv"
SEASON_FILE = EVAL_DIR / "walk_forward_residual_season_metrics.csv"
OVERALL_FILE = EVAL_DIR / "walk_forward_residual_overall_metrics.csv"
FOLD_FILE = EVAL_DIR / "walk_forward_residual_fold_summary.csv"


# ============================================================
# UTILITIES & DATA PARSING
# ============================================================

def load_csv(path):
    try:
        if path.exists():
            return pd.read_csv(path)
    except Exception as exc:
        st.warning(f"Could not read {path.name}: {exc}")
    return pd.DataFrame()


def norm(value):
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def find_col(df, aliases):
    if df.empty:
        return None
    lookup = {norm(c): c for c in df.columns}
    for alias in aliases:
        if norm(alias) in lookup:
            return lookup[norm(alias)]
    for alias in aliases:
        key = norm(alias)
        for col_key, original in lookup.items():
            if key and (key in col_key or col_key in key):
                return original
    return None


def numeric_series(df, aliases):
    col = find_col(df, aliases)
    if col is None:
        return None
    return pd.to_numeric(df[col], errors="coerce")


def format_pct(value):
    return "—" if pd.isna(value) else f"{value:.1%}"


def pretty_result(value):
    mapping = {
        "H": "Home win", "D": "Draw", "A": "Away win",
        "HOME": "Home win", "DRAW": "Draw", "AWAY": "Away win",
        "0": "Home win", "1": "Draw", "2": "Away win",
    }
    return mapping.get(str(value).strip().upper(), str(value))


def prepare_predictions(raw):
    df = raw.copy()
    if df.empty:
        return df

    date_col = find_col(df, ["match_date", "date", "fixture_date", "kickoff"])
    home_col = find_col(df, ["home_team", "home", "hometeam"])
    away_col = find_col(df, ["away_team", "away", "awayteam"])
    actual_col = find_col(df, ["actual_result", "result", "full_time_result", "target"])
    model_pred_col = find_col(df, [
        "residual_predicted_result", "model_predicted_result",
        "predicted_result", "prediction", "residual_prediction",
    ])
    market_pred_col = find_col(df, ["market_predicted_result", "bet365_predicted_result"])

    if date_col:
        df["_date"] = pd.to_datetime(df[date_col], errors="coerce")
    if home_col:
        df["_home"] = df[home_col].astype(str)
    if away_col:
        df["_away"] = df[away_col].astype(str)
    if actual_col:
        df["_actual"] = df[actual_col].map(pretty_result)
    if model_pred_col:
        df["_model_prediction"] = df[model_pred_col].map(pretty_result)
    if market_pred_col:
        df["_market_prediction"] = df[market_pred_col].map(pretty_result)

    probability_aliases = {
        "Home": ["residual_home_probability", "model_home_probability", "pred_home_probability", "home_probability", "p_home"],
        "Draw": ["residual_draw_probability", "model_draw_probability", "pred_draw_probability", "draw_probability", "p_draw"],
        "Away": ["residual_away_probability", "model_away_probability", "pred_away_probability", "away_probability", "p_away"],
    }
    market_aliases = {
        "Home": ["market_home_probability", "bet365_home_probability", "market_p_home"],
        "Draw": ["market_draw_probability", "bet365_draw_probability", "market_p_draw"],
        "Away": ["market_away_probability", "bet365_away_probability", "market_p_away"],
    }
    for outcome, aliases in probability_aliases.items():
        series = numeric_series(df, aliases)
        if series is not None:
            df[f"_p_{outcome.lower()}"] = series
    for outcome, aliases in market_aliases.items():
        series = numeric_series(df, aliases)
        if series is not None:
            df[f"_market_p_{outcome.lower()}"] = series

    return df


def metric_value(df, metric_aliases, model_name=None):
    if df.empty:
        return None
    metric_col = find_col(df, metric_aliases)
    if metric_col is None:
        return None
    if model_name:
        model_col = find_col(df, ["model", "model_name"])
        if model_col:
            match = df[model_col].astype(str).str.contains(model_name, case=False, na=False)
            subset = df.loc[match]
            if not subset.empty:
                return pd.to_numeric(subset.iloc[0][metric_col], errors="coerce")
    return pd.to_numeric(df.iloc[0][metric_col], errors="coerce")


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown(
        clean_html(
            """
            <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 15px;">
                <span style="font-size: 1.8rem;">🦁</span>
                <div>
                    <div style="font-size: 1.15rem; font-weight: 800; color: #f8fafc;">EPL Backtest</div>
                    <div style="font-size: 0.75rem; color: #38bdf8; font-weight: 600;">RESIDUAL WALK-FORWARD</div>
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )
    st.markdown("### Data Source")
    st.caption(f"Folder: `{EVAL_DIR.relative_to(ROOT)}`")
    uploaded_predictions = st.file_uploader("Upload prediction CSV", type=["csv"], key="pred_upload")
    uploaded_seasons = st.file_uploader("Upload season metrics CSV", type=["csv"], key="season_upload")
    st.divider()
    st.caption("Displays expanding-window walk-forward residual model evaluations anchored to market odds.")


# ============================================================
# LOAD DATA
# ============================================================

pred_raw = pd.read_csv(uploaded_predictions) if uploaded_predictions is not None else load_csv(PREDICTION_FILE)
season_df = pd.read_csv(uploaded_seasons) if uploaded_seasons is not None else load_csv(SEASON_FILE)
overall_df = load_csv(OVERALL_FILE)
fold_df = load_csv(FOLD_FILE)
pred = prepare_predictions(pred_raw)

if pred.empty:
    st.error("Prediction data was not found.")
    st.markdown(f"Expected file: `{PREDICTION_FILE}`. Run the walk-forward residual backtest first.")
    st.stop()

date_available = "_date" in pred.columns and pred["_date"].notna().any()
home_available = "_home" in pred.columns
away_available = "_away" in pred.columns


# ============================================================
# HERO HEADER
# ============================================================

st.markdown(
    clean_html(
        f"""
        <div class="hero-banner">
            <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 15px;">
                <div>
                    <h1 class="hero-title">🦁 Premier League Residual Backtest Explorer</h1>
                    <div class="hero-subtitle">
                        Expanding-window walk-forward backtest evaluating market-anchored residual learning on historical EPL seasons.
                    </div>
                </div>
                <div>
                    {get_league_badge_html('Premier League')}
                </div>
            </div>
        </div>
        """
    ),
    unsafe_allow_html=True,
)


# ============================================================
# TOP KPI ROW
# ============================================================

acc = metric_value(overall_df, ["accuracy"], "Market_Anchored_Residual")
if acc is None:
    acc = metric_value(season_df, ["accuracy"], "Market_Anchored_Residual")

ll = metric_value(overall_df, ["log_loss", "logloss"], "Market_Anchored_Residual")
if ll is None:
    ll = metric_value(season_df, ["log_loss", "logloss"], "Market_Anchored_Residual")

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(clean_html(f'<div class="kpi-card"><div class="kpi-label">Matches Evaluated</div><div class="kpi-value">{len(pred):,}</div><div class="kpi-caption">Test set matches</div></div>'), unsafe_allow_html=True)
with c2:
    date_str = f"{pred['_date'].min():%Y} — {pred['_date'].max():%Y}" if date_available else (f"{season_df.shape[0]} Seasons" if not season_df.empty else "Historical")
    st.markdown(clean_html(f'<div class="kpi-card"><div class="kpi-label">Date Horizon</div><div class="kpi-value" style="font-size:1.4rem; color:#38bdf8; margin-top:5px;">{date_str}</div><div class="kpi-caption">Walk-forward scope</div></div>'), unsafe_allow_html=True)
with c3:
    acc_str = format_pct(acc) if acc is not None and pd.notna(acc) else "—"
    st.markdown(clean_html(f'<div class="kpi-card"><div class="kpi-label">Residual Accuracy</div><div class="kpi-value" style="color:#10b981;">{acc_str}</div><div class="kpi-caption">Out-of-sample</div></div>'), unsafe_allow_html=True)
with c4:
    ll_str = f"{ll:.4f}" if ll is not None and pd.notna(ll) else "—"
    st.markdown(clean_html(f'<div class="kpi-card"><div class="kpi-label">Residual Log Loss</div><div class="kpi-value" style="color:#fbbf24;">{ll_str}</div><div class="kpi-caption">Probabilistic error</div></div>'), unsafe_allow_html=True)

st.markdown("<div style='height: 15px;'></div>", unsafe_allow_html=True)


# ============================================================
# PRIMARY TABS
# ============================================================

tab_overview, tab_matches, tab_performance, tab_data = st.tabs(
    ["📊 Model Comparison", "🏟️ Match Predictions", "📈 Season Trends", "💾 Raw Data"]
)

with tab_overview:
    st.subheader("Model Benchmark Comparison")
    if not overall_df.empty:
        st.dataframe(overall_df, width="stretch", hide_index=True)
    else:
        st.info("Overall metrics CSV not found.")

    prob_cols = [c for c in ["_p_home", "_p_draw", "_p_away"] if c in pred.columns]
    if prob_cols:
        st.markdown("#### Probability Distribution by Outcome")
        prob_long = pred[prob_cols].rename(columns={
            "_p_home": "Home win", "_p_draw": "Draw", "_p_away": "Away win"
        }).melt(var_name="Outcome", value_name="Probability").dropna()

        fig = px.histogram(
            prob_long, x="Probability", color="Outcome", nbins=25,
            barmode="overlay", opacity=0.7,
            color_discrete_map={"Home win": "#10b981", "Draw": "#f59e0b", "Away win": "#f43f5e"},
        )
        l_hist = get_plotly_dark_layout("Distribution of Residual Model Probabilities", height=380)
        fig.update_layout(l_hist)
        st.plotly_chart(fig, width="stretch", key="probability_chart")

with tab_matches:
    st.subheader("Explore Historical Match Forecasts")
    filtered = pred.copy()

    f_col1, f_col2, f_col3 = st.columns(3)
    if date_available:
        min_date = pred["_date"].min().date()
        max_date = pred["_date"].max().date()
        with f_col1:
            date_range = st.date_input("Date Range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
        if isinstance(date_range, tuple) and len(date_range) == 2:
            filtered = filtered[filtered["_date"].dt.date.between(date_range[0], date_range[1])]

    if home_available or away_available:
        teams = sorted(set(
            (pred["_home"].dropna().tolist() if home_available else []) +
            (pred["_away"].dropna().tolist() if away_available else [])
        ))
        with f_col2:
            selected_team = st.selectbox("Club Filter", ["All Clubs"] + teams)
        if selected_team != "All Clubs":
            mask = pd.Series(False, index=filtered.index)
            if home_available:
                mask |= filtered["_home"].eq(selected_team)
            if away_available:
                mask |= filtered["_away"].eq(selected_team)
            filtered = filtered[mask]

    if "_actual" in filtered.columns:
        outcomes = ["All outcomes"] + sorted(filtered["_actual"].dropna().unique().tolist())
        with f_col3:
            selected_outcome = st.selectbox("Actual Outcome", outcomes)
        if selected_outcome != "All outcomes":
            filtered = filtered[filtered["_actual"] == selected_outcome]

    if "_home" in filtered.columns and "_away" in filtered.columns:
        filtered["_fixture"] = filtered["_home"] + " vs " + filtered["_away"]

    display = pd.DataFrame(index=filtered.index)
    if date_available:
        display["Date"] = filtered["_date"].dt.strftime("%Y-%m-%d")
    if "_fixture" in filtered:
        display["Fixture"] = filtered["_fixture"]
    if "_actual" in filtered:
        display["Actual Result"] = filtered["_actual"]
    if "_model_prediction" in filtered:
        display["Residual Prediction"] = filtered["_model_prediction"]
    if "_market_prediction" in filtered:
        display["Market Prediction"] = filtered["_market_prediction"]
    for label, col in [("Home Prob", "_p_home"), ("Draw Prob", "_p_draw"), ("Away Prob", "_p_away")]:
        if col in filtered:
            display[label] = filtered[col]

    st.caption(f"Showing {len(filtered):,} of {len(pred):,} evaluated fixtures")
    if not display.empty:
        st.dataframe(
            display,
            width="stretch",
            hide_index=True,
            column_config={
                "Home Prob": st.column_config.ProgressColumn(format="%.1f%%", min_value=0.0, max_value=1.0),
                "Draw Prob": st.column_config.ProgressColumn(format="%.1f%%", min_value=0.0, max_value=1.0),
                "Away Prob": st.column_config.ProgressColumn(format="%.1f%%", min_value=0.0, max_value=1.0),
            }
        )
        st.download_button(
            "📥 Download Filtered Match Data",
            data=display.to_csv(index=False).encode("utf-8"),
            file_name="epl_filtered_backtest_predictions.csv",
            mime="text/csv",
        )

with tab_performance:
    st.subheader("Season-by-Season Performance Trends")
    if not season_df.empty:
        st.dataframe(season_df, width="stretch", hide_index=True)
        season_col = find_col(season_df, ["season", "test_season"])
        model_col = find_col(season_df, ["model", "model_name"])
        metric_options = [
            ("Accuracy", ["accuracy"]),
            ("Balanced accuracy", ["balanced_accuracy"]),
            ("Macro F1", ["macro_f1", "f1_macro"]),
            ("Log loss", ["log_loss", "logloss"]),
            ("Multiclass Brier", ["multiclass_brier", "brier_score"]),
        ]
        available_metrics = [(label, find_col(season_df, aliases)) for label, aliases in metric_options if find_col(season_df, aliases)]
        if season_col and available_metrics:
            selected_metric = st.selectbox("Metric to Chart", [x[0] for x in available_metrics])
            metric_col = dict(available_metrics)[selected_metric]
            chart_df = season_df.copy()
            chart_df[metric_col] = pd.to_numeric(chart_df[metric_col], errors="coerce")
            fig = px.line(
                chart_df, x=season_col, y=metric_col,
                color=model_col if model_col else None,
                markers=True, title=f"{selected_metric} by Season",
            )
            l_line = get_plotly_dark_layout(f"{selected_metric} by Season", height=380)
            fig.update_layout(l_line)
            st.plotly_chart(fig, width="stretch", key="performance_metric_chart")

    if not fold_df.empty:
        with st.expander("Fold Details"):
            st.dataframe(fold_df, width="stretch", hide_index=True)

with tab_data:
    st.subheader("Source Datasets")
    st.write("Prediction Columns:")
    st.code(", ".join(map(str, pred_raw.columns)))
    with st.expander("Raw Prediction Records"):
        st.dataframe(pred_raw, width="stretch", hide_index=True)

st.markdown(
    clean_html(
        """
        <div style="border-top: 1px solid rgba(255, 255, 255, 0.08); margin-top: 40px; padding-top: 18px; text-align: center; color: #94a3b8; font-size: 0.82rem;">
            🦁 Premier League Residual Walk-Forward Model • Enterprise Sports Analytics
        </div>
        """
    ),
    unsafe_allow_html=True,
)
