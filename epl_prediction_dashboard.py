from pathlib import Path
import re
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ---------------------------------------------------------------------
# EPL Prediction Dashboard
# Reads the walk-forward CSV files produced by the project scripts.
# ---------------------------------------------------------------------

st.set_page_config(
    page_title="EPL Prediction Dashboard",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
EVAL_DIR = ROOT / "models" / "evaluation"

PREDICTION_FILE = EVAL_DIR / "walk_forward_residual_predictions.csv"
SEASON_FILE = EVAL_DIR / "walk_forward_residual_season_metrics.csv"
OVERALL_FILE = EVAL_DIR / "walk_forward_residual_overall_metrics.csv"
FOLD_FILE = EVAL_DIR / "walk_forward_residual_fold_summary.csv"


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
    # Allow a source column with a slightly longer name.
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
    actual_col = find_col(
        df, ["actual_result", "result", "full_time_result", "target"])
    model_pred_col = find_col(df, [
        "residual_predicted_result", "model_predicted_result",
        "predicted_result", "prediction", "residual_prediction",
    ])
    market_pred_col = find_col(
        df, ["market_predicted_result", "bet365_predicted_result"])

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
        "Home": ["residual_home_probability", "model_home_probability",
                 "pred_home_probability", "home_probability", "p_home"],
        "Draw": ["residual_draw_probability", "model_draw_probability",
                 "pred_draw_probability", "draw_probability", "p_draw"],
        "Away": ["residual_away_probability", "model_away_probability",
                 "pred_away_probability", "away_probability", "p_away"],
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
            match = df[model_col].astype(str).str.contains(
                model_name, case=False, na=False)
            subset = df.loc[match]
            if not subset.empty:
                return pd.to_numeric(subset.iloc[0][metric_col], errors="coerce")
    return pd.to_numeric(df.iloc[0][metric_col], errors="coerce")


def metric_card(label, value, help_text=None, as_percent=False):
    if value is None or pd.isna(value):
        st.metric(label, "—", help=help_text)
    else:
        st.metric(label, format_pct(value)
                  if as_percent else f"{value:.4f}", help=help_text)


st.title("⚽ EPL Prediction Dashboard")
st.caption("Walk-forward evaluation and match-level prediction explorer")

with st.sidebar:
    st.header("Data")
    st.write("The dashboard reads the evaluation files generated by your pipeline.")
    st.caption(f"Default folder: `{EVAL_DIR.relative_to(ROOT)}`")
    uploaded_predictions = st.file_uploader(
        "Optional: upload a prediction CSV", type=["csv"], key="pred_upload"
    )
    uploaded_seasons = st.file_uploader(
        "Optional: upload season metrics CSV", type=["csv"], key="season_upload"
    )
    st.divider()
    st.caption("This first version displays historical walk-forward predictions. Upcoming fixtures can be added when the pipeline exports a future-fixtures prediction CSV.")

pred_raw = (
    pd.read_csv(uploaded_predictions)
    if uploaded_predictions is not None
    else load_csv(PREDICTION_FILE)
)
season_df = (
    pd.read_csv(uploaded_seasons)
    if uploaded_seasons is not None
    else load_csv(SEASON_FILE)
)
overall_df = load_csv(OVERALL_FILE)
fold_df = load_csv(FOLD_FILE)
pred = prepare_predictions(pred_raw)

if pred.empty:
    st.error("Prediction data was not found.")
    st.markdown(
        f"Expected file: `{PREDICTION_FILE}`. "
        "Run the walk-forward residual backtest first, or upload its predictions CSV in the sidebar."
    )
    st.stop()

# Identify useful columns without assuming every export has the same schema.
model_name_col = find_col(pred, ["model"])
date_available = "_date" in pred.columns and pred["_date"].notna().any()
home_available = "_home" in pred.columns
away_available = "_away" in pred.columns

# Top-level overview
st.subheader("Backtest overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Matches loaded", f"{len(pred):,}")
if date_available:
    c2.metric("Date range",
              f"{pred['_date'].min():%Y} – {pred['_date'].max():%Y}")
else:
    c2.metric(
        "Seasons", f"{season_df.shape[0]:,}" if not season_df.empty else "—")

acc = metric_value(overall_df, ["accuracy"], "Market_Anchored_Residual")
if acc is None:
    acc = metric_value(season_df, ["accuracy"], "Market_Anchored_Residual")
c3.metric("Residual model accuracy", format_pct(acc)
          if acc is not None and pd.notna(acc) else "—")
ll = metric_value(
    overall_df, ["log_loss", "logloss"], "Market_Anchored_Residual")
if ll is None:
    ll = metric_value(
        season_df, ["log_loss", "logloss"], "Market_Anchored_Residual")
c4.metric("Residual model log loss",
          f"{ll:.4f}" if ll is not None and pd.notna(ll) else "—")

tab_overview, tab_matches, tab_performance, tab_data = st.tabs(
    ["Overview", "Match predictions", "Model performance", "Data"]
)

with tab_overview:
    st.subheader("Model comparison")
    if not overall_df.empty:
        st.dataframe(overall_df, use_container_width=True, hide_index=True)
    else:
        st.info(
            "Overall metrics CSV was not found. Season metrics are shown in the Model performance tab.")

    # If a result and probabilities exist, show distribution of model confidence.
    prob_cols = [c for c in ["_p_home", "_p_draw",
                             "_p_away"] if c in pred.columns]
    if prob_cols:
        prob_long = pred[prob_cols].rename(columns={
            "_p_home": "Home win", "_p_draw": "Draw", "_p_away": "Away win"
        }).melt(var_name="Outcome", value_name="Probability").dropna()
        fig = px.histogram(
            prob_long, x="Probability", color="Outcome", nbins=20,
            barmode="overlay", opacity=0.65,
            title="Distribution of residual-model probabilities",
        )
        st.plotly_chart(fig, use_container_width=True, key="probability_chart")
    else:
        st.info("Probability columns were not detected in this CSV. The raw prediction table remains available in the Data tab.")

    if not season_df.empty:
        season_col = find_col(season_df, ["season", "test_season"])
        model_col = find_col(season_df, ["model", "model_name"])
        accuracy_col = find_col(season_df, ["accuracy"])
        if season_col and accuracy_col:
            chart_df = season_df.copy()
            chart_df[accuracy_col] = pd.to_numeric(
                chart_df[accuracy_col], errors="coerce")
            fig = px.line(
                chart_df, x=season_col, y=accuracy_col,
                color=model_col if model_col else None,
                markers=True, title="Accuracy by season",
            )
            st.plotly_chart(fig, use_container_width=True,
                            key="accuracy_by_season_chart")

with tab_matches:
    st.subheader("Explore match predictions")
    filtered = pred.copy()

    filter_cols = st.columns(3)
    if date_available:
        min_date = pred["_date"].min().date()
        max_date = pred["_date"].max().date()
        with filter_cols[0]:
            date_range = st.date_input(
                "Match date range", value=(min_date, max_date),
                min_value=min_date, max_value=max_date,
            )
        if isinstance(date_range, tuple) and len(date_range) == 2:
            filtered = filtered[
                filtered["_date"].dt.date.between(date_range[0], date_range[1])
            ]

    if home_available or away_available:
        teams = sorted(set(
            (pred["_home"].dropna().tolist() if home_available else []) +
            (pred["_away"].dropna().tolist() if away_available else [])
        ))
        with filter_cols[1]:
            selected_team = st.selectbox("Team", ["All teams"] + teams)
        if selected_team != "All teams":
            mask = pd.Series(False, index=filtered.index)
            if home_available:
                mask |= filtered["_home"].eq(selected_team)
            if away_available:
                mask |= filtered["_away"].eq(selected_team)
            filtered = filtered[mask]

    if "_actual" in filtered.columns:
        outcomes = ["All outcomes"] + \
            sorted(filtered["_actual"].dropna().unique().tolist())
        with filter_cols[2]:
            selected_outcome = st.selectbox("Actual result", outcomes)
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
        display["Actual result"] = filtered["_actual"]
    if "_model_prediction" in filtered:
        display["Residual prediction"] = filtered["_model_prediction"]
    if "_market_prediction" in filtered:
        display["Market prediction"] = filtered["_market_prediction"]
    for label, col in [
        ("Home probability", "_p_home"), ("Draw probability", "_p_draw"),
        ("Away probability", "_p_away"),
    ]:
        if col in filtered:
            display[label] = filtered[col].map(format_pct)

    # Add season / model columns if present and not already represented.
    for aliases, label in [
        (["season", "test_season"], "Season"),
        (["model"], "Model"),
    ]:
        col = find_col(filtered, aliases)
        if col and label not in display:
            display[label] = filtered[col]

    st.caption(f"Showing {len(filtered):,} of {len(pred):,} matches")
    if not display.empty:
        st.dataframe(display, use_container_width=True, hide_index=True)
        st.download_button(
            "Download filtered matches",
            data=display.to_csv(index=False).encode("utf-8"),
            file_name="filtered_epl_predictions.csv",
            mime="text/csv",
        )
    else:
        st.dataframe(filtered, use_container_width=True, hide_index=True)

    # Individual match probability view
    if len(filtered) and all(c in filtered.columns for c in ["_p_home", "_p_draw", "_p_away"]):
        st.markdown("#### Match probability breakdown")
        options = filtered.index.tolist()
        labels = {}
        for idx in options:
            if "_fixture" in filtered:
                labels[idx] = str(filtered.loc[idx, "_fixture"])
            else:
                labels[idx] = f"Match row {idx}"
        chosen_idx = st.selectbox(
            "Choose a match", options, format_func=lambda x: labels[x],
            key="single_match",
        )
        row = filtered.loc[chosen_idx]
        pvals = pd.DataFrame({
            "Outcome": ["Home win", "Draw", "Away win"],
            "Probability": [
                row["_p_home"], row["_p_draw"], row["_p_away"]
            ],
        })
        fig = px.bar(
            pvals, x="Outcome", y="Probability", text=pvals["Probability"].map(format_pct),
            title=f"Predicted probabilities — {labels[chosen_idx]}",
            range_y=[0, 1],
        )
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, use_container_width=True,
                        key="match_predictions_chart")

with tab_performance:
    st.subheader("Walk-forward performance")
    if not season_df.empty:
        st.dataframe(season_df, use_container_width=True, hide_index=True)
        season_col = find_col(season_df, ["season", "test_season"])
        model_col = find_col(season_df, ["model", "model_name"])
        metric_options = [
            ("Accuracy", ["accuracy"]),
            ("Balanced accuracy", ["balanced_accuracy"]),
            ("Macro F1", ["macro_f1", "f1_macro"]),
            ("Log loss", ["log_loss", "logloss"]),
            ("Multiclass Brier", ["multiclass_brier", "brier_score"]),
        ]
        available_metrics = [
            (label, find_col(season_df, aliases))
            for label, aliases in metric_options
            if find_col(season_df, aliases)
        ]
        if season_col and available_metrics:
            selected_metric = st.selectbox(
                "Metric to chart", [x[0] for x in available_metrics]
            )
            metric_col = dict(available_metrics)[selected_metric]
            chart = season_df.copy()
            chart[metric_col] = pd.to_numeric(
                chart[metric_col], errors="coerce")
            fig = px.line(
                chart, x=season_col, y=metric_col,
                color=model_col if model_col else None,
                markers=True, title=f"{selected_metric} by season",
            )
            st.plotly_chart(fig, use_container_width=True,
                            key="performance_metric_chart")
    else:
        st.warning("Season metrics file not found.")

    if not fold_df.empty:
        with st.expander("Fold summary"):
            st.dataframe(fold_df, use_container_width=True, hide_index=True)

with tab_data:
    st.subheader("Source data")
    st.write("Prediction CSV columns detected:")
    st.code(", ".join(map(str, pred_raw.columns)))
    with st.expander("View raw prediction records"):
        st.dataframe(pred_raw, use_container_width=True, hide_index=True)
    with st.expander("View raw season metrics"):
        if not season_df.empty:
            st.dataframe(season_df, use_container_width=True, hide_index=True)
        else:
            st.info("No season metrics file loaded.")

st.divider()
st.caption(
    "Note: these are historical walk-forward test predictions, not live upcoming-fixture tips. "
    "Use probability estimates as model outputs, not guarantees."
)
