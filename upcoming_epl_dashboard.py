from pathlib import Path
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

PREDICTIONS_FILE = ROOT / "data" / "predictions" / "upcoming_predictions_2627.csv"
METRICS_FILE = ROOT / "models" / "football_only_final_test_metrics.json"
METADATA_FILE = ROOT / "models" / "football_only_deployment_metadata.json"


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="EPL Prediction Dashboard",
    page_icon="⚽",
    layout="wide",
)

st.title("⚽ EPL Match Prediction Dashboard")
st.caption(
    "2026/27 season | Football-only Random Forest model | "
    "Home, draw and away probability analysis"
)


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

    missing = [column for column in required_columns if column not in df.columns]

    if missing:
        raise ValueError(f"Missing prediction columns: {missing}")

    df["match_date"] = pd.to_datetime(df["match_date"], errors="coerce")

    probability_columns = [
        "home_probability",
        "draw_probability",
        "away_probability",
    ]

    for column in probability_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    if df["match_date"].isna().any():
        raise ValueError("Invalid match dates found in prediction file.")

    if df[probability_columns].isna().any().any():
        raise ValueError("Invalid probability values found.")

    if not df[probability_columns].apply(
        lambda column: column.between(0, 1).all()
    ).all():
        raise ValueError("Probabilities must be between 0 and 1.")

    probability_sums = df[probability_columns].sum(axis=1)

    if not probability_sums.between(0.99, 1.01).all():
        raise ValueError("Some fixture probabilities do not sum to approximately 1.")

    return df.sort_values(
        ["match_date", "home_team"]
    ).reset_index(drop=True)


@st.cache_data
def load_json(path, modified_time):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


# ============================================================
# LOAD FILES
# ============================================================

if not PREDICTIONS_FILE.exists():
    st.error(f"Prediction file not found: {PREDICTIONS_FILE}")
    st.stop()

if not METRICS_FILE.exists():
    st.error(f"Model evaluation file not found: {METRICS_FILE}")
    st.stop()

try:
    predictions = load_predictions(
        PREDICTIONS_FILE,
        PREDICTIONS_FILE.stat().st_mtime,
    )

    metrics_data = load_json(
        METRICS_FILE,
        METRICS_FILE.stat().st_mtime,
    )

except Exception as error:
    st.error(f"Could not load dashboard data: {error}")
    st.stop()


# ============================================================
# MODEL INFORMATION
# ============================================================

model_metrics = metrics_data.get("random_forest", {})
baseline_metrics = metrics_data.get("training_frequency_baseline", {})

training_date = predictions["model_training_end"].iloc[0]
historical_matches = predictions["historical_matches_used"].iloc[0]

latest_fixture_date = predictions["match_date"].max().strftime("%d %B %Y")


# ============================================================
# TOP SUMMARY
# ============================================================

st.subheader("Upcoming Fixture Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Upcoming fixtures", len(predictions))
col2.metric("Teams represented", len(
    set(predictions["home_team"]) | set(predictions["away_team"])
))
col3.metric("Historical matches used", f"{int(historical_matches):,}")
col4.metric("Latest fixture date", latest_fixture_date)

st.info(
    f"Model trained using completed matches through {training_date}. "
    "The probabilities shown are model estimates, not guaranteed outcomes."
)


# ============================================================
# SIDEBAR FILTERS
# ============================================================

st.sidebar.header("Fixture Filters")

minimum_date = predictions["match_date"].min().date()
maximum_date = predictions["match_date"].max().date()

selected_dates = st.sidebar.date_input(
    "Fixture date range",
    value=(minimum_date, maximum_date),
    min_value=minimum_date,
    max_value=maximum_date,
)

all_teams = sorted(
    set(predictions["home_team"]) |
    set(predictions["away_team"])
)

selected_teams = st.sidebar.multiselect(
    "Filter by team",
    options=all_teams,
    default=all_teams,
)

filtered = predictions.copy()

if isinstance(selected_dates, (tuple, list)):
    if len(selected_dates) == 2:
        start_date, end_date = selected_dates

        filtered = filtered[
            filtered["match_date"].dt.date.between(
                start_date,
                end_date,
            )
        ]

if selected_teams:
    filtered = filtered[
        filtered["home_team"].isin(selected_teams)
        | filtered["away_team"].isin(selected_teams)
    ]

elif len(all_teams) > 0:
    filtered = filtered.iloc[0:0]


# ============================================================
# UPCOMING FIXTURE TABLE
# ============================================================

st.divider()
st.subheader("Upcoming Match Predictions")

if filtered.empty:
    st.warning("No fixtures match the selected filters.")

else:
    display_df = filtered.copy()

    display_df["match_date"] = display_df["match_date"].dt.strftime(
        "%d %b %Y"
    )

    display_df["home_probability"] *= 100
    display_df["draw_probability"] *= 100
    display_df["away_probability"] *= 100
    display_df["prediction_confidence"] *= 100

    display_df = display_df.rename(
        columns={
            "match_date": "Date",
            "home_team": "Home Team",
            "away_team": "Away Team",
            "home_probability": "Home %",
            "draw_probability": "Draw %",
            "away_probability": "Away %",
            "predicted_outcome": "Highest Probability Class",
            "prediction_confidence": "Highest Probability %",
        }
    )

    columns_to_show = [
        "Date",
        "Home Team",
        "Away Team",
        "Home %",
        "Draw %",
        "Away %",
        "Highest Probability Class",
        "Highest Probability %",
    ]

    st.dataframe(
        display_df[columns_to_show],
        use_container_width=True,
        hide_index=True,
        column_config={
            "Home %": st.column_config.NumberColumn(format="%.1f%%"),
            "Draw %": st.column_config.NumberColumn(format="%.1f%%"),
            "Away %": st.column_config.NumberColumn(format="%.1f%%"),
            "Highest Probability %": st.column_config.NumberColumn(
                format="%.1f%%"
            ),
        },
    )


# ============================================================
# INDIVIDUAL FIXTURE ANALYSIS
# ============================================================

st.divider()
st.subheader("Individual Fixture Analysis")

if not filtered.empty:

    fixture_options = filtered.reset_index(drop=True)

    def fixture_label(index):
        row = fixture_options.iloc[index]

        return (
            f"{row['match_date'].strftime('%d %b %Y')} | "
            f"{row['home_team']} vs {row['away_team']}"
        )

    selected_fixture_index = st.selectbox(
        "Select a fixture",
        options=list(range(len(fixture_options))),
        format_func=fixture_label,
    )

    fixture = fixture_options.iloc[selected_fixture_index]

    st.markdown(
        f"### {fixture['home_team']} vs {fixture['away_team']}"
    )

    st.caption(
        f"Match date: {fixture['match_date'].strftime('%A, %d %B %Y')}"
    )

    chart = go.Figure(
        data=[
            go.Bar(
                x=["Home win", "Draw", "Away win"],
                y=[
                    fixture["home_probability"] * 100,
                    fixture["draw_probability"] * 100,
                    fixture["away_probability"] * 100,
                ],
                text=[
                    f"{fixture['home_probability'] * 100:.1f}%",
                    f"{fixture['draw_probability'] * 100:.1f}%",
                    f"{fixture['away_probability'] * 100:.1f}%",
                ],
                textposition="outside",
            )
        ]
    )

    chart.update_layout(
        title="Model Probability Distribution",
        yaxis_title="Probability (%)",
        yaxis_range=[0, 100],
        xaxis_title="Match outcome",
        showlegend=False,
        height=430,
    )

    st.plotly_chart(chart, use_container_width=True)

    st.caption(
        "H = home win | D = draw | A = away win. "
        "The highest-probability class is simply the outcome "
        "with the largest model probability."
    )


# ============================================================
# HISTORICAL MODEL PERFORMANCE
# ============================================================

st.divider()
st.subheader("Historical Model Evaluation")

st.write(
    "The following results come from the independent chronological "
    "test set. These are historical evaluation results, not a measure "
    "of guaranteed future performance."
)

test_matches = metrics_data.get("test_matches", 0)
test_start = metrics_data.get("test_start", "Unknown")
test_end = metrics_data.get("test_end", "Unknown")

st.caption(
    f"Test period: {test_start} to {test_end} | "
    f"Matches evaluated: {test_matches}"
)

metric_col1, metric_col2, metric_col3 = st.columns(3)

metric_col1.metric(
    "Test accuracy",
    f"{model_metrics.get('accuracy', 0) * 100:.2f}%",
)

metric_col2.metric(
    "Balanced accuracy",
    f"{model_metrics.get('balanced_accuracy', 0) * 100:.2f}%",
)

metric_col3.metric(
    "Macro F1",
    f"{model_metrics.get('macro_f1', 0) * 100:.2f}%",
)

metric_col4, metric_col5 = st.columns(2)

metric_col4.metric(
    "Log loss",
    f"{model_metrics.get('log_loss', 0):.4f}",
)

metric_col5.metric(
    "Multiclass Brier score",
    f"{model_metrics.get('multiclass_brier_score', 0):.4f}",
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

st.subheader("Historical Test Confusion Matrix")

confusion_matrix = model_metrics.get("confusion_matrix")

if confusion_matrix:

    matrix_chart = go.Figure(
        data=go.Heatmap(
            z=confusion_matrix,
            x=["Predicted Home", "Predicted Draw", "Predicted Away"],
            y=["Actual Home", "Actual Draw", "Actual Away"],
            text=confusion_matrix,
            texttemplate="%{text}",
            colorscale="Blues",
        )
    )

    matrix_chart.update_layout(
        title="Actual vs Predicted Outcomes",
        height=400,
        xaxis_title="Predicted outcome",
        yaxis_title="Actual outcome",
    )

    st.plotly_chart(
        matrix_chart,
        use_container_width=True,
    )


# ============================================================
# BASELINE COMPARISON
# ============================================================

with st.expander("View comparison with simple baseline"):

    baseline_col1, baseline_col2 = st.columns(2)

    baseline_col1.metric(
        "Baseline accuracy",
        f"{baseline_metrics.get('accuracy', 0) * 100:.2f}%",
    )

    baseline_col2.metric(
        "Baseline log loss",
        f"{baseline_metrics.get('log_loss', 0):.4f}",
    )

    st.write(
        "The baseline always predicts the most frequent outcome "
        "in the training data. Comparing against it provides a "
        "simple reference point for the model."
    )


# ============================================================
# MODEL DETAILS
# ============================================================

with st.expander("Model and data details"):

    st.write("**Model:** Football-only Random Forest")

    st.write(f"**Training data end date:** {training_date}")

    st.write(f"**Historical matches used:** {historical_matches:,}")

    st.write(f"**Independent test matches:** {test_matches:,}")

    if METADATA_FILE.exists():
        try:
            metadata = load_json(
                METADATA_FILE,
                METADATA_FILE.stat().st_mtime,
            )

            st.write("**Deployment model metadata:**")
            st.json(metadata)

        except Exception as error:
            st.warning(f"Could not load deployment metadata: {error}")

    st.write("**Prediction file:**")
    st.code(str(PREDICTIONS_FILE.relative_to(ROOT)))


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "EPL Prediction Pipeline | 2026/27 | "
    "Probabilities are statistical model estimates and may be incorrect."
)