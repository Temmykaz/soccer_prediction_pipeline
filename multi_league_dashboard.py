import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent
PREDICTIONS_DIR = ROOT / "data" / "predictions"
UPDATER_SCRIPT = ROOT / "scripts" / "auto_update_pipeline.py"
STATUS_FILE = PREDICTIONS_DIR / "update_status.json"

LEAGUE_FILES = {
    "EPL": PREDICTIONS_DIR / "upcoming_predictions_2627.csv",
    "La Liga": ROOT / "data/leagues/laliga/predictions/upcoming_predictions_2627.csv",
    "Bundesliga": ROOT / "data/leagues/bundesliga/predictions/upcoming_predictions_2627.csv",
    "Serie A": ROOT / "data/leagues/serie_a/predictions/upcoming_predictions_2627.csv",
    "Ligue 1": ROOT / "data/leagues/ligue_1/predictions/upcoming_predictions_2627.csv",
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
    page_title="Multi-League Soccer Predictions",
    page_icon="⚽",
    layout="wide",
)


# ============================================================
# UPDATE ENGINE
# ============================================================

def run_update_pipeline():
    """
    Run the complete data update pipeline.

    This function is called ONLY when the user clicks
    the Full Data Refresh button.

    The updater does not retrain the saved models.
    """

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
# SESSION STATE
# ============================================================

if "pipeline_result" not in st.session_state:
    st.session_state.pipeline_result = None


# ============================================================
# MANUAL REFRESH
# ============================================================

st.sidebar.header("Data Management")

st.sidebar.caption(
    "The dashboard loads saved predictions automatically. "
    "Updates only run when you request them."
)

manual_refresh = st.sidebar.button(
    "Full Data Refresh",
    help=(
        "Download current league data, rebuild datasets and features, "
        "and regenerate predictions using the existing saved models."
    ),
    use_container_width=True,
)

if manual_refresh:

    with st.spinner(
        "Updating all five leagues. This may take several minutes..."
    ):
        update_result = run_update_pipeline()

    st.session_state.pipeline_result = update_result

    # Clear cached predictions after the update attempt.
    st.cache_data.clear()

    # Reload the dashboard using the latest available files.
    st.rerun()


# ============================================================
# UPDATE RESULT DISPLAY
# ============================================================

pipeline_result = st.session_state.pipeline_result

if pipeline_result is not None:

    if pipeline_result["success"]:

        st.success(
            "The manual data refresh completed successfully."
        )

    else:

        st.error(
            "The latest data refresh was unsuccessful. "
            "The dashboard will attempt to use the existing prediction files."
        )

    with st.expander("View update execution details"):

        st.write(
            f"**Return code:** {pipeline_result['return_code']}"
        )

        if pipeline_result["stdout"]:

            st.text_area(
                "Update output",
                pipeline_result["stdout"][-12000:],
                height=250,
            )

        if pipeline_result["stderr"]:

            st.text_area(
                "Error output",
                pipeline_result["stderr"][-6000:],
                height=150,
            )


# ============================================================
# LAST UPDATE STATUS
# ============================================================

def load_update_status():

    if not STATUS_FILE.exists():
        return None

    try:

        with open(STATUS_FILE, "r", encoding="utf-8") as file:
            return json.load(file)

    except Exception:
        return None


status = load_update_status()

if status:

    if status.get("status") == "success":

        updated_at = status.get(
            "updated_at_utc",
            "Unknown",
        )

        st.caption(
            f"Last successful update (UTC): {updated_at}"
        )

        counts = status.get("prediction_counts", {})

        if counts:

            status_columns = st.columns(5)

            for column, league in zip(
                status_columns,
                ["epl", "laliga", "bundesliga", "serie_a", "ligue_1"],
            ):

                column.metric(
                    league.replace("_", " ").title(),
                    counts.get(league, 0),
                )

        st.caption(
            f"Total predictions generated: "
            f"{status.get('total_predictions', 'Unknown')}"
        )

    else:

        st.warning(
            "The saved update status does not indicate success."
        )

else:

    st.warning(
        "No previous update status was found. "
        "Check that the prediction files exist."
    )


# ============================================================
# LOAD PREDICTIONS
# ============================================================

@st.cache_data
def load_predictions():

    frames = []
    errors = []

    for league, file_path in LEAGUE_FILES.items():

        if not file_path.exists():

            errors.append(
                f"{league}: prediction file not found"
            )

            continue

        try:

            df = pd.read_csv(file_path)

            missing = [
                column
                for column in REQUIRED_COLUMNS
                if column not in df.columns
            ]

            if missing:

                errors.append(
                    f"{league}: missing columns {', '.join(missing)}"
                )

                continue

            df["league"] = league

            df["match_date"] = pd.to_datetime(
                df["match_date"],
                errors="coerce",
            )

            probability_columns = [
                "home_probability",
                "draw_probability",
                "away_probability",
                "prediction_confidence",
            ]

            for column in probability_columns:

                df[column] = pd.to_numeric(
                    df[column],
                    errors="coerce",
                )

            df = df.dropna(
                subset=[
                    "match_date",
                    "home_probability",
                    "draw_probability",
                    "away_probability",
                ]
            )

            frames.append(df)

        except Exception as exc:

            errors.append(
                f"{league}: {exc}"
            )

    if frames:

        combined = pd.concat(
            frames,
            ignore_index=True,
        )

        combined = combined.sort_values(
            ["match_date", "league", "home_team"]
        ).reset_index(drop=True)

    else:

        combined = pd.DataFrame()

    return combined, errors


# ============================================================
# DASHBOARD HEADER
# ============================================================

st.title("⚽ Multi-League Soccer Prediction Dashboard")

st.caption(
    "Five independent league models: EPL, La Liga, Bundesliga, "
    "Serie A and Ligue 1."
)

st.info(
    "Saved predictions load automatically when the dashboard opens. "
    "Use Full Data Refresh in the sidebar when you want to download "
    "new data and regenerate predictions. Opening the dashboard "
    "does not run the update pipeline."
)


# ============================================================
# LOAD DATA
# ============================================================

predictions, load_errors = load_predictions()

if predictions.empty:

    st.error(
        "No prediction data could be loaded."
    )

    for error in load_errors:
        st.warning(error)

    st.stop()


if load_errors:

    with st.expander("Data loading warnings"):

        for error in load_errors:
            st.warning(error)


# ============================================================
# SIDEBAR FILTERS
# ============================================================

st.sidebar.header("Dashboard Filters")

available_leagues = [
    league
    for league in LEAGUE_FILES
    if league in predictions["league"].unique()
]

selected_leagues = st.sidebar.multiselect(
    "Select leagues",
    options=available_leagues,
    default=available_leagues,
)

filtered = predictions[
    predictions["league"].isin(selected_leagues)
].copy()

if filtered.empty:

    st.warning(
        "No fixtures match the selected leagues."
    )

    st.stop()


min_date = filtered["match_date"].min().date()
max_date = filtered["match_date"].max().date()

selected_dates = st.sidebar.date_input(
    "Fixture date range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

if isinstance(selected_dates, (tuple, list)):

    if len(selected_dates) == 2:

        start_date, end_date = selected_dates

        filtered = filtered[
            filtered["match_date"].dt.date.between(
                start_date,
                end_date,
            )
        ]


search = st.sidebar.text_input(
    "Search team"
)

if search:

    mask = (
        filtered["home_team"].str.contains(
            search,
            case=False,
            na=False,
        )
        |
        filtered["away_team"].str.contains(
            search,
            case=False,
            na=False,
        )
    )

    filtered = filtered[mask]


if filtered.empty:

    st.warning(
        "No fixtures match your filters."
    )

    st.stop()


# ============================================================
# SUMMARY METRICS
# ============================================================

st.subheader("Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total fixtures",
    len(filtered),
)

col2.metric(
    "Leagues represented",
    filtered["league"].nunique(),
)

col3.metric(
    "Home predictions",
    int((filtered["predicted_outcome"] == "H").sum()),
)

col4.metric(
    "Away predictions",
    int((filtered["predicted_outcome"] == "A").sum()),
)

draw_count = int(
    (filtered["predicted_outcome"] == "D").sum()
)

st.metric(
    "Draw predictions",
    draw_count,
)


# ============================================================
# LEAGUE SUMMARY
# ============================================================

st.subheader("Fixtures by League")

league_summary = (
    filtered.groupby("league")
    .agg(
        Fixtures=("home_team", "count"),
        Average_Home_Probability=("home_probability", "mean"),
        Average_Draw_Probability=("draw_probability", "mean"),
        Average_Away_Probability=("away_probability", "mean"),
    )
    .reset_index()
)

st.dataframe(
    league_summary,
    use_container_width=True,
    hide_index=True,
    column_config={
        "Average_Home_Probability": st.column_config.NumberColumn(
            "Average home probability",
            format="percent",
        ),
        "Average_Draw_Probability": st.column_config.NumberColumn(
            "Average draw probability",
            format="percent",
        ),
        "Average_Away_Probability": st.column_config.NumberColumn(
            "Average away probability",
            format="percent",
        ),
    },
)


# ============================================================
# FIXTURE TABLE
# ============================================================

st.subheader("All Upcoming Fixtures")

display_columns = [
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

display_df = filtered[display_columns].copy()

display_df["match_date"] = (
    display_df["match_date"].dt.strftime("%Y-%m-%d")
)

st.dataframe(
    display_df,
    use_container_width=True,
    hide_index=True,
    column_config={
        "home_probability": st.column_config.NumberColumn(
            "Home",
            format="percent",
        ),
        "draw_probability": st.column_config.NumberColumn(
            "Draw",
            format="percent",
        ),
        "away_probability": st.column_config.NumberColumn(
            "Away",
            format="percent",
        ),
        "prediction_confidence": st.column_config.NumberColumn(
            "Highest class probability",
            format="percent",
        ),
    },
)


# ============================================================
# INDIVIDUAL FIXTURE ANALYSIS
# ============================================================

st.subheader("Individual Match Analysis")

filtered = filtered.reset_index(drop=True)

fixture_options = [
    (
        f"{row['match_date'].strftime('%Y-%m-%d')} | "
        f"{row['league']} | "
        f"{row['home_team']} vs {row['away_team']}"
    )
    for _, row in filtered.iterrows()
]

selected_fixture = st.selectbox(
    "Choose a fixture",
    options=range(len(fixture_options)),
    format_func=lambda index: fixture_options[index],
)

match = filtered.iloc[selected_fixture]

st.markdown(
    f"### {match['home_team']} vs {match['away_team']}"
)

st.write(
    f"**League:** {match['league']}  |  "
    f"**Date:** {match['match_date'].strftime('%d %B %Y')}"
)

p1, p2, p3 = st.columns(3)

p1.metric(
    "Home probability",
    f"{match['home_probability']:.1%}",
)

p2.metric(
    "Draw probability",
    f"{match['draw_probability']:.1%}",
)

p3.metric(
    "Away probability",
    f"{match['away_probability']:.1%}",
)


probability_chart = pd.DataFrame(
    {
        "Outcome": ["Home", "Draw", "Away"],
        "Probability": [
            match["home_probability"],
            match["draw_probability"],
            match["away_probability"],
        ],
    }
)

st.bar_chart(
    probability_chart,
    x="Outcome",
    y="Probability",
)


st.info(
    f"Most likely outcome according to the model: "
    f"**{match['predicted_outcome']}** "
    f"({match['prediction_confidence']:.1%} probability)."
)


# ============================================================
# MODEL INFORMATION
# ============================================================

st.subheader("Model Information")

if "model_training_end" in match.index:

    st.write(
        f"**Training data through:** "
        f"{match['model_training_end']}"
    )

if "historical_matches_used" in match.index:

    st.write(
        f"**Historical matches used:** "
        f"{int(match['historical_matches_used']):,}"
    )


# ============================================================
# FOOTER
# ============================================================

st.caption(
    "These are statistical estimates, not guaranteed results. "
    "The models are trained independently by league. "
    "Future fixture features are based on the latest completed-match "
    "data available when predictions were generated. "
    "Refresh periodically as new results become available."
)

st.divider()

st.caption(
    "Models are not retrained during routine data updates."
)